"""Governed training sessions on SLAI's LearningAgent.

The agent owns the learning algorithm, the transition store and the checkpoints. This
module owns the job: who may use it, for how long, for which environment, and that every
reward belongs to the decision that caused it.
"""

import base64
import logging
import secrets
import shutil
import time
from collections import Counter
from pathlib import Path

from slai_engine.api.contracts.responses import (
    Authorised, Choice, Decisions, LearnerState, Package, Saved, Stored,
)
from slai_engine.domain.contracts.training import Checkpoint, PolicyRef, Update
from slai_engine.simulation.tasks import environment_of
from slai_engine.utils import host
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest

log = logging.getLogger("sengine.worker")
GRANT_SECONDS = 600
KEEP = 64  # versions listed in one reply
QUOTA = 256  # versions of one policy, incomplete ones included
STORE = 256 * 2**20  # bytes of one policy
ARCHIVE = 42_000  # bytes of one exported version, so that it fits a frame
IDLE = 10.0  # a longer silence between two requests counts as a pause of the host
SESSION = 20_000  # episodes that one evaluation session may start


class Unusable(Exception):
    """A probe failure with a message for the operator."""

    def __init__(self, public):
        super().__init__(public)
        self.public = public


class Job:
    def __init__(self, body, scope):
        self.id, self.model, self.purpose = body.job, body.model, body.purpose
        self.digest, self.spec, self.scope = body.digest, body.spec, scope
        self.name = f"policy-{body.model.hex}"
        self.turn, self.applied = 0, 0
        self.last = None  # (request digest, reply) of the latest batch
        self.lanes = {}
        self.finished = set()
        self.rejected = Counter()
        self.grant = self.grant_id = self.expires = None
        self.dataset = f"native-{body.job.hex}"
        self.started = Counter()  # episodes by mode
        self.active, self.seen = 0.0, time.monotonic()
        budget = body.spec.budget
        self.quota = {"train": budget.training_episodes if body.purpose == "train" else 0,
                      "evaluate": budget.evaluations * budget.evaluation_episodes if body.purpose == "train" else SESSION}

    def tick(self):
        """Active time as this process sees it. The host's own clock cannot extend it."""
        now = time.monotonic()
        self.active += min(IDLE, now - self.seen)
        self.seen = now

    @property
    def late(self):
        return self.purpose == "train" and self.active > self.spec.budget.seconds + 2 * IDLE


class Live:
    """The one unanswered decision of a running episode."""

    def __init__(self, lane, action):
        self.episode, self.mode, self.sequence = lane.episode, lane.mode, lane.sequence
        self.at, self.action = lane.observed.at, action


class Learning:
    def __init__(self, services):
        self.services = services
        self.jobs = {}
        self.trains = services.mode == "train"
        report = services.factory.get_agent_dependency_report("learning")
        if report["torch_probe"]["status"] != "available":
            raise Unusable("PyTorch is missing in the worker environment")
        try:
            self.agent = services.factory.create("learning", scope_id=secrets.token_hex(8))
        except Exception as exc:
            cause = exc
            while cause is not None and not isinstance(cause, ModuleNotFoundError):
                cause = cause.__cause__ or cause.__context__
            if cause is not None and cause.name:
                raise Unusable(f"package missing in the worker environment: {cause.name}"[:128]) from exc
            raise
        self.gate = services.gov.agent_gate

    # ---- Governance ----

    def context(self, msg, numbers, purpose):
        train = purpose == "train"
        return self.services.context(
            msg, numbers, "model_training" if train else "model_evaluation", "learning.execute", learn=train)

    def run(self, msg, job, items, numbers, purpose=None):
        """Authorise one exact batch, then hand its operations to the agent in order."""
        from src.agents.governance.processing_context import GovernanceDenied

        purpose = purpose or job.purpose
        ctx = self.context(msg, numbers, purpose)
        envelope = {"mode": "external", "governance_context": ctx}
        if purpose == "train":
            envelope["dataset_ids"] = [job.dataset]
        try:
            with self.gate.execution("learning", envelope):
                return [self.call(job, item) for item in items]
        except GovernanceDenied as exc:
            raise EngineError("permission") from exc

    def call(self, job, item):
        answer = self.agent.perform_task({"mode": "external", "name": job.name, **item})
        if answer.get("status") == "ok":
            return answer
        code = str(answer.get("code"))
        job.rejected[code[:60]] += 1
        log.error("LearningAgent %s: %s: %s", item["op"], code[:60], str(answer.get("message"))[:500])
        if code == "checkpoint_integrity" or item["op"] == "restore":
            raise EngineError("asset")
        raise EngineError("internal")  # validated before: the session is no longer trustworthy

    def require(self, msg, job_id, token):
        """The job this grant was issued for, checked against the live Governance state."""
        from src.agents.governance.regulatory_context import GrantError

        job = self.jobs.get(job_id)
        if job is None or job.scope != msg.scope or not secrets.compare_digest(job.grant, token):
            raise EngineError("permission")
        try:
            self.services.gov.core.verify_grant(token)
        except GrantError as exc:
            job.rejected["authorisation"] += 1
            raise EngineError("permission") from exc
        return job

    # ---- Capability probe ----

    def probe(self, msg):
        """Governed decisions, and in a training session one real update, on a throwaway learner."""
        from uuid import uuid4

        job = type("Probe", (), {})()
        job.name, job.rejected, job.purpose, job.dataset = "probe", Counter(), "train" if self.trains else "evaluate", f"probe-{uuid4().hex}"
        if self.trains:
            self.register(msg, job)
        mode = job.purpose
        numbers = {"features": [1.0, 0.0], "reward": 1.0}
        answers = self.run(msg, job, [
            dict(op="configure", feature_dim=2, action_dim=2, seed=0, max_live_episodes=1),
            dict(op="start_episode", episode_id="e", learner_mode=mode),
            dict(op="decide", episode_id="e", decision_id="e/0", features=[1.0, 0.0], sequence=0),
            dict(op="feedback", episode_id="e", decision_id="e/0", reward=1.0),
            dict(op="end_episode", episode_id="e"),
        ], numbers)
        update = answers[-1]["update"]
        changed = update["parameter_hash_before"] != update["parameter_hash_after"]
        if changed != self.trains or update["updated"] != self.trains:
            raise Unusable("the learner did not follow its training mode")
        return "governed LearningAgent update succeeded" if self.trains else "governed LearningAgent decision succeeded"

    def register(self, msg, job):
        """Lineage records that Governance requires before any training data is used."""
        from src.agents.governance.processing_context import GovernanceDenied

        core = self.services.gov.core
        ctx = self.context(msg, {"authorise": 1}, "train")
        decision = core.authorize(ctx)
        if not decision.allowed:
            raise EngineError("permission")
        try:
            core.learning.register_dataset(job.dataset, str(msg.scope.project), purpose="model_training",
                                           activity_id="sengine.native-simulation", decision=decision,
                                           created_by=ctx.identity.principal_id)
        except GovernanceDenied as exc:
            raise EngineError("permission") from exc
        return decision

    # ---- Operations ----

    def dispatch(self, msg):
        return {
            "learning.start": self.start, "learning.step": self.step, "learning.checkpoint": self.save,
            "learning.restore": self.restore, "learning.status": self.status, "learning.stop": self.stop,
            "learning.abort": self.abort, "learning.versions": self.versions, "learning.prune": self.prune,
            "learning.export": self.export, "learning.import": self.bring,
        }[msg.body.op](msg)

    def folder(self, msg, model):
        # SLAI writes up to 142 more characters below this folder.
        return host.long_path(Path.cwd() / "policies" / msg.scope.project.hex / model.hex)

    def start(self, msg):
        body = msg.body
        environment = environment_of(body.spec.parameters)
        if body.digest != digest(canonical_bytes(body.spec.model_dump(mode="json"))):
            raise EngineError("conflict")
        if body.schema_hash != environment.schema:
            raise EngineError("asset")
        if body.purpose == "train" and not self.trains:
            raise EngineError("permission")
        job = self.jobs.get(body.job)
        renewed = job is not None
        if renewed:
            if (job.model, job.purpose, job.digest, job.scope) != (body.model, body.purpose, body.digest, msg.scope):
                raise EngineError("permission")
        elif body.renew:
            raise EngineError("permission")  # never answer for a job with a fresh, untrained learner
        else:
            for old in [j for j in self.jobs.values() if j.purpose == "evaluate" and j.expires < time.time()]:
                self.revoke(old, "expired")
                del self.jobs[old.id]
            if any(j.model == body.model and "train" in (j.purpose, body.purpose) for j in self.jobs.values()):
                raise EngineError("conflict")  # one writer per policy
            if len(self.jobs) >= 4:
                raise EngineError("conflict")
            job = Job(body, msg.scope)
            if body.purpose == "evaluate":
                job.name += f"-{body.job.hex[:8]}"
        self.authorise(msg, job, register=not renewed)
        if not renewed:
            try:
                self.configure(msg, job, environment, body)
            except BaseException:
                self.revoke(job, "configuration failed")
                if body.origin is not None:  # nothing refers to the copied weights
                    shutil.rmtree(self.folder(msg, body.model), ignore_errors=True)
                raise
            self.jobs[job.id] = job
        return Authorised(op=body.op, job=job.id, grant=job.grant, expires=job.expires, agent="LearningAgent",
                          algorithm=job.algorithm, policy=self.policy(job), renewed=renewed,
                          checkpoints=self.checkpoints(msg, job))

    def authorise(self, msg, job, register):
        """A fresh Governance decision and a signed grant. The previous grant dies with it."""
        core = self.services.gov.core
        ctx = self.context(msg, {"authorise": 1}, job.purpose)
        if register and job.purpose == "train":
            allowed = self.register(msg, job)
            core.learning.register_model(str(job.model), job.id.hex, system_id="sengine", tenant_id=str(msg.scope.project))
            core.learning.register_training_run(job.id.hex, str(job.model), job.id.hex, str(msg.scope.project),
                                                dataset_ids=[job.dataset], purpose="model_training", decision=allowed)
        decision = core.authorize(ctx)
        if not decision.allowed:
            raise EngineError("permission")
        self.revoke(job, "renewed")
        job.grant = core.issue_grant(ctx, decision, ttl=GRANT_SECONDS)
        grant = core.verify_grant(job.grant)
        job.grant_id, job.expires = grant.grant_id, grant.authorization_expiry

    def revoke(self, job, reason):
        if job.grant_id is not None:
            self.services.gov.core.grants.revoke(job.grant_id, reason)
            job.grant_id = None

    def configure(self, msg, job, environment, body):
        version, wanted = body.version, body.policy
        if body.origin is not None:
            version, wanted = body.origin.version, body.origin.policy
            self.copy(msg, body.origin, job.model)
        spec, learner = job.spec, job.spec.learner
        train = job.purpose == "train"
        start = int(version[1:9]) if version else 0
        lanes = spec.budget.lanes if train else 1
        config = dict(
            op="configure", replace=True, feature_dim=len(environment.observation), action_dim=len(environment.actions),
            learner_mode="train" if train else "evaluate", learning_enabled=train, evaluate_greedy=True,
            seed=(learner.seed + start) % 2**31, min_episodes_per_update=lanes, max_episodes_per_update=lanes,
            max_live_episodes=2 * 64, max_decisions_per_episode=spec.parameters.horizon + 1,
            checkpoint_dir=str(self.folder(msg, job.model)), restore_on_start=False,
            schema_fingerprint=environment.schema,
            hyper=dict(learning_rate=learner.learning_rate, gamma=learner.gamma, entropy_coef=learner.entropy,
                       baseline_momentum=learner.baseline_momentum, max_grad_norm=learner.max_grad_norm))
        items = [config]
        if version is not None:
            items.append(dict(op="restore", version=version))
        answers = self.run(msg, job, items, {"features": config["feature_dim"], "actions": config["action_dim"]})
        job.algorithm = answers[0]["policy"]["algorithm"]
        if version is not None and self.policy(job).parameter_hash != wanted:
            raise EngineError("asset")

    def step(self, msg):
        body = msg.body
        job = self.require(msg, body.job, body.grant)
        request = digest(canonical_bytes(body.model_dump(mode="json")))
        if body.turn == job.turn and job.last and job.last[0] == request:
            return job.last[1]  # the same batch again after a lost reply
        self.check(job, body)
        job.started.update(x.mode for x in body.lanes if x.result is None)
        items, kinds, before = [], [], self.policy(job)
        for lane in body.lanes:
            episode, live = str(lane.episode), job.lanes.get(lane.lane)
            if lane.result is None:
                items.append(dict(op="start_episode", episode_id=episode, learner_mode=lane.mode))
                kinds.append(None)
            else:
                key = dict(episode_id=episode, decision_id=f"{episode}/{live.sequence}")
                items += [dict(op="executed", action=lane.result.action, **key),
                          dict(op="feedback", reward=lane.result.reward, **key)]
                kinds += [None, None]
            if lane.result is None or not (lane.result.terminated or lane.result.truncated):
                items.append(dict(op="decide", episode_id=episode, decision_id=f"{episode}/{lane.sequence}",
                                  features=list(lane.observed.features), action_mask=list(lane.observed.mask),
                                  sequence=lane.sequence))
                kinds.append(lane)
            else:
                items.append(dict(op="end_episode", episode_id=episode, terminated=lane.result.terminated,
                                  truncated=lane.result.truncated))
                kinds.append("end")
        mode = body.lanes[0].mode
        numbers = {"features": [list(x.observed.features) for x in body.lanes],
                   "rewards": [x.result.reward for x in body.lanes if x.result],
                   "actions": [x.result.action for x in body.lanes if x.result]}
        answers = self.run(msg, job, items, numbers, mode)
        choices, updates = [], []
        for kind, answer in zip(kinds, answers):
            if kind == "end":
                if mode == "train" and answer["update"]["skip_reason"] != "insufficient_batch":
                    updates.append(update(answer["update"]))
            elif kind is not None:
                if answer["source"] != "learned" or answer["episode_mode"] != mode or not kind.observed.mask[answer["action"]]:
                    raise EngineError("internal")
                choices.append(Choice(lane=kind.lane, episode=kind.episode, sequence=kind.sequence, at=kind.observed.at,
                                      action=answer["action"], probability=answer["probability"]))
        after = self.policy(job)
        if mode == "evaluate" and after != before:
            raise EngineError("internal")
        for lane in body.lanes:
            if lane.result and (lane.result.terminated or lane.result.truncated):
                del job.lanes[lane.lane]
                job.finished.add(lane.episode)
        for choice, lane in ((c, k) for c in choices for k in body.lanes if k.lane == c.lane):
            job.lanes[choice.lane] = Live(lane, choice.action)
        job.applied += sum(u.applied for u in updates)
        reply = Decisions(op=body.op, job=job.id, turn=body.turn, policy=after, choices=tuple(choices),
                          updates=tuple(updates))
        job.turn, job.last = body.turn, (request, reply)
        return reply

    def check(self, job, body):
        """Accept a batch only if every part continues exactly what this job last answered."""

        def reject(reason):
            job.rejected[reason] += 1
            raise EngineError("conflict")

        environment = environment_of(job.spec.parameters)
        job.tick()
        fresh = sum(x.result is None for x in body.lanes)
        mode = body.lanes[0].mode
        if fresh and job.late:
            reject("quota time")
        if job.started[mode] + fresh > job.quota[mode]:
            reject("quota episodes")
        if max(x.lane for x in body.lanes) >= job.spec.budget.lanes:
            reject("quota lanes")
        if body.turn != job.turn + 1:
            reject("turn")
        if len({x.lane for x in body.lanes}) != len(body.lanes) or len({x.episode for x in body.lanes}) != len(body.lanes):
            reject("duplicate lane")
        if len({x.mode for x in body.lanes}) != 1 or job.purpose == "evaluate" and body.lanes[0].mode != "evaluate":
            reject("mode")
        for lane in body.lanes:
            live, seen, result = job.lanes.get(lane.lane), lane.observed, lane.result
            if len(seen.features) != len(environment.observation) or len(seen.mask) != len(environment.actions):
                reject("schema")
            if any(abs(v) > t.limit for v, t in zip(seen.features, environment.observation)) or not any(seen.mask):
                reject("observation")
            if result is None:
                if live is not None or lane.sequence != 0 or lane.episode in job.finished:
                    reject("episode")
                continue
            if live is None or (live.episode, live.mode, live.sequence + 1) != (lane.episode, lane.mode, lane.sequence):
                reject("sequence")
            if (seen.at.world, seen.at.run, seen.at.revision) != (live.at.world, live.at.run, live.at.revision) \
                    or not live.at.tick < seen.at.tick <= live.at.tick + environment.decision_ticks:
                reject("stale state")
            if result.action != live.action:
                reject("other action executed")
            if result.terminated and result.truncated or (result.terminated or result.truncated) != (
                    result.outcome is not None) or result.outcome not in (None, *environment.outcomes):
                reject("outcome")
            if not (result.terminated or result.truncated) and lane.sequence >= job.spec.parameters.horizon:
                reject("horizon")

    def save(self, msg):
        """Commit the current parameters. Authority is evaluated again for this effect."""
        job = self.require(msg, msg.body.job, msg.body.grant)
        policy = self.policy(job)
        if job.purpose != "train" or policy.parameter_hash != msg.body.policy:
            raise EngineError("conflict")
        version = f"s{policy.step:08d}-{policy.state_hash[:12]}"
        found = self.find(msg, job.model, version)
        created = found is None
        if created:
            items, size = self.occupied(msg, job.model)
            if items >= QUOTA or size >= STORE:
                job.rejected["quota versions"] += 1
                raise EngineError("conflict")
            # Forced, because the agent may remember a save whose files were pruned meanwhile.
            answer, = self.run(msg, job, [dict(op="checkpoint", reason="sengine", force=True)], {"step": policy.step})
            if answer["checkpoint"]["version"] != version:
                raise EngineError("asset")
            found = self.find(msg, job.model, version)
        if found is None or found.policy != policy or not self.manager(msg, job.model).verify_checkpoint(version):
            raise EngineError("asset")
        return Saved(op=msg.body.op, job=job.id, created=created, checkpoint=found)

    def restore(self, msg):
        """Replace the parameters with a verified version. Unfinished episodes are discarded first."""
        body = msg.body
        job = self.require(msg, body.job, body.grant)
        found = self.find(msg, job.model, body.version)
        if found is None:
            raise EngineError("asset")
        if found.policy.parameter_hash != body.policy:
            raise EngineError("conflict")
        self.drop(msg, job)
        self.run(msg, job, [dict(op="restore", version=body.version)], {"step": found.policy.step})
        if self.policy(job) != found.policy:
            raise EngineError("asset")
        return Saved(op=body.op, job=job.id, created=False, checkpoint=found)

    def drop(self, msg, job):
        """Abort live episodes. Their transitions never reach the learner."""
        live = list(job.lanes.values())
        if live:
            self.run(msg, job, [dict(op="abort_episode", episode_id=str(x.episode), reason="host") for x in live],
                     {"episodes": len(live)})
            job.finished.update(x.episode for x in live)
            job.lanes.clear()

    def abort(self, msg):
        job = self.require(msg, msg.body.job, msg.body.grant)
        self.drop(msg, job)
        return self.state(msg, job)

    def status(self, msg):
        return self.state(msg, self.require(msg, msg.body.job, msg.body.grant))

    def stop(self, msg):
        job = self.require(msg, msg.body.job, msg.body.grant)
        self.drop(msg, job)
        out = self.state(msg, job)
        self.revoke(job, "job stopped")
        del self.jobs[job.id]
        return out

    # ---- Readings ----

    def state(self, msg, job):
        return LearnerState(op=msg.body.op, job=job.id, policy=self.policy(job), live=len(job.lanes), turn=job.turn,
                            applied=job.applied, rejected=dict(job.rejected), checkpoints=self.checkpoints(msg, job))

    def policy(self, job):
        p = self.call(job, dict(op="metadata"))["policy"]
        return PolicyRef(parameter_hash=p["parameter_hash"], state_hash=p["state_hash"], step=p["training_step"],
                         episodes=p["consumed_episodes"], transitions=p["consumed_transitions"])

    def manager(self, msg, model):
        from checkpointing.checkpoint_manager import CheckpointManager

        return CheckpointManager(str(self.folder(msg, model)))

    def checkpoints(self, msg, job, limit=KEEP):
        """The newest readable manifests, oldest first. Integrity is proven when one is loaded."""
        if not self.folder(msg, job.model).is_dir():
            return ()
        out = [described(r) for r in self.manager(msg, job.model).list_records(strict=False)]
        return tuple(sorted(filter(None, out), key=lambda c: (c.policy.step, c.created))[-limit:])

    def find(self, msg, model, version):
        """One version by its name, however many newer ones there are."""
        from checkpointing.checkpoint_errors import CheckpointError

        if not (self.folder(msg, model) / version).is_dir():
            return None
        try:
            return described(self.manager(msg, model).read_record(version))
        except CheckpointError:
            return None

    def occupied(self, msg, model):
        """(items, bytes) on disk. Incomplete saves count too."""
        folder = self.folder(msg, model)
        if not folder.is_dir():
            return 0, 0
        items = [p for p in folder.iterdir() if p.name != ".locks"]
        return len(items), sum(f.stat().st_size for p in items for f in ([p] if p.is_file() else p.rglob("*"))
                               if f.is_file())

    # ---- Stored versions, outside a job ----

    def permit(self, msg, numbers, purpose):
        """A Governance decision for this one request."""
        decision = self.services.gov.core.authorize(self.context(msg, numbers, purpose))
        if not decision.allowed:
            raise EngineError("permission")

    def stored(self, msg, model, versions):
        found = tuple(c for c in (self.find(msg, model, v) for v in versions) if c is not None)
        items, size = self.occupied(msg, model)
        return Stored(op=msg.body.op, model=model, checkpoints=found, items=items, bytes=size)

    def versions(self, msg):
        self.permit(msg, {"versions": len(msg.body.versions)}, "evaluate")
        return self.stored(msg, msg.body.model, msg.body.versions)

    def prune(self, msg):
        """Delete versions that the project no longer refers to."""
        body = msg.body
        if any(j.model == body.model for j in self.jobs.values()):
            raise EngineError("conflict")
        self.permit(msg, {"versions": len(body.versions)}, "train")
        manager = self.manager(msg, body.model)
        for version in body.versions:
            manager.delete_checkpoint(version, missing_ok=True)
        return self.stored(msg, body.model, body.versions)

    def pack(self, msg, model, version, policy):
        """Archive bytes of a verified version."""
        found = self.find(msg, model, version)
        if found is None:
            raise EngineError("asset")
        if found.policy.parameter_hash != policy:
            raise EngineError("conflict")
        manager = self.manager(msg, model)
        manager.verify_checkpoint(version)
        path = Path(manager.archive_checkpoint(version, overwrite=True))
        try:
            data = path.read_bytes()
        finally:
            for name in (path, path.with_name(path.name + ".sha256")):
                name.unlink(missing_ok=True)
        if len(data) > ARCHIVE:
            raise EngineError("asset")
        return found, data

    def unpack(self, msg, model, version, data, policy, schema):
        """Install archive bytes as the first version of a new policy."""
        from checkpointing.checkpoint_errors import CheckpointError

        folder = self.folder(msg, model)
        if folder.exists():
            raise EngineError("conflict")
        manager = self.manager(msg, model)
        path = folder / f"{version}.tar.gz"
        try:
            path.write_bytes(data)
            path.with_name(path.name + ".sha256").write_text(digest(data) + "\n")
            manager.restore_archive(version, max_members=64, max_total_bytes=4 * 2**20)
            found = self.find(msg, model, version)
            if (found is None or found.policy.parameter_hash != policy or found.schema_hash != schema
                    or not manager.verify_checkpoint(version)):
                raise EngineError("asset")
        except (CheckpointError, EngineError, OSError) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise EngineError("asset") from exc
        for name in (path, path.with_name(path.name + ".sha256")):
            name.unlink(missing_ok=True)
        return found

    def copy(self, msg, origin, model):
        found, data = self.pack(msg, origin.model, origin.version, origin.policy)
        self.unpack(msg, model, origin.version, data, origin.policy, found.schema_hash)

    def export(self, msg):
        body = msg.body
        self.permit(msg, {"versions": 1}, "evaluate")
        found, data = self.pack(msg, body.model, body.version, body.policy)
        return Package(op=body.op, model=body.model, checkpoint=found, sha256=digest(data),
                       archive=base64.b64encode(data).decode())

    def bring(self, msg):
        body = msg.body
        self.permit(msg, {"versions": 1}, "train")
        try:
            data = base64.b64decode(body.archive, validate=True)
        except ValueError as exc:
            raise EngineError("asset") from exc
        if digest(data) != body.sha256:
            raise EngineError("asset")
        self.unpack(msg, body.model, body.version, data, body.policy, body.schema_hash)
        return self.stored(msg, body.model, (body.version,))


def described(record):
    """The manifest as a wire record, or None when it is not one of ours."""
    man, meta = record.manifest, dict(record.manifest.metadata)
    try:
        return Checkpoint(
            version=man.version, checkpoint=man.checkpoint_id, parent=man.provenance.lineage.parent_checkpoint_id,
            created=str(man.created_at), schema_hash=meta["schema_fingerprint"], policy=PolicyRef(
                parameter_hash=meta["parameter_hash"], state_hash=meta["state_hash"], step=meta["training_step"],
                episodes=meta["consumed_episodes"], transitions=meta["consumed_transitions"]))
    except (KeyError, ValueError):
        return None


def update(raw):
    return Update(applied=raw["updated"], reason=raw["skip_reason"], before=raw["parameter_hash_before"],
                  after=raw["parameter_hash_after"], step=raw["step_after"], episodes=raw["episodes"],
                  transitions=raw["transitions"], credited=raw.get("credited_transitions") or 0,
                  loss=raw.get("loss"), entropy=raw.get("entropy"), gradient=raw.get("grad_norm"),
                  baseline=raw.get("baseline"))
