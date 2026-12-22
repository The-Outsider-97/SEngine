"""Governed training sessions on SLAI's LearningAgent.

The agent owns the learning algorithm, the transition store and the checkpoints. This
module owns the job: who may use it, for how long, for which environment, and that every
reward belongs to the decision that caused it.
"""

import logging
import secrets
from collections import Counter
from pathlib import Path

from slai_engine.api.contracts.responses import Authorised, Choice, Decisions, LearnerState, Saved
from slai_engine.domain.contracts.training import Checkpoint, PolicyRef, Update
from slai_engine.simulation.tasks import TASKS
from slai_engine.utils import host
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest

log = logging.getLogger("sengine.worker")
GRANT_SECONDS = 600
KEEP = 64  # versions listed in one reply
QUOTA = 256  # versions of one policy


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
            "learning.abort": self.abort,
        }[msg.body.op](msg)

    def folder(self, msg, model):
        # SLAI writes up to 142 more characters below this folder.
        return host.long_path(Path.cwd() / "policies" / msg.scope.project.hex / model.hex)

    def start(self, msg):
        body = msg.body
        environment = TASKS[body.spec.parameters.task].environment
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
        else:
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
                self.configure(msg, job, environment, body.version)
            except BaseException:
                self.revoke(job, "configuration failed")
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

    def configure(self, msg, job, environment, version):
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

    def step(self, msg):
        body = msg.body
        job = self.require(msg, body.job, body.grant)
        request = digest(canonical_bytes(body.model_dump(mode="json")))
        if body.turn == job.turn and job.last and job.last[0] == request:
            return job.last[1]  # the same batch again after a lost reply
        self.check(job, body)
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

        environment = TASKS[job.spec.parameters.task].environment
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
        if len(self.checkpoints(msg, job, QUOTA)) >= QUOTA:
            raise EngineError("conflict")
        answer, = self.run(msg, job, [dict(op="checkpoint", reason="sengine")], {"step": policy.step})
        saved = answer["checkpoint"]
        found = next(c for c in self.checkpoints(msg, job) if c.version == saved["version"])
        if found.policy != policy or not self.manager(msg, job).verify_checkpoint(found.version):
            raise EngineError("asset")
        return Saved(op=msg.body.op, job=job.id, created=bool(saved["saved"]), checkpoint=found)

    def restore(self, msg):
        """Replace the parameters with a verified version. Unfinished episodes are discarded first."""
        body = msg.body
        job = self.require(msg, body.job, body.grant)
        found = next((c for c in self.checkpoints(msg, job, QUOTA) if c.version == body.version), None)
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

    def manager(self, msg, job):
        from checkpointing.checkpoint_manager import CheckpointManager

        return CheckpointManager(str(self.folder(msg, job.model)))

    def checkpoints(self, msg, job, limit=KEEP):
        """Readable manifests, oldest first. Integrity is proven when one is loaded."""
        if not self.folder(msg, job.model).is_dir():
            return ()
        out = []
        for record in self.manager(msg, job).list_records(strict=False):
            man, meta = record.manifest, dict(record.manifest.metadata)
            try:
                out.append(Checkpoint(
                    version=man.version, checkpoint=man.checkpoint_id,
                    parent=man.provenance.lineage.parent_checkpoint_id, created=str(man.created_at),
                    schema_hash=meta["schema_fingerprint"], policy=PolicyRef(
                        parameter_hash=meta["parameter_hash"], state_hash=meta["state_hash"],
                        step=meta["training_step"], episodes=meta["consumed_episodes"],
                        transitions=meta["consumed_transitions"])))
            except (KeyError, ValueError):
                continue
        return tuple(sorted(out, key=lambda c: (c.policy.step, c.created))[-limit:])


def update(raw):
    return Update(applied=raw["updated"], reason=raw["skip_reason"], before=raw["parameter_hash_before"],
                  after=raw["parameter_hash_after"], step=raw["step_after"], episodes=raw["episodes"],
                  transitions=raw["transitions"], credited=raw.get("credited_transitions") or 0,
                  loss=raw.get("loss"), entropy=raw.get("entropy"), gradient=raw.get("grad_norm"),
                  baseline=raw.get("baseline"))
