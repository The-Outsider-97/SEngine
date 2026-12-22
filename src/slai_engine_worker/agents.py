"""Imports are deferred until checkout verification. Factory owns both agents."""

import logging
import os
import platform
import sys

from slai_engine.api.contracts.responses import (
    Capability,
    Health,
    Measurement,
    Prediction,
)
from slai_engine.api.transport.client import remaining
from slai_engine.utils.engine_errors import EngineError
from slai_engine.utils.engine_helpers import canonical_bytes, digest
from slai_engine.utils.host import owner

from .artifact_bridge import verify_points


log = logging.getLogger("sengine.worker")


def unavailable(reason):
    return Capability(status="unavailable", reason=reason)


class Services:
    def __init__(self, identity, mode="read"):
        self.identity = identity
        self.mode = mode
        self.learning = self.studies = None
        self.factory = None
        self.registered = ()
        self.policy = None
        self.caps = {
            "simulation.rollout": unavailable("requires governed simulation probe"),
            "learning.train": unavailable("this session was not started for training"),
            "learning.evaluate": unavailable("this session was not started for experiments"),
            "simulation.study": unavailable("this session was not started for experiments"),
            "document.write": unavailable(
                "no approved document effect or protected journal"
            ),
            "communication": unavailable("no protected communication host installed"),
        }

    def start(self, msg):
        from src.agents.agent_factory import AgentFactory

        self.factory = AgentFactory()
        self.registered = tuple(self.factory.get_registered_agent_types())
        for name in self.registered:
            self.caps[name] = unavailable("registered, outside diagnostic allowlist")
        probe = self.factory.get_agent_dependency_report("spatial")["torch_probe"]
        self.caps["torch"] = (
            Capability(status="ready", reason=probe["version"])
            if probe["status"] == "available"
            else unavailable(probe.get("error", probe["status"]).split(":")[0][:100])
        )
        try:
            if not os.environ.get("SLAI_GOVERNANCE_MASTER_KEY_FILE"):
                raise EngineError("authority")
            if not {"governance", "spatial"} <= set(self.registered):
                raise EngineError("dependency")
            self.spatial = self.factory.create("spatial", scope_id=str(msg.scope.run))
            self.gov = self.factory.get("governance")
            if self.gov is None:
                raise EngineError("authority")
            self.check_gate()
            if (
                not self.spatial.enabled
                or "distance" not in self.spatial.capabilities()["operations"]
            ):
                raise EngineError("capability")
            if (
                self.measure(
                    msg, {"source": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 0.0]}
                ).distance
                != 0.0
            ):
                raise EngineError("capability")
            self.caps["spatial"] = Capability(
                status="ready", reason="managed SpatialAgent"
            )
            self.caps["spatial.distance"] = Capability(
                status="ready", reason="governed numeric probe succeeded"
            )
            if self.mode in ("lab", "train"):
                self.open_lab(msg)
        except Exception as exc:
            reason = exc.code if isinstance(exc, EngineError) else type(exc).__name__
            if "SLAI_GOVERNANCE_MASTER_KEY_FILE" not in os.environ:
                reason = "missing governance key file"
            self.caps["spatial.distance"] = unavailable(reason)
            if not hasattr(self, "gov") or self.gov is None:
                self.caps["governance"] = unavailable(reason)

    def open_lab(self, msg):
        """Prove each lab capability by using it. A failed one is reported and stays closed."""
        from .learning import Learning
        from .studies import Studies

        for name, make in (("simulation.study", Studies), ("learning.evaluate", Learning)):
            try:
                service = make(self)
                reason = service.probe(msg)
            except Exception as exc:
                log.warning("capability=%s unavailable: %s", name, type(exc).__name__, exc_info=True)
                self.caps[name] = unavailable(getattr(exc, "public", None) or f"probe failed: {type(exc).__name__}")
                continue
            self.caps[name] = Capability(status="ready", reason=reason)
            if service.__class__ is Learning:
                self.learning = service
                if service.trains:
                    self.caps["learning.train"] = Capability(status="ready", reason=reason)
            else:
                self.studies = service
        if self.mode == "train" and self.learning is None:
            self.caps["learning.train"] = self.caps["learning.evaluate"]

    def check_gate(self):
        from src.agents.governance.agent_gate import installed_gate

        if installed_gate() is not self.gov.agent_gate or installed_gate() is None:
            raise EngineError("authority")
        report = self.gov.core.health()
        self.policy = report["policy_version"]
        for name in ("consent_provider", "restriction_provider"):
            self.caps[name] = (
                Capability(status="ready", reason="installed")
                if report["components"][name]
                else unavailable("not configured")
            )
        if not report["enforcing"] or set(report["problems"]) - {
            "consent_provider",
            "restriction_provider",
        }:
            self.caps["governance"] = unavailable("integrity or authority failure")
            raise EngineError("authority")
        self.caps["governance"] = Capability(
            status="ready", reason="explicit gate for non-personal diagnostics only"
        )

    def health(self, op):
        return Health(
            op=op,
            identity=self.identity,
            python=platform.python_version(),
            executable=sys.executable,
            pid=os.getpid(),
            registered=self.registered,
            capabilities=self.caps,
            policy=self.policy,
        )

    def context(self, msg, points, purpose, capability, metadata=None, learn=False):
        from src.agents.governance.processing_context import (
            DataClass,
            Operation,
            ProcessingContext,
        )

        self.check_gate()
        core = self.gov.core
        tenant = str(msg.scope.project)
        token = core.identity.issue(
            "sengine:" + owner(), tenant, ttl_seconds=60
        )
        actor = core.identity.verify(token, expected_tenant=tenant)
        binding = {
            "scope": msg.scope.model_dump(mode="json"),
            "session": str(msg.session),
            "op": purpose,
            "input": points,
        }
        if metadata is not None:
            binding["execution"] = metadata
        if msg.scope.workspace == "lab":
            # Everything the caller asked for, not only the classified numbers.
            binding["body"] = digest(canonical_bytes(msg.body.model_dump(mode="json")))
        if msg.body.op == "spatial.distance" and msg.body.artifact:
            binding["artifact"] = msg.body.artifact.model_dump(mode="json")
        args = dict(
            identity=actor,
            tenant_id=tenant,
            purpose=purpose,
            resource=digest(canonical_bytes(binding)),
            request_id=str(msg.request),
        )
        evidence = core.classification.classify(points, **args, single_use=True)
        ctx = ProcessingContext(
            operation=Operation.LEARN if learn else Operation.EXECUTE,
            capability=capability,
            data_class=DataClass.NON_PERSONAL,
            application_id="sengine",
            data_digest=core.classification.digest(points),
            classification_evidence=evidence,
            **args,
        )
        remaining(msg.deadline_ns)
        return ctx

    def measure(self, msg, points):
        from src.agents.governance.processing_context import GovernanceDenied

        ctx = self.context(msg, points, "spatial.distance", "spatial.execute")
        try:
            result = self.spatial.execute(
                dict(
                    operation="distance",
                    request_id=ctx.request_id,
                    governance_context=ctx,
                    **points,
                )
            )
        except GovernanceDenied as exc:
            raise EngineError("permission") from exc
        if (
            result.get("status") != "ok"
            or result.get("request_id") != ctx.request_id
            or result.get("operation") != "distance"
        ):
            raise EngineError("capability")
        return Measurement(
            op="spatial.distance",
            agent=result["agent"],
            distance=result["result"]["distance"],
            metric=result["result"]["metric"],
        )

    def rollout(self, msg):
        from src.agents.governance.processing_context import GovernanceDenied
        from slai_engine.simulation.environment import DropModel

        if (
            self.caps["spatial.distance"].status != "ready"
            or "simulation" not in self.registered
        ):
            raise EngineError("capability")
        if not hasattr(self, "simulation"):
            agent = self.factory.create("simulation", scope_id=str(msg.scope.run))
            agent.register_model(DropModel())
            self.simulation = agent
        payload = dict(
            operation="rollout",
            model_id=DropModel.model_id,
            initial_state={"fixture": 1},
            actions=list(msg.body.actions),
            time_step=1 / 60,
            seed=0,
            run_id=str(msg.request),
        )
        ctx = self.context(
            msg,
            msg.body.model_dump(mode="json", exclude={"op"}),
            "simulation.rollout",
            "simulation.execute",
            metadata=payload,
        )
        try:
            result = self.simulation.execute(dict(**payload, governance_context=ctx))
        except GovernanceDenied as exc:
            raise EngineError("permission") from exc
        if (
            result.get("run_id") != payload["run_id"]
            or result.get("model_id") != DropModel.model_id
        ):
            raise EngineError("capability")
        terminal = result["terminal_state"]
        if terminal["tick"] != len(msg.body.actions):
            raise EngineError("capability")
        self.caps["simulation.rollout"] = Capability(
            status="ready", reason="governed drop rollout succeeded"
        )
        return Prediction(op=msg.body.op, **terminal)

    def dispatch(self, msg):
        op = msg.body.op
        if op == "health":
            if self.caps["spatial.distance"].status == "ready":
                self.check_gate()
            return self.health(op)
        if op == "simulation.rollout":
            return self.rollout(msg)
        if op.startswith("learning.") and op != "learning.train":
            if self.learning is None:
                raise EngineError("capability" if self.mode in ("lab", "train") else "permission")
            return self.learning.dispatch(msg)
        if op in ("simulation.study", "simulation.sample", "simulation.analyse"):
            if self.studies is None:
                raise EngineError("capability" if self.mode in ("lab", "train") else "permission")
            return self.studies.dispatch(msg)
        if op != "spatial.distance":
            raise EngineError("permission")
        if self.caps[op].status != "ready":
            raise EngineError("capability")
        points = msg.body.model_dump(mode="json", include={"source", "target"})
        verify_points(msg, points)
        return self.measure(msg, points)

    def close(self):
        if self.factory is not None:
            factory, self.factory = self.factory, None
            factory.shutdown()
