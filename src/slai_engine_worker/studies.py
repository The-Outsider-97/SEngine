"""Governed experiments on SLAI's SimulationAgent with the registered native tasks."""

from slai_engine.api.contracts.responses import AnalysisResult, CaseResult, StudyResult, Summary
from slai_engine.domain.contracts.environment import DropParameters, ReachParameters, task_key
from slai_engine.domain.contracts.training import Score
from slai_engine.simulation.environment import TaskModel
from slai_engine.simulation.tasks import environment_of, task_type
from slai_engine.training.dataset import packed
from slai_engine.utils.engine_errors import EngineError


class Studies:
    def __init__(self, services):
        self.services = services
        self.agent = services.factory.create("simulation", scope_id="lab")
        self.models = {}

    def model(self, parameters):
        """The agent's model of one task. It is registered with its first use."""
        name = task_key(parameters)
        if name not in self.models:
            fixed = {"environment": parameters.environment} if parameters.task == "authored" else {}
            model = TaskModel(task_type(parameters), fixed)
            self.agent.register_model(model)
            self.models[name] = model
        return self.models[name]

    def execute(self, msg, payload, numbers, purpose):
        """One governed call. Returns the agent's plain mapping."""
        from src.agents.governance.processing_context import GovernanceDenied

        ctx = self.services.context(msg, numbers, purpose, "simulation.execute")
        try:
            result = self.agent.execute(dict(**payload, governance_context=ctx))
        except GovernanceDenied as exc:
            raise EngineError("permission") from exc
        if not isinstance(result, dict):
            raise EngineError("capability")
        return result

    def probe(self, msg):
        for parameters in (ReachParameters(horizon=5), DropParameters(horizon=5)):
            raw = self.rollouts(msg, parameters, [(0, (-1,) * 5)], "simulation.study")
            if len(raw) != 1 or raw[0]["terminal_state"]["decisions"] != 5:
                raise EngineError("capability")
        return "governed native task rollouts succeeded"

    def dispatch(self, msg):
        body = msg.body
        if body.op == "simulation.analyse":
            return self.analyse(msg)
        cases = body.cases if body.op == "simulation.study" else (body.case,)
        if any(body.schema_hash != environment_of(c.parameters).schema for c in cases):
            raise EngineError("asset")
        if body.op == "simulation.sample":
            return self.sample(msg)
        results = []
        for case in cases:
            raw, = self.rollouts(msg, case.parameters, [(case.seed, full(case))], body.op)
            results.append(self.result(case.name, raw))
        return StudyResult(op=body.op, agent="SimulationAgent", results=tuple(results))

    def request(self, parameters, seed, actions, **options):
        model = self.model(parameters)
        return dict(model_id=model.model_id, simulation=dict(
            initial_state={"seed": seed}, actions=list(actions), mode="stochastic", seed=max(seed, 0),
            time_step=model.dt, timeout_seconds=60.0,
            parameters={k: v for k, v in parameters.model_dump().items() if k not in ("task", "environment")}, **options))

    def rollouts(self, msg, parameters, runs, purpose):
        out = []
        for i, (seed, actions) in enumerate(runs):
            payload = dict(operation="rollout", **self.request(parameters, seed, actions, run_id=f"{msg.request}-{i}"))
            numbers = {"seed": seed, "actions": list(actions), "parameters": list(payload["simulation"]["parameters"].values())}
            out.append(self.execute(msg, payload, numbers, purpose))
        return out

    def sample(self, msg):
        case, count = msg.body.case, msg.body.samples
        payload = dict(operation="monte_carlo", options=dict(sample_count=count, seed=case.seed, concurrency=1,
                                                             continue_on_error=False, timeout_seconds=300.0),
                       **self.request(case.parameters, -1, full(case)))
        payload["simulation"]["seed"] = case.seed
        raw = self.execute(msg, payload, {"seed": case.seed, "samples": count, "actions": list(full(case))}, msg.body.op)
        if raw["failures"] or len(raw["results"]) != count:
            raise EngineError("capability")
        return StudyResult(op=msg.body.op, agent="SimulationAgent", results=tuple(
            self.result(f"{case.name} {i + 1}"[:60], r) for i, r in enumerate(raw["results"])))

    @staticmethod
    def result(name, raw):
        last = raw["trajectory"]["steps"][-1]
        end, meta = raw["terminal_state"], last["metadata"]
        if not end["ended"]:
            outcome = "stopped"
        else:
            outcome = meta["outcome"]
        taken = tuple(s["metadata"]["action"] for s in raw["trajectory"]["steps"][1:])
        return CaseResult(name=name, track=packed(taken), score=Score(
            seed=int(end["seed"]), outcome=outcome, success=bool(end["success"]), reward=end["reward"],
            decisions=int(end["decisions"]), distance=end["distance"], digest=meta["digest"],
            trajectory=meta["trajectory"]))

    def analyse(self, msg):
        body = msg.body
        values = list(body.values)
        if body.kind == "effects":
            raw = self.execute(msg, dict(operation="sensitivity", options=dict(
                method="one_at_a_time", baseline_output=values[0],
                perturbed_outputs=dict(zip(body.names, values[1:])), parameter_deltas=dict(zip(body.names, body.deltas)))),
                {"values": values, "deltas": list(body.deltas)}, body.op)
            return AnalysisResult(op=body.op, agent="SimulationAgent", effects=raw["elementary_mean"])
        s = self.execute(msg, dict(operation="analysis", options=dict(kind="distribution", values=values)),
                         {"values": values}, body.op)["summary"]
        c = self.execute(msg, dict(operation="analysis", options=dict(kind="convergence", values=values)),
                         {"values": values}, body.op)["convergence"]
        low, high = s["confidence_interval"]
        return AnalysisResult(op=body.op, agent="SimulationAgent", summary=Summary(
            count=s["count"], mean=s["mean"], deviation=s["standard_deviation"], low=low, high=high,
            minimum=s["minimum"], maximum=s["maximum"], converged=c["converged"]))


def full(case):
    """Repeat the last entry until the horizon."""
    horizon = case.parameters.horizon
    return (*case.actions, *(case.actions[-1:] * (horizon - len(case.actions))))[:horizon]
