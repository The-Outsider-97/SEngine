"""Serial SimulationModel adapters. Each initialization owns a fresh native episode."""

from ..domain.contracts.training import HELD_OUT_SEEDS
from .scenario import drop, execute, observation


class DropModel:
    model_id = "sengine.drop"
    version = "1"
    stochastic = False

    def __init__(self):
        self.source = drop()

    def initialize(self, *, initial_state, parameters, rng):
        if initial_state != {"fixture": 1} or parameters:
            raise ValueError("expected drop fixture v1")
        self.world = self.source.clone()
        self.world.start()
        return observation(self.world.snapshot())

    def transition(
        self,
        *,
        state,
        action,
        interventions,
        parameters,
        rng,
        step,
        simulation_time,
        dt,
    ):
        snap = self.world.snapshot()
        if (
            state != observation(snap)
            or step != snap.stamp.tick
            or dt != 1 / 60
            or abs(simulation_time - step * dt) > 1e-10
            or interventions
            or parameters
        ):
            raise ValueError("incompatible rollout")
        return observation(execute(self.world, snap.stamp, action))

    def observe(self, *, state):
        return dict(state)

    def snapshot(self):
        return dict(
            model_id=self.model_id,
            version=self.version,
            backend="mujoco-3.3.7",
            dt=1 / 60,
            substeps=4,
            seed=0,
        )


class TaskModel:
    """SimulationAgent model of one registered native task.

    An action is an index of the task, or -1 for the reference controller and -2 for a
    random legal action. A seed of -1 lets the agent's random stream pick the episode.
    """

    version = "1"
    stochastic = True

    def __init__(self, kind, fixed=()):
        """`kind` is a task class, `fixed` holds parameters that no caller may change."""
        self.kind, self.fixed = kind, dict(fixed)
        self.model_id = f"sengine.{kind.environment.id}"
        self.dt = self.kind.environment.timestep * self.kind.environment.decision_ticks
        self.task = None

    def initialize(self, *, initial_state, parameters, rng):
        if set(initial_state) != {"seed"}:
            raise ValueError("expected an episode seed")
        seed = initial_state["seed"]
        settings = self.kind.parameters(**parameters, **self.fixed)
        if self.task is None or self.task.settings != settings:
            self.task = self.kind(settings)
        self.task.reset(int(rng.integers(HELD_OUT_SEEDS.start, HELD_OUT_SEEDS.stop)) if seed == -1 else seed)
        self.reward = 0.0
        return self.state()

    def state(self):
        task = self.task
        return {"seed": task.seed, "decisions": task.decisions, "tick": task.snap.stamp.tick, "reward": self.reward,
                "ended": int(task.done), "success": int(task.success), **task.measures()}

    def transition(self, *, state, action, interventions, parameters, rng, step, simulation_time, dt):
        from src.agents.simulation.simulation_types import TransitionOutcome

        task = self.task
        if state != self.state() or step != task.decisions or abs(dt - self.dt) > 1e-12 or interventions:
            raise ValueError("incompatible rollout")
        if action == -1:
            action = task.reference()
        elif action == -2:
            action = int(rng.choice([i for i, ok in enumerate(task.mask()) if ok]))
        reward, terms, _, _ = task.step(action)
        self.reward += reward
        return TransitionOutcome(state=self.state(), terminal=task.done, metadata={
            "action": action, "terms": terms, "outcome": task.outcome, "digest": task.digest(),
            "trajectory": task.trajectory})

    def observe(self, *, state):
        return dict(state)

    def snapshot(self):
        return dict(model_id=self.model_id, version=self.version, backend=self.kind.environment.engine, dt=self.dt,
                    substeps=self.kind.environment.substeps, scenario=self.task.scenario if self.task else "")
