"""Serial SimulationModel adapter. Each initialization owns a fresh native clone."""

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
