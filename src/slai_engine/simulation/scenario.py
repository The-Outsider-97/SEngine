"""One reproducible SI fixture shared with the native player."""

from .._native import Config, Runtime, Entity, Edit, Force

ACTIONS = (0.0, -5.0, 5.0)  # hold, left, right in newtons


def drop(seed=0, *, dt=1 / 60, gravity=9.81):
    cfg = Config()
    cfg.seed = seed
    cfg.dt = dt
    cfg.gravity = (0, 0, -gravity)
    r = Runtime(cfg)
    floor = Entity()
    floor.instance = "floor"
    floor.shape = "box"
    floor.position = (0, 0, -0.1)
    floor.size = (2, 2, 0.1)
    ball = Entity()
    ball.instance = "ball"
    ball.shape = "sphere"
    ball.mass = 1
    ball.position = (0, 0, 2)
    r.apply(r.snapshot().stamp, [Edit(None, floor), Edit(None, ball)])
    return r


def execute(runtime, stamp, action):
    if type(action) is not int or not 0 <= action < len(ACTIONS):
        raise ValueError("invalid action ID")
    ball = runtime.snapshot().poses[1]
    return runtime.step(stamp, 1, [Force(ball.id, (ACTIONS[action], 0, 0))])


def observation(snap):
    ball = snap.poses[1]
    return dict(
        tick=snap.stamp.tick,
        x=ball.world[3],
        z=ball.world[11],
        vx=ball.velocity[0],
        vz=ball.velocity[2],
    )
