# Physics and model simulation

Work on branch `feature/physics-models`, 22 December 2026. Baseline: `feature/clips-in-tasks` at `3fd3553`. SLAI stays at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82` and was not changed. MuJoCo 3.3.7.

The request was to improve the simulation of physics and of models. These improvements were chosen because the Fluff Creature, a model of 2.5 kg with legs and wings, could not walk or fly by itself before.

| Before | Now |
| --- | --- |
| A creature moved only on joints fixed to the world | A free body carries legs, wings and antennas |
| One decision moved one motor | One action plays a whole clip, such as a stride. Clips fade into each other |
| Joints were as strong as their own limb needs | Joints can carry the whole body |
| Joints that a clip left alone were stiff | They can hang on a spring |
| Things crept on slopes | Firm contacts hold them |
| No air | Drag, wind, and thin wings with lift |
| A policy knew joints and distances | It can also know lean, turning, speed, touch and the way to the target |
| Runs on slow graphics played at about half speed | Runs keep their speed and show fewer pictures |

[How to use it](../ENVIRONMENTS.md#creatures-that-walk-and-fly).

## Nothing old changed

A frozen environment without the new settings keeps its digest, and policies stay bound to it. Both existing Fluff Creature environments and a stress scene gave bit-identical states on the old and the new build. New runs in the Simulation workspace use firm contacts by default, so they differ from older runs unless the setting is switched off.

## Speed

Linux container with 4 cores, old and new build in turns, two rounds each. The machine is shared, so small differences mean nothing.

| Measurement | Before | Now |
| --- | --- | --- |
| One tick, scene with 170 solids | 1,273 and 1,288 µs | 839 and 792 µs |
| Branch of a running world, same scene | 786 and 768 µs | 263 and 253 µs |
| Reading all poses, same scene | 66 to 110 µs | 5 to 7 µs |

For the Fluff Creature alone the solver ran 50 to 90 times faster than real time on both builds. The half speed on screen had another cause: playback asked for the next physics step only when it drew a picture, so each second picture found nothing new. It now asks two pictures ahead. A test draws pictures that take 70 ms each. It fails on the old build and passes on the new one.

On Windows 11 (i9-12900K, RTX 3070 Ti) with the build of `b689e2b`, runs with physical joints in the real window, three rounds each, measured with [benchmark_playback.py](../../tests_py/benchmark_playback.py):

| Model | Speed, 1 is real time | Pictures per second |
| --- | --- | --- |
| Fluff Creature, 55 objects | 0.989 to 0.992 | 74 to 75 |
| Fluff Creature at the temple, 180 objects | 0.989 to 0.992 | 55 to 56 |
| Articulated test cell, 45 objects | 0.990 to 0.994 | 63 |

The earlier build ran the Fluff Creature at about 0.56 there. That was one observation on another day, without this program.

## Walking

The test creature has the mass and the leg measurements of the Fluff Creature, on simple solids. Nothing but friction under its feet moves it.

- It walks about 0.7 m in 5 s and stands still without creeping. With no friction it moves less than 0.1 m.
- Without the balance torque it falls. With joints as strong as before, its legs give way.
- The hand-written reference controller reached the target in 12 of 12 episodes with targets 0.4 to 0.9 m ahead or behind. These two results are from commit `2d16081`. Since then, the reference first tries each move on a copy and steers by what it measured, if a move turns the creature. In an early trial with a farther target it ran out of time 0.35 to 0.44 m short.
- It also learns this from zero. SLAI trained a policy with the preset of 100 updates of 16 episodes in 6.8 minutes. The best version, after 60 updates, reached the target in 16 of 16 episodes that training never used, each repeated exactly. Random actions reached it in none, and the reference in all. A shorter training of 40 updates reached 7 of 16. This is one training run with one seed. The policy sees the lean of the body and the way to the target.
- The real Fluff Creature learned to walk in a scene with a temple, trees and boulders, with 100 solids. Its policy reached 48 of 48 unseen targets, random actions none and the reference 48. It decides every 0.4 s and senses only the way to the target. With further senses and decisions every 0.2 s it stayed near 12 % after 60 updates.

## Air

A plate in the wind has the lift and drag of the formula it is built on. A wing of 27 by 20 cm that beats 8 times per second with a fast downstroke lifts about 0.25 N. The Fluff Creature weighs 25 N. **Its wings cannot carry it.** In flight a stated force from outside carries the weight, or the wing force is multiplied, and the environment says which.

## Tests

| System | Python tests | Native tests |
| --- | --- | --- |
| Linux container, 4 cores, CPython 3.12.3, software OpenGL on a virtual display, real SLAI worker with PyTorch | 316 tests: 313 passed, 3 skipped, 0 failed | passed |
| Windows 11 Pro x64, the build of `b689e2b` | 21 tests of test_movement, 8 of test_simulation, 7 of test_native and all other modules named below: 0 failed | not run |

On Windows test_editor, test_audit, test_authoring, test_bridge, test_documents, test_isolation, test_stage, test_studio, test_training (1 skipped) and test_workflow passed as well. The remaining modules did not run there on this build.

The 16 modules that do not need the complete window ran on commit `8878c7c`. test_editor, test_studio, test_authoring and test_workflow ran on `f0489dd`, which differs from it only in the layout of one panel and its test. test_timeline first missed its limit of 0.12 s by 0.004 s while a training used the same processor, and passed alone. An earlier complete run, before the fixes for large scenes, the camera and the reference controller, had 309 tests and no failures. The three skips are the same as in [phase 12](production-12.md#results). New are the 20 tests in [test_movement.py](../../tests_py/test_movement.py), one for slow pictures and one that sets up a creature in the real window.

![Walking and flying in the Training workspace](physics-13/movement.png)

## Limits

- Walking on two legs uses a balance torque from outside. No policy here balances by itself.
- The wing model has no wake, no stall delay and no effect of one wing on another.
- Not available: skinned meshes that bend, closed joint chains, soft bodies, flowing liquids and continuous actions. Each mesh hangs on one joint. SLAI's learner takes a list of actions.
- GitHub Actions did not run, because of a billing lock.
