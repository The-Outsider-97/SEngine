# Simulate without instructions

Work on branch `feature/intuitive-simulation`, 23 December 2026. Baseline: `feature/temple-training` at `b689e2b`. SLAI stays at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82` and was not changed.

The request was to make it clear how to simulate. A project with a rigged creature could not run at all.

## Why Run failed

The editor started with the rigid-body test. That test and the rig motion test refuse a scene in which a moving body carries other solids, and a creature with legs is such a scene. Only the third scenario accepted it, and nothing said so. Reopening the project did not help.

| Before | Now |
| --- | --- |
| Three technical scenarios, the first one refused the creature | One automatic run takes every scene. The three tests are under **More settings** |
| A clip had to be chosen in the Rigging workspace | The clips are offered by name under "What should … do?" |
| A clip played once, then the model stood still | It repeats for the whole run |
| A creature without help fell over or only stood | Help from outside keeps it upright, and carries it in flight. The panel says so, and it can be switched off |
| An error in the status bar | A card over the view with the reason and a button that solves it |
| The model could be out of sight | The camera goes to it and follows it |
| Forces and values covered the model | They are off until asked for |
| An undone edit separated a task from its trained policies | The task and its policies stay together |

[How to use it](../EDITOR.md#simulation).

![A run that cannot start](simulate-14/trouble.png)

## Checked on a real project

A copy of the project that failed, with 12 joints and 6 clips, in the real window on Linux: choose **Simulation**, press **Run**. The creature walked 0.93 m in 3.3 s, upright. Hovering lifts it by about 0.27 m. Without help it falls over, and with **Go limp** it sags. The project held three moves that were undone. Its two trained policies were available again.

## Limits

- The help is not a skill of the creature. It is a torque, and in flight also a force, from outside.
- **Turn left** keeps the creature upright but hardly turns it, because a clip that repeats has no controller.
- A run does not use trained policies. Those play in Game.

## Tests

Linux container with 4 cores and software graphics, all parts of the suite, several at the same time: 324 tests. Five failed in the first round.

- Two were faults of this work: a panel that was too wide for the smallest window, and a button without a name for screen readers. Both are fixed and pass.
- Two pass when they run by themselves: a round that has 60 s to finish, which the baseline misses as well under the same load, and a count of open files that included files of earlier tests.
- `test_scene_and_thumbnails` still fails here. It allows 250 ms for a picture with software graphics. This container needs 288 ms, and 297 ms for the baseline, so the change did not cause it. The limit was not changed.

The tests that were touched by the fixes were run again, not the whole suite.

Windows PC, build `bf08f6e`: 206 tests, 201 passed, 5 skipped, none failed. The window tests ran against the same build in a separate copy. `test_scene_and_thumbnails` measured 2.2 ms for a typical picture, with a limit of 33 ms. In the installed editor, on a copy of the project, the creature walked 1.13 m in 4 s with a lean of at most 12°, and hovering lifted it by 0.28 m, both in real time.
