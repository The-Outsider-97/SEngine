# Phase 06 · Desktop editor

Qualified on 22 December 2026 from SEngine base `1eb9db6a22c602e13f252c10914e04f824937bd6` with SLAI `ffc6e109d6c00e6747fe8d3c179e266a44be3d82`.

## Results

| System | Python tests | Native tests |
| --- | --- | --- |
| Windows 11 x64, CPython 3.12.10, NVIDIA RTX 3070 Ti | 130 run, 0 failures, 6 skipped | 2 of 2 |
| Ubuntu 24.04 in WSL 2, CPython 3.12, Mesa software OpenGL on a virtual display | 130 run, 0 failures, 2 skipped | 2 of 2 |

Before this phase the suite on Windows ran 88 tests with 6 failures, 11 errors and 23 skips.

Skipped on Windows: three POSIX directory tests, two symbolic link tests that need a Windows privilege, and the benchmark that needs the SPADRA assets. Skipped on Linux: the SPADRA benchmark and one Windows-only process check.

The Windows count comes from one serial run of the command below, which took 304 s. The Linux tests ran in parallel processes.

One earlier Windows run had five failing tests, all around starting or stopping the SLAI worker. Four stops passed the 2 s limit for the worker to exit. One start was refused by the worker's version check, probably because a Git command passed its 5 s limit. That was not confirmed. The limits are now 10 s and 20 s, a slow exit is logged, and a slow Git command is reported as a timeout. A later run logged a clean exit that took 3.9 s and passed.

SLAI's own tests for the SGEO and spatial code, at the pinned commit and unchanged by this phase: 745 passed, 17 skipped because the optional `ezdxf` package was not installed.

GitHub Actions did not start any job for this branch. GitHub reports that the account is locked because of a billing issue. The workflow in this branch is therefore untested, and Python 3.10 and 3.11 are unverified.

## What the window tests cover

[test_editor.py](../../tests_py/test_editor.py) starts the real window with the installed native binding and the real SLAI worker, and sends mouse and keyboard events. It covers project creation, opening, saving, recovery and files changed elsewhere, layouts, floating and maximized windows, picking, all three handles, cancelled drags, undo and redo, number fields, rename, reparent, drag and drop, materials, physics fields, joints, limits, clips, keys, playback, recorded runs, replay, metrics, worker failure, cancel and restart, and accessible names. [test_library.py](../../tests_py/test_library.py) checks the bundled assets and compares the arm's clip with SLAI's own evaluation.

## Measurements

Windows system above, bundled test cell with 45 objects, single observations.

| Measure | Value |
| --- | --- |
| Installed program to visible window | 3.4 s |
| New test cell project, worker start included | 10 to 11 s |
| CPU time to submit one frame at 1672 × 941 | 3 to 4 ms median |
| Displayed frames during a run and during a clip | 99 and 62 per second |
| Commit of one edit in SLAI | about 3 s. The view shows the edit at once |
| Editor memory after opening | 323 MB |
| After 12 full recorded runs, and after 6 more edits | 335 MB, 351 MB |

The window was checked at 1672 × 941, at its minimum size, maximized, and at 150% scale.

## Compared with the designs

Screens from the real program: [Scene](editor-06/scene.png), [Rigging](editor-06/rigging.png), [Simulation](editor-06/simulation.png). The designs are in [docs/screnshot](../screnshot).

Intended differences:

- "Design preview" and "Illustrative scene" are replaced by live state.
- Axes show Z up everywhere because SGEO and the engine use Z up. Two designs show Y up.
- The arm has the joints Shoulder, Elbow and Wrist inside each other, as the rig requires. The Scene and Simulation designs list its parts at one level.
- The workshop around the arm is an own object, and values such as positions come from the authored assets.
- The arm, workshop and crate are modelled for SEngine and differ in detail from the pictures.

## Limits

- Training, Game and Experiment are disabled. Their services are specified in SEngine 07, which was not available.
- Edits commit one after another at about 3 s each. Fast edits queue up.
- Skinning, constraints, events and normal maps are not supported.
- Undo history lasts for the session.
- macOS is not supported.

## Reproduce

Install as in the [editor guide](../EDITOR.md) with `[editor,test]`, set `SLAI_ROOT` and `SLAI_WORKER_PYTHON`, activate the editor environment and run from the repository:

```sh
python -m unittest discover -s tests_py -v
python -m slai_engine schema
cmake --preset native
cmake --build --preset native
ctest --test-dir build/native -C Debug --output-on-failure
```

For the SLAI tests, use a checkout of the pinned commit with `tests/spatial_formats` and `tests/agents`, and an environment with the worker requirements, pytest, trimesh, shapely, scipy and manifold3d:

```sh
python -m pytest tests/spatial_formats tests/agents/test_spatial_constraint_analysis.py
```
