# Phases 08 to 12 · Correctness, environments, training, editor and production

Work on branch `implementation/phase-08-12`, 22 December 2026. Baseline: `main` at `b98a18cd419718115717d8fac14e581527516531`. SLAI stays at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82` and was not changed. Its `main` was still at `8b14b87`, which differs from the pin only in files that SEngine does not load. Versions: MuJoCo 3.3.7, PyTorch 2.16.0 on the CPU, worker protocol 1, SEngine 0.1.0.dev2.

## Results

The first complete run was on a clean clone of commit `0c9fcd9`. The start limit of the worker (120 s) and the fix for reopening a project came after it, both from findings on Windows. After the first, all modules ran again on `dd7177e`. After the second, on `4dc8ce4`, the modules with a window and test_isolation ran again. Later commits change tests and documents only.

| System | Python tests | Native tests |
| --- | --- | --- |
| Linux container, 4 cores, CPython 3.12.3, Mesa software OpenGL on a virtual display, real SLAI worker with PyTorch | 280 tests: 277 passed, 3 skipped, 0 failed | 2 of 2 |
| Windows 11 Pro x64, i9-12900K, 32 GB, NVIDIA RTX 3070 Ti, CPython 3.12.10, real SLAI worker with PyTorch | 280 tests: 274 passed, 6 skipped, 0 failed | 2 of 2 |
| The same container, CPython 3.10.22 and 3.11.18, no worker and no display, commit `0c9fcd9` | 278 tests each: 124 passed, 154 skipped because they need the worker or a display, 0 failed | built with the wheel |

Two of the three skipped tests ran separately and passed: the SPADRA assets (SPADRA `39fb5b1`) and a worker without PyTorch. The third checks a process rule that exists only on Windows. The modules without a window ran three at a time, those with a window one after the other. The baseline had 196 tests, all of which passed here too before the work began, apart from the same skips. SLAI's own suites were run for [phase 07](training-07.md#results) at the same pin and not again.

**Windows.** The program is installed from a wheel of `4dc8ce4` (SHA-256 `f6440ff18056d3dd…`) and starts and closes cleanly. The run found two faults. A project opened again while its last edit was being saved refused to work: a fault of the program, fixed in `4dc8ce4` with a test that fails on the old code. One queue test sometimes cancelled its first operation before that had started: a fault of the test, fixed in `bb1925e`. Every module then ran on the final program. Three of the skipped tests are for POSIX directories, two need the Windows right to create symbolic links, and one needs a worker without PyTorch, which passed separately. The two about symbolic links pass on Linux and are not proved on Windows. The native tests ran on `dd7177e`, and the C++ code did not change after it.

**After the complete runs.** Started without arguments, the editor had no SLAI connection and could not open any model. The tests had always passed the connection along. Commit `1fe2bdc` finds the documented installation, asks for what is missing and keeps naming the cause when a worker cannot start. It adds two tests, so there are 282. The complete suite did not run again on it. On Linux the modules with a window, test_isolation, test_foundation, test_bridge and test_audit passed. On Windows test_bridge, test_isolation and the two classes for the start of the editor passed on the installed wheel (SHA-256 `ef795be4de6f168b…`), and models opened with the saved connection and without any.

**Clips in tasks and the new look.** Commit `3fd3553` was tested on a clean Linux build with every module. Three tests ran out of time while three groups shared four cores, and passed alone. On Windows eight modules ran on `eb77253`, one commit earlier: 157 tests, 152 passed, 5 skipped, 0 failed. The other modules did not run there. Screens in this record show the older colours.

**Not verified:** GitHub Actions cannot start jobs because the account is locked by a billing issue. macOS is not supported.

Commands, with `SLAI_ROOT` and `SLAI_WORKER_PYTHON` set as in the [setup](../SLAI_INTEGRATION.md#linux-installation) and a display for the window tests:

```sh
python -m unittest discover -s tests_py -v
cmake --preset native && cmake --build --preset native && ctest --test-dir build/native --output-on-failure
sengine schema | cmp - api/schemas/v1.json
python tests_py/benchmark_training.py
```

The tests that measure time need the computer for themselves.

## The whole way through the window

[test_workflow.py](../../tests_py/test_workflow.py) starts the real program with an empty project and uses the controls of the window: build a crane from primitives, make a lift and a hinge, set limits, pose it with the Reach tool, run it with physical joints, export the run, save, close and open again, turn the scene into an environment, train on it, let the trained policy play, compare it in an experiment, stop the program without closing the project, and recover with undo intact. A second test shows all six workspaces at 1000×620, 1280×720 and 1672×941 and checks that nothing is cut off.

| | |
| --- | --- |
| [Own scene, trained](production-12/workflow.png) | [Task on the test cell](production-12/training.png) |
| [A game with stages](production-12/stages.png) | [Contact forces](production-12/forces.png) |
| [Repeated training](production-12/repeats.png) | [Experiment](production-12/experiment.png) |

## Training

Installed command line, default specification, 48 episodes per evaluation, seeds that training never uses for the held-out columns.

| | arm-reach | drop-target | Joint of the test cell | Balance a pole on a cart |
| --- | --- | --- | --- | --- |
| Made from | built in | built in | `environment draft` of the library scene | a scene and definition written for the test |
| Runs | 1 | 1 | 3, seeds 1 to 3 | 3, seeds 1 to 3 |
| Policy before training, fixed seeds | 0 % | 0 % | 0 % | 0 % |
| **Selected version, held-out** | **98 %** | **100 %** | **100 %, 100 %, 100 %** | **100 %, 100 %, 100 %** |
| Random controller, held-out | 0 % | 15 % | 4 % | 0 % |
| Reference controller, held-out | 98 % | 100 % | 100 % | 100 % |
| Refused decisions | 0 | 0 | 0 | 0 |
| Time of one run | 109 s | 40 s | 100 to 117 s | 168 to 180 s |

The two built-in tasks end with the same parameter hashes as in [phase 07](training-07.md#training-runs), `02d240610d5b0578…` and `af2c16498863466977…`. The changes to the native engine, the tasks and the trainer did not move a single bit of them. All held-out episodes of the policies were repeated with identical states, contacts, observations and rewards. No policy here is better than the reference controller, and none is claimed to be. Three runs are few: they show that learning is not luck of one seed, not how often it fails.

## Measurements

Linux container, 4 cores, both versions one after the other on the idle machine, two observations each.

| Measure | `b98a18c` | This version |
| --- | --- | --- |
| Edit of the test cell (18,862 triangles), transform or component, until committed | 3.3 to 3.9 s | 2.3 to 2.5 s |
| Edit of a material | 3.2 to 3.9 s | 2.2 to 2.6 s |
| Start of the lab for an experiment without a policy | 10.8 s | 5.7 to 7.0 s |
| Start of the lab for training | 9.3 to 12.3 s | 9.4 to 10.0 s |
| Training decisions per second, 1 / 16 / 48 worlds | 198 / 851 / 1,124 | 236 / 1,016 / 1,438 |
| Evaluation decisions per second | 1,038 | 1,291 |
| Simulation Agent decisions per second | 944 | 1,152 |
| Native decisions per second, arm / drop | 4,643 / 19,845 | 4,570 / 24,917 |
| Native tick with 16 balls, median | 155 µs | 130 µs |
| Save one checkpoint | 14 to 20 ms | 13 to 17 ms |
| Memory of worker / host | 746 / 76 MB | 750 / 86 MB |

The historic values of phase 07 (13.5 s, 3 s, and 178 / 845 / 915) came from the same kind of container on another day. The table compares two versions on one day.

The same benchmark on the Windows system above, one observation with the processor idle: 223 / 1,249 / 1,683 training decisions per second with 1 / 16 / 48 worlds, 1,357 in evaluation, 834 through the Simulation Agent, 4,437 / 25,714 native decisions for arm / drop, 10.1 s to start the lab, 53 to 65 ms per checkpoint, 350 / 72 MB. The Windows values of phase 07 were measured beside another heavy job and are no fair comparison.

The start for training is not faster: most of it is the import of PyTorch and of SLAI's agents. The remaining time of an edit is SLAI's validation, serialization and reopening of the whole document. Neither can be skipped without giving up a check.

Long use: 2,227 episodes in one process stay at 61 MB from the 500th on. 30 edits leave the worker at 587 to 589 MB and the host at 70 to 72 MB.

## Closure of the findings

The specification names the findings F01 to F45 by section. It gives no separate title for each number, so this table follows the sections and the areas they describe.

| Findings | What was wrong or missing | What it is now | Proof |
| --- | --- | --- | --- |
| F01, F02 | Late results could reach another project, and a cancel could skip cleanup | Work carries project, document, revision and session. Closing always ends the old process. The queue has a limit. Windows showed one more case: a project opened again while its last edit was being saved refused to work. It now reads the project behind that edit | [test_isolation.py](../../tests_py/test_isolation.py) |
| F03 | Two callers could both start a job | One atomic admission. A busy lab says so | test_audit `Admission`, `Services` |
| F04, F19, F21, F22, F37 | All capabilities started at once and one failure closed the others | Each one starts and proves itself with its first use. Failures stay local, Governance fails closed | test_audit `Lazy`, test_training `Authority` |
| F05, F24, F38, F41 | Settings named backends that are not installed, `workers` had no effect, limits differed from the runtime | Settings name what runs. `lanes` limits worlds, `max_workers` limits processes. The old key is refused with an explanation | [test_foundation.py](../../tests_py/test_foundation.py), test_audit `test_f38…` |
| F06 to F08, F18, F25, F30, F31, F36 | Training knew two fixed tasks and never the scene of the user | One compiler from SGEO to native bodies serves runs, training, experiments and games. Environments are typed, checked and frozen under their digest | [test_authored.py](../../tests_py/test_authored.py), [test_authoring.py](../../tests_py/test_authoring.py) |
| F09 to F12, F28, F32 | Physics ran on the interface thread, colliders and recordings could grow without a limit, every edit compiled the whole scene | A physics thread, bounded colliders and recordings, shared native models, reuse of unchanged surfaces | [test_simulation.py](../../tests_py/test_simulation.py), test_documents `test_incremental`, tests_c |
| F13 | Limits were not enforced in every phase | Host and worker enforce the signed budget, also inside an episode and in the last evaluation | test_audit `Limits`, `Time` |
| F14 | An easier scenario could outrank a harder one | Versions rank only within one scenario and one set of seeds. A changed scenario starts a new policy with its origin | test_audit `Selection`, `Weights` |
| F15, F16 | Evidence was not bound to weights, old versions were unreachable | Every load checks project, model, version, hash and environment. Every kept version can be loaded | test_audit `Weights` |
| F17, F18, F23 | No way to train on, judge or deploy into an own scene | The same frozen environment in training, evaluation, games and experiments, with noise, latency and changed physics, repeated over seeds | test_authored `Deployment`, test_authoring `Learning` |
| F20 | A client could change a proposal to another legal action | A ledger of issued proposals. Exact, once, 5 minutes, and Governance is asked again before the effect | test_audit `Proposals` |
| F26, F27 | The specification does not name them in any section | Neither fixed nor refuted, because their text is not known | |
| F29 to F35 | Workspaces showed colliders in place of the scene. No contact forces, inverse kinematics, events, exports or lasting undo | All of these work on the one open document and are part of the workflow above | test_workflow, test_authoring, test_editor |
| F39, F40 | A crash between weights and evidence lost a version. Quotas counted records, not files | A note before the commit lets the next start finish the save. Quotas count real files and bytes. Clean up keeps what is in use. Versions move between projects without a key | test_audit `Weights`, `Packages` |
| F42 to F45 | One repeated episode stood for a whole experiment, and only its last pose was compared | Every episode is repeated and compared in all its states. The count is shown. Another build is compared within 1e-6 and named as such. Intervals for success and reward | test_audit `Repeating`, `Services` |

## Limits

- Not available: skinned meshes, blending of clips, closed joint chains, springs, soft bodies, fluids, continuous actions and training on a GPU. Documents with skins or constraints are refused with the reason, never shown wrongly.
- Four SLAI agents work here: Governance, Spatial, Simulation and Learning. Animation, Planning, Reasoning, Control, Optimization, Quality and Provenance are not connected, see [how the agents work together](../SLAI_INTEGRATION.md#how-the-agents-work-together).
- The reference controller is hand-written and senses the exact state. On hard scenes it can fail.
- Colliders are boxes, spheres and convex hulls. Masses without a given value are estimates from volume and density. Nothing here applies to real equipment.
- Exact repetition holds on one build. Windows and Linux learn different policies from the same seed.
- Held-out seeds are fixed. Someone who trains many policies and keeps the best held-out result has selected on them. The program never does.
- On Windows a very long path to the worker data stops the worker while it loads a document. Keep that folder near the start of a drive or in the user folder.
- Policies belong to the folder of their project on one computer. In a copied or moved project they are refused with "Invalid asset." Move them with an exported package.
