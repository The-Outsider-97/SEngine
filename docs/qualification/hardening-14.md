# Hardening after the audit of 29 December 2026

Baseline: `main` at `2d5f136308ab7bc5a020632df21d42cd47c6f179`. SLAI stays at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82` and was not changed. SPADRA for the tests: `39fb5b186bf6f1b6eabaf9a363035957871bdcbf`. MuJoCo 3.3.7.

## State of each item

| Item | State |
| --- | --- |
| E01 Reproducible qualification | Passes on this computer, see [Tests](#tests). **GitHub Actions has not run this code.** The newer SLAI does not work with SEngine, see [below](#the-newer-slai) |
| E02 Models of SPADRA Modeller | Done. [How it works](../SGEO_INTEGRATION.md#files-with-a-source-of-another-program) |
| E03 Ownership and end of a live run | Done |
| E04 Seeds, evidence and pilot | Done. The pilot shows a large spread between learner seeds |
| E05 Conditions, physics fixtures, skills | Done. A chain of skills showed no advantage |
| E06 Clearance suggestion | Done, with boxes around the objects as its measure |
| P2 Compile cache, lanes | Measured. Nothing was changed because of it |
| P2 All others | Deferred, not started |

## Confirmed defects

| Defect | Fix | Regression test |
| --- | --- | --- |
| An edit of a Modeller file here was lost at the next save in Modeller, without a word | The first edit needs an independent version. A save never replaces the editable model with it | [test_ownership.py](../../tests_py/test_ownership.py) |
| Requests to a live run could wait forever when its thread ended or stalled | Every request ends with a result, `cancel`, `run_unavailable` or `run_timeout`. `close` can be repeated | [test_simulation.py](../../tests_py/test_simulation.py), 7 new tests |
| Learner seeds 1 and 901 name the same training episodes, but counted as independent runs | Versions record their training episodes, and overlapping runs are refused | [test_audit.py](../../tests_py/test_audit.py) `Selection` |
| An older record without a fingerprint of the whole episode was reported as exact repetition | It is reported as `ending` | test_audit |
| Results did not say when a balance torque or stronger wings helped | `conditions` in every new record, and a mark in the window | [test_physics.py](../../tests_py/test_physics.py) `Assistance` |
| The native engine accepted a joint that carries nothing, and its own test failed. This came with `f6d89f6` | It is refused. A joint that carries only joints stays allowed | [runtime.cpp](../../tests_c/runtime.cpp) |
| A side column cut off 2 pixels of its fields with a wider font | The column is as wide as its fields need | [test_authoring.py](../../tests_py/test_authoring.py) |

## The CI failure

Run 51428087449 has this message: "The job was not started because your account is locked due to a billing issue." No code had failed. The workflow now has no fail-fast, so one failing job does not hide the others. The worker job also checks out SPADRA for the ownership tests. Its steps were followed by hand under Linux, but Actions itself has not run them.

## The newer SLAI

SLAI-v.2.5 at `a13940450300c7241837fa631117a0a014039dce` with SPADRA `c3340563` ran in its own environment: 253 of 266 tests ran and 16 groups failed. Commit `70de9230` requires evidence for all agent input (rule GOV-CLS-02), and SLAI's classifier accepts only numbers and booleans. SEngine could only pass by vouching for its own input, which would defeat the rule. The lock, the workflow and the guides therefore keep the old revision. The next step is a decision in SLAI about how a host supplies this evidence.

SPADRA has a lock of its own at `68c920c4`. All 445 file hashes in it match.

## Pilot

[benchmark_pilot.py](../../tests_py/benchmark_pilot.py), Linux, [all numbers](hardening-14/pilot.json). A cart of 4 kg is pushed past a pillar to a target. Five learner seeds, 60 updates of 16 episodes each, then 96 held-out episodes per controller. The second group starts outside the training area: the same 96 seeds with twice the spread, of which 80 lie outside. This is a holdout of start positions. A policy is bound to one scene, so other scenes cannot be tested.

| Controller | Success, usual starts | Success, unseen starts | Collisions, unseen starts | Motor work, usual starts |
| --- | --- | --- | --- | --- |
| Policy, mean of 5 seeds | 60 % (20 to 100) | 55 % (15 to 95) | 5 % | 38 J |
| Reference | 16 % | 56 % | 44 % | 17 J |
| Random | 0 % | 0 % | 20 % | 45 J |

- Intervals are 95 % bootstrap intervals over the five learner seeds. That is a small number.
- Seeds 12, 13 and 15 reached every usual target. Seeds 11 and 14 learned nothing: their best version is the untrained one, which stands still.
- On usual starts the policies beat the reference by 44 points (4 to 84). On unseen starts there is no difference (-1, from -41 to 39). The reference drives straight at the target and does not avoid the pillar.
- Each training took 76 to 127 s. All repeated episodes were identical.
- **Choices made before.** The usual learner settings and shorter decisions learned nothing. The settings here were found with learner seed 1 on the fixed episodes, so the pilot starts at seed 11. An earlier run on Windows ended for lack of memory after two seeds, 96 % and 100 %. Its seed 11 learned, on Linux it did not: the two systems learn differently from the same seed.

## Physics

Free fall, the period and energy of a pendulum, friction, motor limits, internal motors and collider shape are compared with first principles at the time step, half and a quarter of it. The convex collider of a hollow object fills the hollow. That is a known limit, and a test states it.

## A chain of skills

[benchmark_skills.py](../../tests_py/benchmark_skills.py), Windows, [all numbers](hardening-14/skills.json). An arm on a rail drives to a station, stands still, rises and reaches a target. One learner seed, 60 updates, 48 held-out episodes.

| Controller | Success | Decisions | Motor work |
| --- | --- | --- | --- |
| One policy for everything | 48 of 48 | 36 | 21.1 J |
| Reference for everything | 48 of 48 | 26 | 12.7 J |
| Policy in a chain | 48 of 48 | 56 | 21.7 J |
| Best controller for each skill in a chain | 48 of 48 | 44 | 12.9 J |

For the last row the fixed episodes chose the reference for every skill, because both finished them equally often. The chain adds waiting and no success here. It does add named stops, which have tests: unreachable, cancelled, changed scene, stale action, failed hand-off and denied by Governance. The task is too easy to show whether a chain helps on harder ones. There is no reason yet to build more on it.

## P2 measurements

**Compile cache.** [benchmark_compile.py](../../tests_py/benchmark_compile.py), 20 edits, Windows, while other tests ran, [all numbers](hardening-14/compile.json). Both ways gave identical bytes after every edit.

| File | Cold p50 / p95 | Incremental p50 / p95 | Hits / misses | Kept buffers |
| --- | --- | --- | --- | --- |
| sunflower, 13 objects, 2.1 MB | 863 / 1,197 ms | 453 / 632 ms | 113 / 7 | 4.2 MB |
| crate, 3 objects, 0.16 MB | 55 / 93 ms | 31 / 47 ms | 53 / 7 | 0.3 MB |

**Lanes.** [benchmark_training.py](../../tests_py/benchmark_training.py) with the built-in arm, Windows, one observation each, on a quiet computer, [all numbers](hardening-14/lanes.json). Memory is what the processes used, not what Windows set aside for them.

| Lanes | Decisions per second | One turn, p50 / p95 | Processor cores in use | Host / worker |
| --- | --- | --- | --- | --- |
| 1 | 283 | 3.12 / 3.72 ms | 0.69 | 70 / 346 MB |
| 4 | 805 | 3.93 / 4.83 ms | 0.63 | 71 / 346 MB |
| 16 | 1,580 | 6.68 / 7.65 ms | 0.87 | 77 / 347 MB |
| 48 | 1,962 | 13.37 / 14.02 ms | 0.96 | 90 / 350 MB |

From 16 to 48 lanes the speed grows by a quarter, and two thirds of the time is spent waiting for the worker. The default of 16 stays.

## Tests

The final code is one source state, built as a wheel for each system. The Windows wheel for CPython 3.12 has SHA-256 `cf267bd4c7e42859…`, the Linux one `7b57e7d20edddbba…`. After these runs only documents changed.

| System | Python tests | Native tests |
| --- | --- | --- |
| Windows 11 Pro 10.0.26300, i9-12900K, 32 GB, RTX 3070 Ti, CPython 3.12.10, real SLAI worker with PyTorch, real windows | 377 tests: 371 passed, 6 skipped, 0 failed | 2 of 2 |
| Ubuntu 24.04 in WSL 2 on the same computer, CPython 3.12.14, real SLAI worker with PyTorch for the processor, software OpenGL on a virtual display | 377 tests: 375 passed, 2 skipped, 0 failed | 2 of 2 |
| Windows, CPython 3.10.11, 3.11.18 and 3.12.10, wheel alone | 377 tests each: 161 passed, 216 skipped, 0 failed | built with the wheel |
| Ubuntu, CPython 3.10.21, 3.11.16 and 3.12.14, wheel alone | 377 tests each: 165 passed, 212 skipped, 0 failed | built with the wheel |

- **First tries that failed.** On Windows test_simulation (4 of 17) and test_audit first stopped with "Could not allocate memory" while the Linux tests ran beside them. Both passed alone, on the same wheel. The first Linux round ended early inside test_editor, because the Linux system restarted, and found the narrow column. The table shows the complete second round.
- **Skipped.** On Windows: three tests of POSIX folders, two that need the right to make symbolic links, and the worker without training packages. On Linux: a process rule of Windows, and the same worker test, which passed separately with such a worker. Without a worker or the editor packages, everything that needs them is skipped.
- The wheels for the clean installs on Windows were built just before the fix of the column width, which touches three window panels that these runs skip.
- `sengine validate`, `sengine player --ticks 24` and the comparison of the schema passed in all six clean installs.
- **Baseline.** Before the changes, 259 of 259 Python tests without a window passed or were skipped (6) on Windows. The native tests were not part of that baseline and later turned out to fail there.
- **Not run:** GitHub Actions, and an update of the installed program.

```sh
python -m pip install ".[test]"
python -m slai_engine validate
python -m slai_engine player --ticks 24
python -m unittest discover -s tests_py -v
cmake --preset native
cmake --build --preset native
ctest --test-dir build/native -C Debug --output-on-failure
sengine schema | diff --strip-trailing-cr - api/schemas/v1.json
```

The complete rounds ran one process for each module or class, `python -m unittest -v NAME` in `tests_py`, with `SLAI_ROOT`, `SLAI_WORKER_PYTHON`, `SPADRA_ROOT` and `SPADRA_PYTHON` set. The counts were compared with discovery.

## Checked and rejected

- The failing CI run was not a defect of the code.
- Memory errors in two test runs were not a leak: 150 repeated work measurements added no memory. Another program used 62 GB of the 128 GB that Windows could commit, and the same tests passed later.
- A held-out set of other scene layouts for one policy is not possible, because a policy is bound to its scene revision.
- An own attestation to satisfy the newer Governance was rejected as a way around the rule.

## Migration and way back

- No file needs a migration. New fields in records are optional, and older records show `not recorded`. Frozen environments and policies keep their identity.
- An older SEngine refuses records with the new fields. Going back therefore needs the project folder as it was before, so copy it before the first use.
- The editor and the worker need the same new wheel.
- A task with a joint that carries nothing at all is refused now. The scene compiler never makes one.

## Remaining risks

- GitHub Actions has not confirmed any of this.
- SEngine stays on an SLAI revision that no longer gets the newer Governance rules.
- The clearance check compares boxes. It can call two objects too close that are not.
- Documents that were edited here before this protection may already differ from their Modeller source. A notice says so, but nothing can restore edits that were lost.
- Five learner seeds and one task say little about other tasks.
- One world of the built-in arm takes 65 MB, so many lanes need memory. When Windows runs out, a job stops with an error and saved versions stay.
