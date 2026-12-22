# Phase 07 · Agents, simulation and training

Qualified on 22 December 2026 on branch `implementation/phase-07-agents`, built on the phase 06 commit `5f0904d` with SLAI `ffc6e109d6c00e6747fe8d3c179e266a44be3d82`. SLAI was not changed. Versions: MuJoCo 3.3.7, PyTorch 2.16.0 on the CPU, worker protocol 1.0.

## Results

| System | Python tests | Native tests |
| --- | --- | --- |
| Windows 11 Pro 10.0.26300 x64, i9-12900K, 32 GB, NVIDIA RTX 3070 Ti, CPython 3.12.10 | 196 tests: 190 passed, 5 skipped, 1 not run yet | 2 of 2 |
| Linux container, 4 cores, CPython 3.12.3, Mesa software OpenGL on a virtual display | 196 tests: 195 passed, 1 applies to Windows only | 2 of 2 |

**Windows.** The modules ran one after another next to an unrelated job that used about five cores and 28 GB of memory. The skips are three tests for POSIX directories and two that need the Windows right to create symbolic links. The test of the frame time (`Preview.test_scene_and_thumbnails`) and the benchmark wait for that job to end. The native tests ran on `70cf4d7`. The C++ code has not changed since then.

The first Windows run failed in the training tests and led to four corrections:

- SLAI prints a check mark when its Learning Agent starts. The Windows code page has no such character, so training was unavailable. The worker now runs in UTF-8 mode.
- SLAI's checkpoint paths passed the limit of 260 characters with the default state folder. The policy folder now uses the long path form.
- A second close of a lab returned while the first was still ending the worker, so its files were still open. The second caller now waits.
- One new test could not delete its own long paths. Its cleanup is corrected.

After these corrections all training, worker and window tests were repeated on Windows and passed.

**Linux.** The suites ran in up to three processes at once. Three tests need another system or environment and are skipped in the standard run. Two of them ran separately and passed: the SPADRA assets (SPADRA `39fb5b1`) and the worker without PyTorch. The third checks a process rule that exists only on Windows.

One test failed in the first full run. It limits the median frame time of software drawing to 250 ms and measured 272 ms while SLAI's own suites used the same four cores. It passed when repeated alone on the unchanged build. Then a drawing error was found in the screenshots: a light in line with the camera left four black pixels on a floor. It is fixed. The new test failed before the fix and passes after it. After that fix the drawing tests ran again, not the whole suite. After the Windows corrections, all tests that start a worker or a window ran again. In that run four parts failed on time limits and one had no display, directly after the container had restarted. One playback test measured a clock difference of 0.18 s instead of at most 0.12 s while three windows were drawn in software at once. All of them passed when repeated, the playback test three times alone.

SLAI's own suites at the pinned commit, with torchvision, librosa and its other optional packages installed:

| Suite | Passed | Skipped |
| --- | --- | --- |
| tests/learning, checkpointing included | 91 | 0 |
| tests/compliance, Governance | 510 | 0 |
| tests/test_communication_*, tests/test_execution_* | 183 | 3 |
| applications/tools/tests | 106 | 0 |
| tests/spatial_formats, SGEO | 754 | 0 |
| tests/agents | 932 | 5 |

The skips need the LSTP submodule, a second POSIX user, a checkout of the previous communication release, and a SciPy version that SLAI has verified for resumable optimization (5). SEngine uses none of these. SLAI has no separate test file for its Simulation Agent. SEngine's tests execute it directly. SLAI's remaining suites, for example language and document formats, were not run.

GitHub Actions cannot start jobs because the account is locked by a billing issue. The workflow and Python 3.10 and 3.11 are untested.

## Training runs

Both runs used the installed command line with the default specification and seed 1. This table shows the Linux system. Success is the share of 48 episodes. Every saved version was measured on the same fixed seeds. The best one was then measured once on held-out seeds.

| | arm-reach | drop-target |
| --- | --- | --- |
| Policy before training, fixed seeds | 0 % | 0 % |
| Selected version, fixed seeds | 96 % (step 80 of 100) | 100 % (step 50 of 60) |
| **Selected version, held-out seeds** | **98 %** | **100 %** |
| Random controller, held-out seeds | 0 % | 15 % |
| Reference controller, held-out seeds | 98 % | 100 % |
| Mean final distance, held-out seeds | 0.029 m | 0.008 m |
| Decisions, refused decisions | 93,216, 0 | 47,424, 0 |
| Learned decisions | 66,391 | 30,400 |
| Time | 154 s | 49 s |
| Parameter hash | `02d240610d5b0578…` | `af2c16498863466977…` |
| Checkpoint | `s00000080-fd2fe4a3382c` | `s00000050-6eb77a37af27` |

One training seed per task is not a statistical statement about the learning method. The arm's success moves between 81 % and 96 % from step 20 on, which is why the version is selected.

The same commands on the Windows system:

| | arm-reach | drop-target |
| --- | --- | --- |
| **Selected version, held-out seeds** | **98 %** | **100 %** |
| Random controller, held-out seeds | 0 % | 15 % |
| Reference controller, held-out seeds | 98 % | 100 % |
| Decisions, refused decisions | 92,238, 0 | 47,424, 0 |
| Time, next to the other job | 155 s | 66 s |
| Parameter hash | `85b006fb1a7d98c5…` | `e842b606c26f241b…` |
| Checkpoint | `s00000060-96557bcafddf` | `s00000050-ae085deb6ac6` |

The hashes differ between the systems. A policy hash is reproducible on one installation, not across platforms.

**Payload sweep** of the arm policy, trained without payload, 20 episodes per value:

| Payload | Policy | Reference | Random |
| --- | --- | --- | --- |
| 0 kg | 100 % | 90 % | 0 % |
| 2 kg | 90 % | 100 % | 0 % |
| 5 kg | 90 % | 90 % | 0 % |
| 10 kg | 80 % | 60 % | 0 % |

This is the Linux run. On Windows the policy reached 90 % at every payload and the reference 85, 100, 90 and 60 %. 240 episodes took 26.7 s and 27.4 s. On Linux the 95 % intervals of the rewards overlap at every payload, so no ranking of policy against reference follows from it. On both systems `sengine reproduce` repeated the recorded experiments and a played round with identical final states.

## What the tests prove

| Requirement | Test |
| --- | --- |
| Parameters change, success rises on unseen seeds, same specification gives the same hash | [Learning](../../tests_py/test_training.py) |
| Pause, save, rollback, stop, time limit, worker death and recovery | Control |
| Stale, repeated, reordered, foreign and forged requests change nothing. Expired and revoked grants are refused. Evaluation cannot learn | Authority |
| Damaged checkpoints and foreign tasks are refused | Damage |
| A proposal works once and only for its state | Advice |
| Default off, isolated projects, restart, full disk | Boundaries |
| Native tasks, seeds, masks, rewards, branching, replay | [test_tasks.py](../../tests_py/test_tasks.py) |
| Real window: train, measure, sweep, play, advice, keys, closing | [test_studio.py](../../tests_py/test_studio.py) |

## Measurements

Linux system above, [benchmark_training.py](../../tests_py/benchmark_training.py), single observations.

| Measure | Value |
| --- | --- |
| Native decisions per second, one thread | arm 2,914, drop 14,710 |
| Training decisions per second with 1, 16, 48 parallel episodes | 178, 845, 915 |
| Median and 95 % time per batch at 16 episodes | 10.6 and 14.7 ms, 60 % of it in the worker |
| Evaluation decisions per second | 887 |
| Simulation Agent decisions per second | 681 |
| Save one checkpoint | 16 to 23 ms |
| Start of the lab process, capability proofs included | 13.5 s |
| Memory of worker and host | 750 MB and 70 MB |

Before this phase none of these operations existed. The workspaces were disabled and the host refused training.

## Screens

From the real program with the arm run above: [Training](training-07/training.png), [Experiment](training-07/experiment.png), [Game](training-07/game.png). The same screens on the Windows system: [Training](training-07/windows-training.png), [Experiment](training-07/windows-experiment.png), [Game](training-07/windows-game.png).

## Coverage of the specification

| Section | State |
| --- | --- |
| 2. Agents | Four SLAI agents do work here: Governance, Spatial, Simulation and Learning. The service list names the provider of every operation. Adaptive, Planning, Reasoning, Control, Optimization, Prediction, STEM, Evaluation and the other agents are not connected. No operation of this release asks them for anything, and none is presented as if it did. |
| 3. Simulation and experiments | Complete for the two registered tasks. |
| 4. Training | Complete with one learning route, SLAI's external learning service on the CPU. `src/tuning` is not used. |
| 5. Governance and transport | Complete for the listed operations, on Linux and Windows. No agents exchange messages, so `src/communication` is not used. |
| 6. Proof | Open: the benchmark and the frame time test on Windows, and GitHub Actions. Two symbolic link tests are skipped on Windows without the right to create such links. They pass on Linux. |

## Limits

- Comparison controllers and success criteria belong to SEngine's tasks. Statistics over episodes come from the Simulation Agent.
- Two registered tasks. Documents made in the Scene workspace cannot be trained on.
- The arm moves in one plane, with box colliders and ideal joints. Masses and torques are estimates. No result applies to real equipment.
- A job that continues from a saved version is not bit-identical to a job that never stopped.
- One job at a time per project. Training uses the CPU.
- Weights stay in the worker state of one computer. A project alone shows results but cannot run its policies.
- Evidence files have a digest against damage, not a signature.

## Reproduce

Install `[editor,test]` and `requirements-training.txt` as in the [editor guide](../EDITOR.md), set `SLAI_ROOT`, `SLAI_WORKER_PYTHON` and `SPADRA_ROOT`, and run from the repository:

```sh
python -m unittest discover -s tests_py -v
python tests_py/benchmark_training.py
python -m slai_engine schema
ctest --test-dir build/native -C Debug --output-on-failure
```

The training runs use the commands in the [training guide](../TRAINING.md#command-line). For the SLAI suites, run `python -m pytest` with the paths in the table from a checkout of the pinned commit.
