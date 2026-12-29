# Training, experiments and play

![Training workspace](qualification/training-07/training.png)

SEngine trains policies in its own native simulation. SLAI's Learning Agent chooses actions, learns from measured results and owns the saved versions. SLAI's Simulation Agent simulates alternatives. SLAI's Governance authorises every request. SEngine contains no learning algorithm of its own.

## Install

Use the [editor installation](EDITOR.md#install-on-windows) or the [Linux worker setup](SLAI_INTEGRATION.md#linux-installation) with `requirements-training.txt` in the worker environment. If a package is missing, the Training workspace and the command line name it. Experiments without a policy work without these packages.

## Tasks

| Task | World | Actions | Success |
| --- | --- | --- | --- |
| `arm-reach` | The library robot arm on its plinth next to the crate. Three joints with motors, 10 decisions per second. | Hold, or move the set point of one joint by 0.06 rad | Grip point within the tolerance of the target for 3 decisions |
| `drop-target` | The drop fixture: a 1 kg ball falls 1.9 m, 60 decisions per second. | Hold, push left, push right | Ball lands within the tolerance of a line |

These two are built in. Every other task is an [environment that you make from a scene](ENVIRONMENTS.md), and everything below applies to it as well.

[tasks.py](../src/slai_engine/simulation/tasks.py) registers the built-in tasks. A task fixes its units, time step, observations with scales, actions with a legality mask, reward terms, outcomes and limits. Their fingerprint is part of every policy. A policy cannot load into another fingerprint. Callers can change only the listed parameters inside fixed ranges, and cannot send code, files or free physics.

Seed, parameters and actions define an episode completely. Repeating them gives the same bits on the same installation. Every experiment, round and evaluation keeps what is needed to repeat it.

**Validity.** The built-in arm has the link lengths, rest pose, axes and limits of the library asset, which a test compares. Masses, torques and box colliders are engineering estimates. Joints are ideal, links are rigid, and the motion is planar. The arm must not touch its surroundings. Contacts between links that share a joint are not simulated. This is not a model of a specific product, and a policy trained here is not fit for real equipment.

## A training job

1. Governance decides, registers the dataset, the model and the run, and signs a grant for this job.
2. The random and the reference controller are measured on the fixed seeds.
3. Each update simulates a batch of episodes in parallel native worlds. The Learning Agent proposes one action per world. SEngine checks it against the present state and executes it, then reports the measured reward.
4. After each interval the policy acts greedily on the fixed seeds. It cannot learn while it is evaluated. The version is saved with these results.
5. At the end, the version with the best result on the fixed seeds is measured once on held-out seeds, next to both comparison controllers.
6. The host simulates every episode of that last evaluation a second time and records how many were identical.

Training, fixed, held-out and experiment seeds come from separate ranges. Every version also records which training episodes its weights learned from, including those of the versions it grew from. A version that was judged on one of them is refused. Runs that learned from the same episodes cannot be combined as repeats.

Every result names its conditions: help from outside, the strength of wings, the limit of every actuator, contact model, solver, time step, sensor noise and latency. A version that was trained with help is marked **with help**. Records from before this say **not recorded**.

| Control | Effect |
| --- | --- |
| Pause, resume | Stops between two decisions |
| Save version | Evaluates and saves the present policy |
| Roll back | Puts a saved version back into the running job. Unfinished episodes are dropped |
| Stop | Drops unfinished episodes, saves, and runs the final evaluation. A second stop ends at once |
| Repeats | Trains again from the next seeds, up to 10 times, and shows the spread over the runs |
| Clean up | Deletes versions that are not the best, not among the 8 newest and not used by an experiment or a round |
| Budget | Limits updates, active minutes, parallel episodes and evaluations. Pauses do not count. The last evaluation has its own allowance of 5 minutes. A policy keeps at most 256 versions and 256 MiB |

The host and the worker both enforce the budget, also inside an episode. A job that runs out of time ends as `timed out`, never as finished.

Versions are compared only when they were measured in the same scenario, on the same seeds. Changing a parameter and continuing from a saved version therefore starts a new policy that names its origin.

On one installation, the same specification from zero gives the same policy hash. Windows and Linux give different hashes with similar results. A job that continues from a saved version, or after a rollback, draws its exploration from a new seed, so it differs from a job that never stopped.

If the worker dies, the job fails and the saved versions stay. Start from one of them to go on. Results are written as whole files or not at all.

## Command line

Every command prints JSON lines. Errors use the [exit codes](ARCHITECTURE.md#diagnostics-and-artifacts) of the engine.

```sh
args="--project $PWD/demo --slai-root $SLAI_ROOT --worker-python $SLAI_WORKER_PYTHON --key-file $PWD/governance.key"
sengine create --project "$PWD/demo"
sengine train $args --enable-training --task arm-reach --name Arm
sengine policies --project "$PWD/demo"
sengine experiment $args --policy MODEL --kind sweep --axis payload=0,2,5,10
sengine experiment $args --task drop-target --kind sensitivity --controllers reference
sengine play $args --policy MODEL/VERSION --seed 3
sengine reproduce --project "$PWD/demo"
sengine train $args --enable-training --task arm-reach --repeats 5
sengine export $args --policy MODEL --file "$PWD/arm.sengine.json"
sengine import $args --enable-training --file "$PWD/arm.sengine.json"
sengine prune $args --enable-training --policy MODEL --keep 8
sengine evidence list --project "$PWD/demo"
sengine evidence export --project "$PWD/demo" --id EXPERIMENT --file "$PWD/result.csv"
```

`--set name=value` changes a task parameter. `MODEL` alone means the best version. `reproduce` needs no worker. It repeats every episode of every experiment and every round. States, contacts, observations, rewards and the ending all have to be identical, and it fails if one differs. Ctrl+C stops a job in the same way as the Stop button.

Editor and command line use the same files. Close the editor project before you train on it from the command line, because both need the private state of the lab.

If a policy stands still from the first evaluation on, the usual learning rate may be too large for that task. In the [pilot](qualification/hardening-14.md) a learning rate of 1, a discount of 0.95 and an entropy of 0.01 learned a task that the usual settings did not.

## Several skills in one episode

[skills.py](../src/slai_engine/experiments/skills.py) plays a fixed chain of skills in one episode, from Python. Each skill names its driver (a saved policy, the reference controller or holding still), a condition that ends it, a limit of decisions, and what must hold before it starts. The task alone decides about success. A chain stops with a named reason when a skill does not reach its end, when a hand-off condition does not hold, when it is cancelled, when Governance denies the policy, when an action is stale, or when the scene has a new revision. It learns nothing and adds no agent.

## Files

| Place | Content |
| --- | --- |
| `training/<model>/<version>.json` | Specification, seeds, policy and scenario hashes, counts, evaluations with every episode, SLAI and engine versions |
| `experiments/<id>.json` | Design, every episode with its actions, how many were repeated exactly, 95 % intervals, effects, engine and platform |
| `environments/` | [Environments](ENVIRONMENTS.md#identity-and-files) and their frozen versions |
| `game/play.json` | Key bindings and the last 200 rounds |
| Private worker state, `policies/` | Weights and their manifests |

A project alone shows the results but cannot run the policy, because the weights are private worker state. To move one version, use **File > Export results** or `sengine export`. The file holds the weights, the evidence and the frozen environment, and no key. An import plays the evaluations again and keeps only what it measured itself.

An experiment moves the same way with `sengine evidence export` and a `.json` file. The import repeats every episode and refuses results that this build cannot repeat. A `.csv` file is a table of all episodes.

Older records without a fingerprint of the whole episode can only prove their final state. They are reported as `ending`, which is weaker than exact.

Exact repetition holds on one build. Another platform or build is compared within 1e-6 m and reward units, and reported as equivalent, not as identical.

## Runbook

| You see | Do |
| --- | --- |
| Package missing in the worker environment | Install `requirements-training.txt` there and start the job again |
| Training is disabled | Allow it in the Training workspace, or use `--enable-training` |
| Resolve the conflict before retrying | Another job or another program uses the lab. Stop it first |
| SLAI lab: stopped unexpectedly | Start the job again from the last version. `worker.log` in the private state holds the cause |
| A version is missing from the list | Its file is damaged. The status bar and `sengine policies` report it. Restore the file from a backup |
| `reproduce` fails | The build or the physics engine differs from the recorded one. Compare the versions in the file |

Results are in the qualification records of [this release](qualification/production-12.md) and of [phase 07](qualification/training-07.md).
