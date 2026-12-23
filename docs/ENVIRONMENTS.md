# Environments: turn a scene into a task

![Training on a scene of your own](qualification/production-12/training.png)

An environment is a scene of the project together with what can act in it, a goal, rules and events. The same frozen environment runs in training, experiments, games and replays. No source code changes for a new one.

## In the window

1. Build the scene, add joints in **Rigging** and colliders and bodies in the **Inspector**.
2. Open **Training** and press **New from scene**. Every joint gets a motor strong enough to hold what hangs on it, and the first goal works at once. A scene without joints gets a force on its first dynamic body.
3. Change the sections below. Each change is checked against the physics engine at once and saved. **Undo** covers the scene, not these settings.
4. Press **Try 20 episodes** to run the comparison controllers. Then train, experiment, or play it in **Game**.

| Section | What it sets |
| --- | --- |
| Goal | Bring a point to a target, bring a joint to a value, last until the end, or make events happen. Tolerance, how long to stay, longest episode |
| Actions | Which joints have a motor, with step, strength, lead and speed. What the other joints do: swing freely, or repeat a clip. Which bodies can be pushed, with force and axes. Physics rate and ticks for each decision |
| Events | Up to 8. An object enters a box, a joint is in a range, two objects touch, or time has passed. An event pays once, can win or lose the episode, and can wait for an earlier one, so events form stages |
| Failure rules | Up to 16. The episode fails when something touches, a joint leaves a range or an object leaves a box |
| Observations | Further joints to observe and the free height below the point |
| Reward | Weights of progress, success, failure, time and effort |
| Start and physics | Random joint values and positions, density and damping |

The Task section above changes the physics without changing the environment: tolerance, gravity, sensor noise, mass, friction, motor strength, spread of the start, action delay and episode length. These can be swept in an experiment.

A scene that is edited afterwards gives a new frozen environment. Policies and experiments keep the one they were made with, and the window says which one is on show.

## From the command line

```sh
flags="--slai-root $SLAI_ROOT --worker-python $SLAI_WORKER_PYTHON --key-file $PWD/governance.key"
sengine environment draft --project "$PWD/demo" --document DOCUMENT --file "$PWD/task.json" $flags
sengine environment save  --project "$PWD/demo" --file "$PWD/task.json"
sengine environment list  --project "$PWD/demo"
sengine environment check --project "$PWD/demo" --id ID $flags
sengine train --project "$PWD/demo" --environment ID --name Mine --repeats 3 --enable-training $flags
sengine experiment --project "$PWD/demo" --environment ID --policy MODEL --kind sweep --axis mass=0.5,1,2 $flags
sengine play --project "$PWD/demo" --environment ID --policy MODEL $flags
sengine editor --project "$PWD/demo" --play "NAME OR ID" $flags
```

`draft` writes the whole definition as JSON. The [contract](../domain/contracts/authored.py) lists every field with its limits. The last command opens the project as a game. Without an SLAI worker it plays the last frozen version.

## What the engine makes of a scene

- A solid is an object with a collider, or with a dynamic body. Boxes, spheres and convex hulls are supported. Convex hulls are cut to at most 256 points along evenly spread directions, and the hull always lies inside the mesh.
- A revolute or prismatic joint with limits moves everything below it. Solids below a joint are welded to it. A dynamic body that hangs below no joint moves freely. The rest stands still.
- A moving solid without a mass gets one from its volume and the density of the definition, 1000 kg/m³ unless changed.
- Parts of one mechanism that touch at rest do not collide with each other. Notes in the window say so.
- With a clip, every joint without a motor gets a servo that follows the clip from its start, over and over. A joint that the clip does not move holds its pose. It is physical: contacts can stop it, and it pushes back. The policy does not sense it unless you observe the joint.
- Motors are position servos with an effort limit. They cancel gravity on their own joint. Joints are ideal, with damping only.
- Observations, their scales and the legal actions follow from the definition. A sensor exists for every motor, watched joint, rule, goal and event.
- The comparison controllers are part of the engine. **Random** picks legal actions. **Reference** is written by hand: it turns the joint that closes the gap fastest and solves the pose of the chain when that is not enough. It senses the exact state, so it is not an upper limit for a policy, and it can fail.

## Identity and files

`environments/<id>.json` holds what you edit. `environments/compiled/<key>.json` holds the frozen pair of definition and solids. The key is its SHA-256, so a score can never refer to another scene or other rules. The host sends the frozen environment to the SLAI worker in pieces, and the worker accepts it only if the digest is right. Frozen environments that no result uses are deleted.

## Limits

| Limit | Value |
| --- | --- |
| Motors, pushed bodies, actions | 12, 4, 32 |
| Observations | 64 |
| Decisions in an episode | 5 to 200 |
| Native bodies in a scene | 512 |
| Size of a frozen environment | 1 MiB |
| Clip that repeats | 2,400 ticks, 40 s at 60 ticks per second |
| Definitions and frozen environments in a project | 64 and 64 |

Actions are discrete. SLAI's external learning service at the pinned revision takes a list of actions, so there are no continuous policies. Not simulated: closed joint chains, springs, soft bodies, fluids, skinned meshes, joint friction and backlash. Nothing here is fit for real equipment.
