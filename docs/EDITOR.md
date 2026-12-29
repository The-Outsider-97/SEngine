# Desktop editor

![Scene workspace](qualification/editor-06/scene.png)

One window with six workspaces. Scene, Rigging and Simulation share one project, one selection, one undo history, one 3D view and one SLAI worker. Training, Game and Experiment use the same scenes as tasks, in their own native worlds and a second SLAI worker process. See the guides to [environments](ENVIRONMENTS.md) and [training](TRAINING.md).

## Install on Windows

You need Windows 10 or 11 x64, CPython 3.12, Visual Studio 2022 C++ build tools, Git and a graphics driver with OpenGL 3.3. The editor and the SLAI worker use separate environments. Run from the SEngine folder. `$base` can be any folder outside a project.

```powershell
$base = "$HOME\.sengine\install"
$env:SLAI_ROOT = "$base\SLAI"
git clone --filter=blob:none --sparse --branch SLAI-v.2.5 https://github.com/The-Outsider-97/SLAI.git $env:SLAI_ROOT
git -C $env:SLAI_ROOT checkout --detach ffc6e109d6c00e6747fe8d3c179e266a44be3d82
git -C $env:SLAI_ROOT sparse-checkout set applications/tools src checkpointing logs
py -3.12 -m venv "$base\editor"
py -3.12 -m venv "$base\worker"
& "$base\editor\Scripts\python" -m pip wheel --no-deps . -w "$base\dist"
$wheel = (Get-ChildItem "$base\dist\sengine-*.whl").FullName
& "$base\editor\Scripts\python" -m pip install "$wheel[editor]" pydantic==2.13.4 PyYAML==6.0.3
& "$base\worker\Scripts\python" -m pip install $wheel -r requirements-training.txt
& "$base\editor\Scripts\sengine" editor
```

`requirements-training.txt` adds PyTorch, OpenCV and Gymnasium, which SLAI's Learning Agent imports. Without training you can use the smaller `requirements-worker.txt`. The Training workspace then names the missing package.

To update, close the editor, get the new source, delete the generated folder `build\lib` so that removed files do not enter the wheel, then build the wheel and install it over the old one. The version number stays the same between development builds, so pip replaces the files only with `--force-reinstall`:

```powershell
& "$base\editor\Scripts\python" -m pip wheel --no-deps . -w "$base\dist"
$wheel = (Get-ChildItem "$base\dist\sengine-*.whl").FullName
& "$base\editor\Scripts\python" -m pip install --no-deps --force-reinstall $wheel
& "$base\worker\Scripts\python" -m pip install --no-deps --force-reinstall $wheel
& "$base\worker\Scripts\python" -m pip install -r requirements-training.txt
```

On Linux follow the [worker setup](SLAI_INTEGRATION.md) and add `[editor]` to the wheel in the editor environment.

With this layout the editor finds SLAI, the worker and a single existing key by itself. Whatever is missing is asked for when the first project or model opens, and remembered. You can change it under **Project > SLAI connection**. Choose the SLAI folder, the Python of the worker environment and a Governance key file. **Create a new key** writes a private one. Keep the key with the worker state: Governance records depend on it. The same values can come from the command line:

```powershell
& "$base\editor\Scripts\sengine" editor --project C:\work\cell --slai-root $env:SLAI_ROOT --worker-python "$base\worker\Scripts\python.exe" --key-file "$HOME\.sengine\editor\governance.key"
```

## Projects and files

- **New project** starts with the articulated test cell or an empty scene.
- Every edit becomes a checkpoint in the project at once. **Save** writes the current checkpoint to its `.sgeo` file. After a crash or a close without saving, the project opens with the newest checkpoint and says so.
- A file that changed outside SEngine is never replaced silently. The editor offers to open it as a new document or to continue from the checkpoint.
- Undo and redo survive a restart. When another program changed the document in between, the old steps are not offered.
- **Save selection as asset** stores the selected objects with their joints as a file for the Asset Browser.
- Older checkpoints are dropped when a project reaches 120 records or 48 MiB. The newest one of each document always stays.
- **Import SGEO** adds a copy of a file to the open scene. You can also drag files from the Asset Browser into the view. **Open SGEO** opens a file from the project, or copies an outside file into `assets/`.

### Models made in SPADRA Modeller

An SGEO file from SPADRA Modeller holds an editable model next to the ordinary objects. Modeller writes those objects again from its own model whenever it saves, so an edit made only here would be lost there.

- SEngine opens, simulates and compiles such a file as it is. The first edit asks once whether to make an **independent version**. The question lists what that version no longer has, such as dimensions, constraints or modifiers.
- The version keeps the document, its objects, clips and everything trained on it. It records which revision it came from. The tooltip of the name in the Inspector shows that.
- **Undo** past that first edit returns the original with its editable model.
- **Save** never replaces a file that holds the editable model with a version that lost it. It asks for another name.
- If objects were already edited here before this protection existed, a notice says that Modeller will not show those edits.


| Input | Action |
| --- | --- |
| Right drag, Alt+drag, arrow keys | Orbit |
| Middle drag, Shift+arrow keys | Pan |
| Wheel, + and − | Zoom |
| Click, Ctrl+click | Select, add to the selection |
| Click again | Select a part inside the selected object |
| Alt+click | Select exactly what is under the pointer |
| Q W E R | Select, move, rotate, scale |
| I | Reach tool in Rigging |
| X | Local or world handles |
| Ctrl while dragging | Snap to 5 cm, 5° or 0.1 |
| Esc | Cancel a drag |
| F, Home | Frame the selection, whole scene |
| Space, period, comma | Play or pause, next, previous |
| K | Add a key |
| Ctrl+1 to Ctrl+6 | Workspaces |
| F5, F6, Shift+F5 | Start, pause and stop the run, job or round |
| F11 | Large viewport |

One drag is one edit and one undo step. **Help > Keyboard and mouse** lists every shortcut. Panels can be resized, tabbed, floated and hidden. Each workspace remembers its own layout. **View > Panels** shows them again and **View > Reset layout** restores the default.

### Look

The window uses the dark colours that all SLAI applications share (`applications/tools/web/slai-ui.css` in SLAI). They are listed once, in [theme.py](../app/shell/theme.py). The logo comes from [assets](../assets): the yellow one in the taskbar, the white one in the dark title bar.

## Rigging

The Rig Hierarchy lists joints and the parts between them. Any object can become a fixed, revolute or prismatic joint. Drag the blue ring to pose the selected joint. With a track in the current clip this sets a key at the current time, otherwise it changes the rest pose. Limits that would cut existing keys are refused. The **Reach** tool poses a whole chain: drag the move handle of its last part, or type a position in the Inspector. The chain goes as close as its limits allow and says how far it is off.

In the timeline, drag keys to retime them, double-click a row to add one, and right-click for interpolation. SLAI validates each change. Playback runs in the native engine and matches SLAI's own evaluation.

## Simulation

![A finished run](qualification/simulate-14/run.png)

A run works on a copy. It never changes the document, and editing stays off while it runs.

1. Open the scene and choose **Simulation**. Nothing has to be selected or set up.
2. Choose what the model should do. The list holds every animation clip of the scene by name, then **Hold its pose**, **Go limp** and **Get a push**. The first choice is the active clip, or the next one if that hardly moves.
3. Press the yellow **Run** button, or F5. The camera goes to the model and follows it.

The text under the button says in words what will happen. Another choice during a run starts it again with that choice. **Back to start** ends the run.

**Help** is offered for a model that moves freely on limbs. **Help it balance** is a torque from outside that keeps it upright. **Help it balance and stay up** also carries its weight. A real creature gets neither. With **No help** it can fall over. A clip that a task of the scene uses with lift starts with that help.

If a run cannot start, a card over the view says why and offers a button that solves it, where there is one.

**Trained tasks** leads to the Game workspace, which shows what a policy has learned. A run here only repeats a clip and does not use policies.

**More settings** holds gravity, air and wind, density, the seed, the step length and three special tests:

- **Push loose bodies** pushes every dynamic body once for 0.2 s. The seed sets direction and strength.
- **Clip moves the parts** plays the active clip while its parts push dynamic bodies. The parts follow the clip whatever they hit.
- **Clip drives the motors** lets motors follow the clip, or hold the pose, with a limited effort. Joints sag, stop at obstacles and react to forces. With **Follow, others springy**, joints that the clip leaves alone give way and swing back, like antennas.

The first two refuse a scene in which a moving body carries other solids. The automatic run takes it.

**Firm contacts** keeps things at rest where they are. **Air** slows what moves, gives lift to thin parts and can blow as wind. **Density** says how heavy moving parts without a mass are. Until you set it, it comes from the tasks of the scene, or is that of water.

The physics engine runs on its own thread, so the window stays usable during a heavy run. **Show forces and contacts** draws every contact point with its force. **File > Export results** writes the run as `.json` or `.csv`.

Every tick is recorded. Drag the replay marker to look back. **Run** continues from the last recorded tick. Metrics show recorded contacts, penetration, energy and step time, and a list of contact events. A run with the same seed, settings and document gives the same recording on the same installation. Recording stops at 256 MiB, 100,000 contact events or 500,000 contact points, and says so.

An object without its own collider uses the box around its mesh in the rest pose. Collider outlines show what the solver uses.

## Training, Game and Experiment

These workspaces show the task on the geometry of its own scene, at the poses that the physics engine computed. The built-in tasks show their colliders. Nothing here changes the document. A task keeps the scene version it was frozen with. An edit that is undone leaves the task and its trained policies as they were.

- **Environments**: **New from scene** turns the open scene into a task with [goals, motors, events and rules](ENVIRONMENTS.md).
- **Training**: allow training, set the task, the budget and the learner, then press **Train**. The curves come from finished episodes. The view replays the first episode of each evaluation. Select a saved version to compare it, replay it, roll back to it or continue from it.
- **Game**: play a round yourself, or let a saved policy or the reference controller act. Click a key field and press a key to change it. **Ask Simulation Agent** pauses the round and ranks every legal action. **Accept proposal** executes the best one, once, if the world has not moved.
- **Experiment**: compare controllers, sweep a parameter, measure sensitivity or draw random starts. **Reproduce** repeats every recorded episode and says how many were identical.

Closing a project with a running job asks first. Saved versions stay.

**Help from outside** in the Simulation, Training and Experiment workspaces names every force that a real model would not have, such as a balance torque. The Simulation workspace also shows the work of the motors and of the help in joules, the contact model and the solver.

## SLAI worker

The status bar shows the observed state of the worker process. The lab's own process starts with the first job, which takes 10 to 15 s. If it stops, the next operation starts it once more. After a second failure use **Project > Restart SLAI worker**. **Cancel** ends the operation in progress. The document then keeps either its old or its complete new revision. Measure distance asks the governed Spatial agent for the result.

**Check nearest object** in the Inspector finds the object nearest to the selected one and names the distance, the revision and the agent that measured it. It compares boxes around the objects, along the axes of the scene. Curved or tilted objects can therefore be farther apart than it says, but not closer. If the gap is smaller than the wanted **Clearance**, **Move it clear** moves the selected object once along one axis. Nothing moves before you press it, a suggestion for an earlier revision is refused, and Undo brings the object back.

## Files outside the project

`~/.sengine/editor` holds preferences, thumbnails, the log and a key made in the dialog. `~/.sengine/workers` holds private worker state per project.

Known limits are listed in the [current qualification record](qualification/production-12.md#limits), and those of physics in [its own record](qualification/physics-13.md#limits).
