# SEngine 03 · Headless runtime

## Run from the repository root

Follow [the installation instructions](../README.md) with the pinned SLAI checkout. The wheel builds the extension. A separate CMake build produces the native player and CTest binaries. Use the same Python environment for configuration and execution.

```sh
python -m pip install 'cmake>=3.25,<4' .
cmake --preset native
cmake --build --preset native -j2
ctest --test-dir build/native --output-on-failure
build/native/core/sengine-player 24
sengine player --ticks 24
python -m unittest discover -s tests_py -v
```

The two players run the same drop experiment. The CLI aliases runtime and simulation accept the same arguments. No worker, network, GPU or intelligence is involved. The installed CLI reads simulation.step_seconds and rejects values outside the native range. To qualify the optional bridge use the [two-environment procedure](SLAI_INTEGRATION.md) with SLAI_ROOT and SLAI_WORKER_PYTHON exported. Keep the same wheel and Pydantic in both environments. Rebuild both after schema changes.

```python
from slai_engine._native import Runtime, Entity, Edit, Force, encode_frame

source = Runtime()
body = Entity()
body.instance = "probe"
body.position = (0, 0, 2)
body.shape = "sphere"
body.mass = 1
source.apply(source.snapshot().stamp, [Edit(None, body)])
play = source.clone()
play.start()
before = play.snapshot()
after = play.step(before.stamp, 1, [Force(before.poses[0].id, (5, 0, 0))])
frame = encode_frame(after)
play.stop()
assert source.snapshot().poses[0].world[11] == 2
```

## Ownership, assets and time

* A runtime owns a slot array, one compiled backend and a value snapshot. Edit(None, entity) creates, Edit(handle, entity) replaces and Edit(handle, None) removes. Use apply with the latest stamp while stopped. A batch validates the resulting graph and compiles a candidate before publishing one revision. Remove or reparent dependents in the same batch. Handles contain a process-local world ID, slot and generation. A clone copies the authored scene, remaps parents and gets a new identity. Resolve its handles through stable instance IDs. Never serialize process IDs as persistent identity.
* Phase 04 supplies validated source revision references, object IDs, unique instance IDs and immutable asset and material handles as strings up to 256 bytes. Geometry stays external. Upload convex points through Entity.hull in metres. Only the derived hull enters physics. Mesh and material strings are opaque to the solver. Camera vertical FOV is in radians and light output in lumens, with zero disabling each component. These are render inputs. No authoring document is modified.
* SGEO uses right-handed +Z up. Convert lengths using domain.contracts.world.metres for mm, cm or m including translation, vertices, anchors and half extents. Angles are intrinsic xyz radians. Matrices are row-major acting on column vectors, world = parent × local. Translation indices are 3, 7 and 11. Uniform positive visual scale is supported. Bake physical scale into dimensions first. All collider ancestors require unit scale.
* start opens a paused run. reset rebuilds from source with a fresh run ID. stop restores authoring state. Explicit step accepts 1–10,000 ticks with constant world forces in newtons, one per dynamic body and up to 10 kN per axis. Each tick validates the stamp and inputs, applies forces through all substeps, advances dynamics, refreshes transforms, derives events and publishes the snapshot. Runtime.step evaluates no animation. resume and pump use a monotonic clock capped at eight ticks including accumulated debt. Excess time is discarded. pause disables pumping. Use explicit stepping alone for experiments.
* Default dt is 1/60 s, supported configuration 0.0001–0.05 s with 1–16 substeps, default four. Gravity is −9.81 m/s². MuJoCo Euler integration and Newton solver, 50 iteration cap, no worker pool. The solver is deterministic for the tested fixture. Config.seed identifies the input stream. replay.seeded_actions uses a private Python RNG. Persist the actual ordered actions for replay across library changes.
* Maximum 512 live slots, 512 edits per batch, depth 32, 8 MiB solver arena and 65,536 returned events per job. Contact and trigger changes are sampled at tick boundaries, exits first, then entries, contacts before triggers within each group, then ordered handle pairs. Fast crossings can be missed. Batched step returns accumulated events carrying tick IDs. Cancellation stops between ticks. Earlier committed ticks remain visible. Inspect snapshot after an error and reset on solver warnings or event overflow.
* Only cancel may run on another thread. Methods are synchronous with no Python callbacks during native stepping. One bounded job per owner. NativeError reports rejected inputs, Conflict reports stale identities, affinity errors and cancellation. The binding copies poses, component values and arrays on access. Mutating a returned list cannot edit the snapshot. interpolate accepts adjacent snapshots in the same run and alpha in [0,1], returning world matrices without touching physics.

## Physics envelope

A zero mass creates a static object. Positive mass uses geometry-derived inertia. Free bodies require a root. A hinge or a slide needs a unit axis, a local anchor and a range, up to ±4π rad or ±1000 m, and can have passive damping. A joint without a collider carries its welded children. A weld is a rigid part of its parent. `exclude` names bodies that never touch each other. A Drive is a position servo with an effort limit that cancels the bias forces of its joint. A joint can have a spring towards `rest` and an `armature`, the inertia of its drive. A Force also takes a torque, and with `own` both are in the axes of the body. Config.grip selects elliptic friction cones and implicit damping. Config.density, viscosity and wind add air, and Entity.wing makes a solid a thin plate in it. contacts() returns the point, normal and force of every contact of the last tick. Boxes use half extents. Spheres require three identical radii. Convex colliders use 4–256 local vertices, including static convex meshes. Concave triangle soup, shear, closed chains, ball joints and dynamic triggers are rejected or outside this contract. Do not silently substitute bounding boxes. Trigger geoms are excluded from solver response and use pair distances. Rays include static and trigger geometry and report metres. Sliding friction is passed to the solver. Restitution is a response control mapped to damping ratio 1 − 0.95r at a 20 ms reference time. It does not specify a measured rebound coefficient. Contact and hinge limits are compliant.

## Phase 05 frame contract

encode_frame emits immutable bytes. The first four bytes are ASCII SEF followed by byte 1. Every integer is unsigned 64-bit little-endian. Every real is IEEE binary64 little-endian. Header fields are world, run, tick, revision and pose count. Each slot-ordered record has slot, generation, five byte-length-prefixed strings (source, object, instance, asset, material), 16 world matrix reals, three linear velocity reals, joint angle, camera FOV and light output. This observation format excludes solver internals and is unsuitable for restoring a run. Runtime.render_probe constructs and frees a MuJoCo visualization scene on the CPU. See the [dependency decision](adr/003-native.md).

## Simulation and decisions

The isolated worker uses the pinned AgentFactory, SimulationAgent.register_model and governed execute. DropModel implements initialize, transition, observe and snapshot against the upstream SimulationModel protocol. The registry holds one serial model per worker. Every rollout starts with a new native clone. Only fixture 1 is admitted. Explicit world, run, revision and the full action prefix are classified as numeric inputs. The resource digest additionally binds the generated execution payload, session and project scope. The prediction must match the request, model and horizon. Missing authority fails closed.

Use DropSession(worker) from slai_engine.api.endpoints.world with an already started worker. request(1.0, (True, True, True)) submits up to three candidate simulations to one background thread. proposal() waits for the result. commit(proposal, mask) accepts only the original result, current mask, live worker session, project and native stamp. Close the session before the worker. The operator chooses the target and authorizes the commit. The local rule ranks predicted x by distance to target. SLAI supplies trajectories. It does not train a policy or authorize physical control.

The fixed discrete vocabulary is 0 for no force, 1 for −5 N and 2 for +5 N along X. Each prefix has 1–64 actions. Observation fields are tick, x and z in metres and vx and vz in m/s. Keep executed IDs separate from proposals. The audited upstream learning.external_dispatch requires a service registry, dimensions, schema_fingerprint and episode/decision IDs for executed and feedback calls. No service is activated. SpatialAgent.execute remains the governed distance boundary. SGEO owns source geometry math. PlanningAgent.execute_plan, ControlAgent.perform_task, OptimizationAgent.optimize, HyperparamTuner.run and ProvenanceAgent.record_derivation remain upstream responsibilities. The native solver supplies no substitutes for these services.

## Rigs and recorded runs

native.Rig takes nodes, joints and tracks in SI units. evaluate(time, overrides) returns world matrices, visibility and joint values. It is stateless, so scrubbing equals playing. It supports fixed, revolute and prismatic joints, step, linear, cubic and slerp keys, track windows and wrap modes. [Player](../src/slai_engine/rigging/animation.py) adapts SGEO documents to it.

[Run](../src/slai_engine/simulation/run.py) clones a compiled document into its own world. rigid-body pushes each dynamic body once, with direction and strength from the seed. rig-motion moves the parts of the active clip as kinematic bodies. articulated makes the joints physical, with motors that follow the clip or hold the pose. [auto](../src/slai_engine/simulation/acting.py) takes every scene: it repeats a chosen clip, holds the pose, lets go or pushes, can keep a free model upright or carry it, and solves at least 480 steps per second. In the editor a [live run](../src/slai_engine/simulation/live.py) owns the world on its own thread. advance(count) records poses, joint values, contacts with their forces, energy and step time per tick, up to 256 MiB. digest() identifies a recording. Entities also accept friction, restitution, convex hulls and kinematic poses.

See [qualification measurements and limits](qualification/native-03.md).
