# Local diagnostic API v1

The [generated schema](../api/schemas/v1.json) covers request, response and verified event. Its fingerprint is SHA-256 over compact sorted JSON without the CLI newline. The installed models enforce additional finite-number, quota and ordering constraints. A local consumer must preserve integer nanoseconds and UUIDs exactly.

## Lifecycle

The installed console script, module and launchers use slai_engine.bootstrap. Offline version, create, validate and schema commands do not start a child. Creating requires a new absolute directory. Validation also accepts legacy settings-only directories. A worker requires both sengine.yaml and project.json. Opening assigns a fresh run UUID. Replacing the manifest invalidates the open revision. Close invalidates resolution.

```python
from pathlib import Path
from slai_engine.bootstrap import application
from slai_engine.api.contracts.requests import Distance

def measure(base: Path) -> float:
    with application(project=base / "demo", root=base / "SLAI",
                     python=base / "worker/bin/python", state_dir=base / "state",
                     key=base / "governance.key") as worker:
        query = Distance(op="spatial.distance", source=(1., 2., 3.), target=(3., 5., 9.))
        return worker.call(query).distance
```

A worker moves from stopped through starting to ready or degraded. Failed startup reaps the process, closes the socket and unwinds the project. Repeated start while live returns the handshake report. Use Control(op="health") for a live check. A transport fault invalidates the session. One explicit start after failure creates a fresh session. The caller must issue a new read if still needed. No operation is automatically replayed. Cancellation shuts down the connection, interrupting a pending receive. Stop requests upstream cleanup, waits up to two seconds each for acknowledgement and exit, then kills and reaps a stuck process group. Repeated stop is safe.

## Training, experiments and play

`Lab` is the object behind the workspaces and the command line. It starts its own worker with the first job. `make_worker` receives whether training is allowed.

```python
from pathlib import Path
from slai_engine.api.endpoints.jobs import Lab
from slai_engine.bootstrap import make_worker
from slai_engine.domain.contracts.environment import ReachParameters
from slai_engine.domain.contracts.training import TrainingSpec
from slai_engine.projects.project_manager import Project
from slai_engine.settings import load_settings

def train(base: Path):
    project = Project(base / "demo")
    lab = Lab(project, lambda allowed: make_worker(
        project, load_settings(project=project.root), base / "SLAI", base / "worker/bin/python",
        base / "state", base / "governance.key", lab=True, training=allowed), training=True)
    try:
        job = lab.train(TrainingSpec.preset(ReachParameters()), "Arm")
        job.join()
        return job.progress, lab.registry.policy(job.model).best
    finally:
        lab.close()
        project.close()
```

`job` has `pause`, `resume`, `save`, `rollback(version)` and `stop`, and `job.progress` is a snapshot that never changes in place. `lab.experiment(spec, name)` returns a runner with `status`. `lab.policy(model, version)` opens a saved version that answers without learning. One job runs at a time. Refusals raise `EngineError`: `permission` with reason `training_disabled`, `conflict` for a busy lab or stale request, `capability` for a missing package, `asset` for damaged or foreign data. The [training guide](TRAINING.md) describes the contracts.

`lab.environments` holds the [environments](ENVIRONMENTS.md) of the project. `slai_engine.projects.environments.draft(asset, name)` makes a first definition for a compiled document, `save(definition)` stores it and `freeze(asset, definition)` returns the frozen environment. Its `parameters()` go into `TrainingSpec.preset`, an experiment or a round in the same way as those of a built-in task.

## Wire rules

* One connected Unix stream pair. Each frame has a four-byte unsigned big-endian size followed by 1–65,536 bytes of UTF-8 JSON. Duplicate keys, nonfinite values, extra properties and excessive depth or node count are rejected. Only one call may be outstanding. Contention returns conflict.
* Every exchange carries protocol 1, session, increasing sequence starting at 1, request UUID, project UUID, positive manifest revision, run UUID, workspace (diagnostic or lab) and monotonic deadline. The default budget is 30 seconds, and 120 seconds for the first exchange, which starts the worker. An exchange with a document gets another 60 seconds for each MiB that is sent. The maximum is 3,600 seconds. An idle worker closes after an hour. No world or tick exists in this workspace.
* First request is hello. The worker compares the installed package version, schema hash, lock, repository and SGEO features, emits a verified event, then reports capabilities after agent acquisition and an authorized zero-distance probe. The client matches the process ID and interpreter. Every reply must repeat the exact header and operation or name the failed operation. A duplicate or stale frame invalidates the connection.
* spatial.distance accepts two finite triples in the same Cartesian unit, each coordinate within ±1 billion. No file names, commands, plugin names or user-supplied authorization contexts. The result gives the provider, metric and scalar in the input unit. health refreshes the gate check. stop closes the factory. document.write and learning.train are explicit denial paths. The operations of lab sessions are listed by `sengine services`. simulation.rollout accepts a numeric world, run and revision plus 1–64 action IDs for the fixed drop scenario. The prefix length determines the predicted tick. See [runtime contracts](NATIVE_RUNTIME.md). The three SGEO operations below use the same session and frame limits.
* Failure codes map to [EngineError](../utils/engine_errors.py). A permission denial is exit 6, incompatible or missing providers exit 3, transport or timeout exit 5, cancellation exit 130. Diagnostics go to stderr. Structured results go to stdout. Degraded health returns a report with ok false.

## Project artifacts

Manifest version 1 includes project, revision and artifacts. Each handle names the project, originating project revision, producer UUID, byte size and ArtifactRef (stable UUID, positive artifact revision, SHA-256). Unique artifact revision pairs only. Limits are 128 records, 16 MiB per object, 64 MiB total and 64 KiB for the manifest. The editor resolves only listed objects under objects/<sha256>, checks file identity, size and digest and returns owned bytes. The worker never receives a project path. For a referenced measurement, the object must equal the canonical JSON of the two float triples with keys source and target. The child rechecks scope, size and digest and binds the handle into the governance resource. Bulk geometry stays out of the transport.

## Static SGEO documents

Use the [Linux installation](SLAI_INTEGRATION.md) with the same wheel in both environments. Put a valid, project-owned static file named `model.sgeo` in the newly created demo project. The following function operates on a fresh project once. It writes the approved revision to a new file and leaves the input intact.

```python
from contextlib import closing
from pathlib import Path
from slai_engine.api.endpoints.documents import Documents
from slai_engine.bootstrap import application
from slai_engine.domain.contracts.asset import Rename

def import_model(base: Path):
    with application(project=base / "demo", root=base / "SLAI",
                     python=base / "worker/bin/python", state_dir=base / "state",
                     key=base / "governance.key", edit_documents=True) as worker:
        with closing(Documents(worker)) as docs:
            info = docs.inspect_file("model.sgeo")
            if info.exclusions:
                raise ValueError(info.exclusions)
            source = docs.inspect_file("model.sgeo", adopt=True)
            selected = docs.inspect(source).objects[0]
            updated = docs.edit(source, (Rename(op="rename", id=selected.id,
                                                value="Assembly"),), approved=True)
            docs.save(updated, "assembly.sgeo", approved=True)
            asset, report = docs.submit(updated).result()
            world, mapping = asset.instantiate()
            world.start()
            frame = world.step(world.snapshot().stamp, 1)
            return asset, report, mapping, frame
```

- A read-only session can inspect files or inspect and compile existing handles. Retrieve the latest committed handle with `slai_engine.projects.persistence.head(worker.project.validate(), document_uuid)`. Adoption registers a new document UUID and preserves the exact source bytes. Repeated adoption of an existing document is a conflict.
- `sgeo.inspect` returns source version, effective requirements, diagnostics, unit, source bounds, object and material identities, local matrices, family and parent references, animation keys and known exclusions. Successful inspection can still be followed by a compilation error, for example if tessellation exceeds the buffer budget.
- `sgeo.compile` accepts a current handle and integer segment count from 8 to 128. Use `docs.compile(handle, segments=32)` synchronously or `submit` for one background job. Call `cancel()` to interrupt it. Wait for the future to settle before reusing the session. A transport interruption consumes the existing worker restart allowance. Use one session per project context and serialize host commands. A superseded or cancelled job cannot replace a live world. Install a returned asset explicitly on the native world's owner thread.
- `asset.instantiate(offsets=((0.,0.,0.),(5.,0.,0.)))` creates two instances in one fresh world. Mapping keys are (instance UUID, source object UUID). Values are native generation-checked handles. Mesh storage survives world clones and snapshot retention. Keep the asset for texture lookup. The frame encoder carries identifiers and poses only.
- `sgeo.edit` takes 1–512 commands from `slai_engine.domain.contracts.asset` as one revision. A `Transform(op="transform", id=object_id, value=matrix)` sets the 16-element parent-local matrix in source units. Submit only reviewed values. Each edit, undo and redo requires `approved=True` and returns a new handle. Undo and redo steps are kept in the project and survive a restart. `edit(..., merge=data)` imports a second document. `preview(data)` compiles a file without adopting it, `copy(data, name, approved=True)` adopts a copy with its own identity and `evaluate(handle, time)` returns the pose from SLAI. Source checkpoints persist. World motion has no implicit bake-back.
- `save(handle, relative, expected=previous_sha256, approved=True)` replaces an existing SGEO after checking its digest. Omit expected for a new file. Editing commits to the project first. Recovery after an interrupted export consists of reopening the latest handle, checking the destination and exporting that handle again if needed. See [storage and qualification](SGEO_INTEGRATION.md).
