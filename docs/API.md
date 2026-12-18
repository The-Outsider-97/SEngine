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

## Wire rules

* One connected Unix stream pair. Each frame has a four-byte unsigned big-endian size followed by 1–65,536 bytes of UTF-8 JSON. Duplicate keys, nonfinite values, extra properties and excessive depth or node count are rejected. Only one call may be outstanding. Contention returns conflict.
* Every exchange carries protocol 1, session, increasing sequence starting at 1, request UUID, project UUID, positive manifest revision, run UUID, diagnostic workspace and monotonic deadline. The default budget is 30 seconds. The maximum is 3,600 seconds. An idle worker closes after an hour. No world or tick exists in this workspace.
* First request is hello. The worker compares the installed package version, schema hash, lock, repository and SGEO features, emits a verified event, then reports capabilities after agent acquisition and an authorized zero-distance probe. The client matches the process ID and interpreter. Every reply must repeat the exact header and operation or name the failed operation. A duplicate or stale frame invalidates the connection.
* spatial.distance accepts two finite triples in the same Cartesian unit, each coordinate within ±1 billion. No file names, commands, plugin names or user-supplied authorization contexts. The result gives the provider, metric and scalar in the input unit. health refreshes the gate check. stop closes the factory. document.write and learning.train are explicit denial paths. simulation.rollout accepts a numeric world, run and revision plus 1–64 action IDs for the fixed drop scenario. The prefix length determines the predicted tick. See [runtime contracts](NATIVE_RUNTIME.md). All other operations fail validation.
* Failure codes map to [EngineError](../utils/engine_errors.py). A permission denial is exit 6, incompatible or missing providers exit 3, transport or timeout exit 5, cancellation exit 130. Diagnostics go to stderr. Structured results go to stdout. Degraded health returns a report with ok false.

## Project artifacts

Manifest version 1 includes project, revision and artifacts. Each handle names the project, originating project revision, producer UUID, byte size and ArtifactRef (stable UUID, positive artifact revision, SHA-256). Unique artifact revision pairs only. Limits are 128 records, 16 MiB per object, 64 MiB total and 64 KiB for the manifest. The editor resolves only listed objects under objects/<sha256>, checks file identity, size and digest and returns owned bytes. The worker never receives a project path. For a referenced measurement, the object must equal the canonical JSON of the two float triples with keys source and target. The child rechecks scope, size and digest and binds the handle into the governance resource. Bulk geometry stays out of the transport.

DocumentPort, SimulationPort and ExternalLearningPort specify future typed interfaces only. No implementations are registered. No saving of composite projects, editing of SGEO, model training or simulation is available.
