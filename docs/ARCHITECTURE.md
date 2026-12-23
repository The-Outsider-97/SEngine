# Architecture

The design separates editable SGEO documents, C++ native execution, Python application workflows, and isolated SLAI intelligence. All six workspaces share a single native runtime and project lifecycle.

The editor and application API call application services, which validate domain contracts and then use either native core bindings or the isolated SLAI worker. Domain contracts must not import UI, native or SLAI implementation modules. The worker must resolve the upstream checkout separately to avoid importing another project's generic `src` package.

Choices in use: Python 3.10 to 3.12, C++20 and CMake, pybind11 and MuJoCo ([decision 003](adr/003-native.md)), PySide6 and moderngl for the editor ([decision 006](adr/006-editor.md)). Keep one rendering/physics implementation and no engine-specific agents.

| Layer | Owns |
| --- | --- |
| [Shell](../app/shell/editor_shell.py), [panels](../app/panels), [workspaces](../app/workspaces) | Widgets, commands and layout |
| [Session](../app/shell/session.py) | Selection, time, pending edits, the current run and the worker thread |
| [Viewport](../app/viewport/viewport_host.py), [renderer](../app/viewport/renderer.py) | Drawing, picking and gestures |
| [Documents](../api/endpoints/documents.py), [rig edits](../src/slai_engine/rigging/rig_editor.py), [runs](../src/slai_engine/simulation/run.py) | Application services without a toolkit |
| [Worker](../src/slai_engine_worker) | SGEO authority and SLAI agents |
| [Scenes](../src/slai_engine/simulation/scene.py), [environments](../src/slai_engine/projects/environments.py) | The one way from an SGEO document to native bodies, and the frozen environments of a project |
| [Tasks](../src/slai_engine/simulation/tasks.py), [authored tasks](../src/slai_engine/simulation/authored.py), [recordings](../src/slai_engine/simulation/recording.py) | Decision tasks on native worlds, built in or made from an environment |
| [Live runs](../src/slai_engine/simulation/live.py) | The thread that owns the physics of an interactive run |
| [Workbench](../app/shell/workbench.py) | Edits environments in the window and freezes them |
| [Lab](../api/endpoints/jobs.py), [trainer](../src/slai_engine/training/trainer.py), [experiments](../src/slai_engine/experiments/runner.py), [play](../src/slai_engine/games/play_session.py) | Jobs that the editor, the command line and Python share |
| [Studio](../app/shell/studio.py), [task view](../app/viewport/stage_view.py) | Connects the lab to the window. Holds no results of its own |
| [Service list](../api/contracts/services.py) | Every worker operation with provider and authority |
| [Native runtime](../core) | Physics and rig evaluation |

[host.py](../utils/host.py) holds every difference between Linux and Windows for private files, locks and the worker process.

## Phase 01 contract and bootstrap handoff

The [validation command](../src/slai_engine/__main__.py) calls [load_settings](../src/slai_engine/settings.py). The [composition root](../src/slai_engine/bootstrap.py) passes the frozen settings to the project-scoped worker client. The [agent-style facade](../utils/config_loader.py) reads one document with defensive copies, source metadata, a 60-second default TTL and content-based invalidation even at TTL zero. Only load_settings applies the full policy. Offline validation needs no live checkout. The worker requires the pinned runtime.

```sh
sengine validate --user /home/me/host.yaml --project /home/me/demo --step-seconds 0.02 --log-level INFO --report /home/me/receipt.json
```

All switches are optional. A user file is a trusted host input. Relative user filenames resolve beside [engine.yaml](../configs/engine.yaml). Use absolute paths for external files. A project argument selects an absolute existing directory containing a regular, non-symlink sengine.yaml. For example, a project may specify

```yaml
schema_version: 1
engine:
  units: cm
  asset_root: scenes/assets
simulation:
  step_seconds: 0.02
```

Only these three fields are project-writable. Each file requires integer schema_version 1. Bundled documents require every field in their respective section. Overlays can omit individual fields or sections. Validation proceeds through bundled settings, host, project, explicitly exported SENGINE_LOG_LEVEL and SENGINE_STEP_SECONDS, then CLI. Invalid layers fail before subsequent overrides. Other SENGINE_ names fail. No dotenv discovery or credential fields. Keep secrets in the host credential system.

| Required bundled section | Defaults and limits |
| --- | --- |
| engine | units m, cm or mm, default m. log_level DEBUG, INFO, WARNING or ERROR, default INFO. asset_root assets, cache_root cache, recovery_root recovery |
| rendering / physics | backend opengl / mujoco, the ones that are installed. bgfx and jolt are recognised and fail with capability |
| simulation | step_seconds 1/60, from 0.0001 to 0.05, the range of the native world |
| training | enabled false. True allows training for this host without the switch in the editor. lanes 48, integer 1–48, the parallel native worlds one job may use. The former key workers is refused with a message that names lanes |
| security | max_workers 4, integer 1–64, the SLAI worker processes of one SEngine process. timeout_seconds 30 for one request and start_seconds 120 for the start of a worker, both finite and greater than zero up to 3600 |
| [Integration lock](../configs/slai.lock.json) | Bundled strict JSON only. Repository, branch, revision, Python range and SGEO version must match the qualified contract. verified_on must be a calendar date |

[Input limits](../utils/engine_helpers.py) are 64 KiB per document, depth 12, 4,096 value nodes including the root and 256 characters per numeric token. YAML uses safe construction with unique string keys, decimal numbers, lowercase boolean literals, no tags, anchors, aliases or sequences. Files ending in .json use strict JSON. Roots use portable relative components. Assets resolve beneath the project or ~/.sengine without a project. Cache and recovery always resolve beneath ~/.sengine. Roots cannot overlap. Resolution checks current symlinks. Future file operations must recheck containment when opening files to guard against concurrent directory changes.

## Diagnostics and artifacts

[EngineError and POLICY](../utils/engine_errors.py) provide the authoritative HTTP statuses, fixed messages, severity and retry flags. Map external exceptions once with classify(exc, operation, correlation_id). Preserve the exception locally through __cause__. Pass only envelope() over IPC. Operation is an allowlisted action and correlation_id is a UUID. Diagnostics omit input values, file names and traces. Successful stdout contains ok, schema_version, artifact and warnings. Errors go to stderr as one JSON object with schema_version 1, ok false and error containing code, message and details. A warning does not indicate that a backend was tested.

| Exit | Codes | Handling |
| --- | --- | --- |
| 0 | success | Consume the receipt |
| 2 | configuration, validation, asset, reference | Correct the input |
| 3 | version, capability, dependency | Resolve installation or runtime availability |
| 4 | project, storage, conflict | Check storage. Retry a conflict after resolving it |
| 5 | transport, timeout | Retry within the host budget |
| 6 | authority, permission | Obtain access |
| 70 | native, internal | Stop the operation |
| 130 | cancel | Respect cancellation |

[ArtifactRef](../domain/contracts/asset.py) identifies the effective settings contract with a deterministic UUIDv5, positive contract revision and SHA-256 of sorted compact ASCII-escaped JSON of the six sections and lock. Resolved workstation paths are excluded. The digest changes with content and grants no access. The optional report must be an absolute trusted output file with an existing parent. It replaces that file using a flushed and fsynced sibling temporary file and os.replace. Concurrent writers publish complete receipts with last-writer-wins semantics. No transaction, directory durability guarantee or project lock is implied.

## Reuse review

Checked [SLAI main at 8b14b87](https://github.com/The-Outsider-97/SLAI/commit/8b14b8719c6ae71e6bac93e15837e603ded1e0c8) against [the pinned Python metadata](https://github.com/The-Outsider-97/SLAI/blob/ffc6e109d6c00e6747fe8d3c179e266a44be3d82/pyproject.toml). The three build inputs and storage module matched the pin. [setup.py](../setup.py) verifies normalized source digests and stages the application tools initializer, errors and isolated configuration module directly into the wheel. No fork of those implementations is maintained. For a revision change review the diff, update the lock, Lock model, workflow and build hashes together and repeat qualification.

| SLAI source at reviewed revision | Contract and cost | Decision |
| --- | --- | --- |
| [Application tools 1.0.0](https://github.com/The-Outsider-97/SLAI/blob/ffc6e109d6c00e6747fe8d3c179e266a44be3d82/applications/tools/errors.py) | AppError, classify_oserror, standard library | Direct inheritance and storage classification |
| [Simulation facade](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/src/agents/simulation/utils/config_loader.py) and [repository](https://github.com/The-Outsider-97/SLAI/blob/ffc6e109d6c00e6747fe8d3c179e266a44be3d82/src/utils/configuration.py) | ConfigBinding, ConfigRepository, ConfigCacheInfo, PyYAML | Same six public functions and defaults. Inject a bounded reader because the base loader opens unbounded YAML. Import as slai_engine._configuration to isolate src |
| [Storage](https://github.com/The-Outsider-97/SLAI/blob/ffc6e109d6c00e6747fe8d3c179e266a44be3d82/applications/tools/storage.py) | atomic_write, standard library | Its in-place fallback can truncate an existing file. Require strict replacement locally. The editor uses its preference store |
| [Validation](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/applications/tools/validation.py) and [SGEO schema](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/src/utils/spatial_formats/schemas/sgeo.json) | Request scalars and geometry documents | Use SLAI's Pydantic dependency for frozen settings. No geometry loading |
| [Logging](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/logs/logger.py) | get_logger and PrettyPrinter, process logging setup | Staged for the editor log. Local commands use standard logging |
| [Tuning](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/src/tuning/__init__.py) | Re-exports tuner and artifacts | No training imports during validation |
| [HTTP security](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/applications/tools/server/http.py) and [communication artifacts](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/src/communication/communication_artifacts.py) | Token checks and authorized SLDC references require service context | Defer to integration. No server, worker or parallel audit trail |

## Qualification on 18 December 2026

Linux x86_64, CPython 3.12.16, PyYAML 6.0.3, Pydantic 2.13.4. GitHub API source snapshot of the scaffold and relevant main files, with the three pinned build inputs. Baseline unittest discovery passed 3/3. Installed wheel passed 24/24 including the baseline, zero failures or skips. A separate build with a changed errors.py correctly failed with Unqualified SLAI module. Initial build failed on CRLF normalization of configuration.py. Reading universal-newline UTF-8 before hashing fixed the mismatch. Windows, macOS, Python 3.10 and 3.11 remain unverified locally.

Reproduce in a clean environment with dependencies and setuptools installed, SLAI_ROOT exported and the current directory set to the engine checkout.

```sh
python -m pip wheel --no-build-isolation --no-deps . -w ../dist
python -m pip install --no-deps --target ../installed ../dist/sengine-*.whl
tests="$PWD/tests_py"
cd ..
export PYTHONPATH="$PWD/installed"
python -m slai_engine validate
python -m unittest discover -s "$tests" -v
```

## Utility extensions

The [configuration loader](../utils/config_loader.py) retains the Simulation Agent API and common ConfigBinding. Its engine repository keeps 64 least-recently-used entries per binding. Cache diagnostics add entries, limit, hits, misses and evictions. Clear resets those counters. A hit still requires reading and hashing the current content. Reading the bytes and metadata from one open file avoids pairing a cached document with a later replacement's timestamp.

The [file helpers](../utils/engine_helpers.py) check file identity, length and timestamps around each bounded read. The CLI refuses to replace input files, symbolic links or bundled configuration with a receipt. Use trusted parent directories. These checks do not provide a sandbox against processes changing parent directories concurrently. [Errors](../utils/engine_errors.py) keep the SLAI AppError hierarchy, map synchronous and asynchronous cancellation to exit 130 and generate a fresh UUID for malformed correlation IDs.

### Optional resource validation

```sh
sengine validate --template /data/templates/rules.yml --model-manifest /data/models/manifest.json
```

Each option is independent. Paths must be absolute. Without either option, validation reads no templates or models. The repository contains no templates or models of its own. The receipt adds template_validated and/or models_verified only on successful validation. The settings digest still identifies settings alone.

- [Template loader](../utils/temp_loader.py) follows the [SLAI STEM template API](https://github.com/The-Outsider-97/SLAI/blob/8b14b8719c6ae71e6bac93e15837e603ded1e0c8/src/agents/stem/utils/temp_loader.py) with an explicit root keyword. list_templates lists direct children. load_template reads a named file beneath the root. YAML and JSON use the bounded mapping parser and independent cache. Markdown and plain text are nonblank UTF-8 data. Nothing is evaluated. Validation checks structure, not the meaning or legal validity of rules.
- [Model loader](../utils/model_loader.py) treats model contents as opaque data. load_manifest validates declarations and resolves relative paths below the manifest directory. verify_models additionally checks exact byte lengths and SHA-256 using at most 1 MiB per read. A manifest is a trusted input. Verification alone does not establish authorship, compatibility or inference readiness. Reverify if files can change before use.

The engine manifest is a JSON object with integer schema_version 1 and a models mapping. Use 1–128 distinct lowercase names beginning with a letter or digit and containing only letters, digits, dot, underscore or hyphen, up to 64 characters. Each value has exactly path, size (positive bytes) and sha256 (64 lowercase hexadecimal characters). Aggregate size is limited to 8 GiB. For example, generate a declaration for an existing small file using the following snippet.

```python
import hashlib, json
from pathlib import Path

model = Path("/data/models/weights.bin")
data = model.read_bytes()
entry = {"path": model.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
print(json.dumps({"schema_version": 1, "models": {"sample": entry}}))
```

At the initial utility expansion the installed-wheel qualification command ran 40 tests. Linux x86_64 on CPython 3.12.16 passed all 40 with zero failures and zero skips. Other platform and interpreter combinations remain unverified locally.

## Error and file boundary qualification

[EngineError](../utils/engine_errors.py) retains SLAI AppError inheritance and the version 1 envelope. The main code still controls the process exit. Optional details.reason refines the action, status and retry flag. Handle unknown reasons using the main code. Check details.retryable before retrying. No operation retries automatically.

- A missing file reports storage/missing (404). A full volume reports storage/disk_full (507). A locked file reports conflict/locked (423, retryable). Overwriting an input reports conflict/protected (409, non-retryable).
- Parsing may supply one-based line and column. The source identifies the layer, for example user, project, environment, manifest or report. Only known setting names can appear in fields. Arbitrary exceptions, mutable AppError context and file contents stay local.
- Use EngineError.from_envelope on a decoded version 1 object from a matching engine. It reconstructs the local policy and rejects inconsistent messages, flags, extra data or malformed IDs. It does not authenticate the sender. The configuration parser accepts only settings mappings and is unsuitable for decoding general IPC messages.
- [Canonical serialization](../utils/engine_helpers.py) accepts ordinary JSON types, requires string object keys and rejects nonfinite numbers, unpaired surrogates, implicit tuple conversion, excessive depth and cycles. This is the engine's serialization convention. Existing default receipt bytes are unchanged.
- Manifest verification uses one bounded streaming helper. A wrong length and wrong SHA-256 give separate reasons. The helper also checks for changes to the opened file and its directory entry before accepting it.
- On POSIX, absolute paths are opened through directory descriptors without following symlinks. The publisher stages a private sibling, checks protected input identities again before replacement, flushes the file and syncs the directory after replacement. A durability error means the new output may already be visible. Inspect it before retrying. On Windows the implementation uses path-based checks, file flush and replacement without directory sync. Keep parents trusted. Concurrent modification of the same output remains last-writer-wins.
- Failure to clean a staging file preserves the primary exception and attaches cleanup_error locally. Inspect the output directory after a cleanup failure.

Using the installed wheel and the qualification command above, Linux x86_64 with CPython 3.12.16 passed 58 tests with zero failures and zero skips. Windows, macOS and other Python versions remain unverified in this run.
