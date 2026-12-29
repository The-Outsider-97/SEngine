# Run the pinned diagnostic worker

For Windows use the [editor installation](EDITOR.md#install-on-windows). It creates the same two environments.

## Linux installation

Use CPython 3.12 and Git. Run these commands from SEngine. This creates a separate, disposable qualification workspace. Keep its absolute path for subsequent sessions. Use a dedicated checkout with the HTTPS origin shown below.

```bash
set -eu
base=$(mktemp -d)
export SLAI_ROOT="$base/SLAI"
git clone --filter=blob:none --sparse --branch SLAI-v.2.5 https://github.com/The-Outsider-97/SLAI.git "$SLAI_ROOT"
git -C "$SLAI_ROOT" checkout --detach ffc6e109d6c00e6747fe8d3c179e266a44be3d82
git -C "$SLAI_ROOT" sparse-checkout set applications/tools src checkpointing logs
python3.12 -m venv "$base/editor"
python3.12 -m venv "$base/worker"
export SLAI_WORKER_PYTHON="$base/worker/bin/python"
"$base/editor/bin/python" -m pip wheel --no-deps . -w "$base/dist"
"$base/editor/bin/python" -m pip install "$(ls "$base"/dist/*.whl)[test]" pydantic==2.13.4 PyYAML==6.0.3
"$SLAI_WORKER_PYTHON" -m pip install "$base"/dist/*.whl -r requirements-worker.txt
"$base/editor/bin/python" -m unittest discover -s tests_py -v
"$base/editor/bin/sengine" schema | cmp - api/schemas/v1.json
```

The test suite uses a temporary random key per real-worker test. Without SLAI_WORKER_PYTHON those tests skip. A skipped run cannot qualify the bridge. The command below provisions a new key only for this disposable workspace. Preserve the existing key for previously initialized Governance state.

```bash
cd "$base"
umask 077
python3.12 -c 'import secrets; open("governance.key","x").write(secrets.token_hex(32))'
cli="$base/editor/bin/sengine"
"$cli" version
"$cli" create --project "$base/demo"
"$cli" validate --project "$base/demo"
args=(--project "$base/demo" --slai-root "$SLAI_ROOT" --worker-python "$SLAI_WORKER_PYTHON" --state-dir "$base/state" --key-file "$base/governance.key")
"$cli" health "${args[@]}"
"$cli" smoke "${args[@]}"
```

Use `"$cli" worker "${args[@]}"` for foreground supervision. It emits health, checks the child every 15 seconds and stops on Ctrl+C or SIGTERM. Embedded callers use [application](../src/slai_engine/bootstrap.py) and [typed calls](API.md). No server listens. A missing key yields degraded health, exit 3 and denied query access. A bad lock or schema fails startup. Use identical wheel and Pydantic versions on both sides.

## Runtime inventory

SEngine base 12b564b8b0653cd53bb9fc7a2444e2a575dc045b. The lock matches SLAI-v.2.5 at ffc6e109d6c00e6747fe8d3c179e266a44be3d82. In src, inspected main 8b14b8719c6ae71e6bac93e15837e603ded1e0c8 differed only in presentation_formats/spt_document.py and spt_operations.py. No lock or upstream changes were needed.

| Upstream contract | Use and limits |
| --- | --- |
| src.agents.agent_factory.AgentFactory | One factory per child. get_registered_agent_types and get_agent_dependency_report distinguish registration from runtime availability. create("spatial", scope_id=run) auto-starts Governance. get("governance") and installed_gate must agree. shutdown releases managed instances. |
| src.agents.governance_agent and governance.processing_context | Check core health, issue and verify a tenant-scoped service identity, classify numeric data through the attached Privacy DataID adapter, then pass ProcessingContext to SpatialAgent.execute. No generic perform_task route. |
| src.utils.sgeo | Check FORMAT_VERSION 0.3.0, SCHEMA slai.sgeo/0.3 and callable open_document, inspect and validate. No SGEO authoring. |
| src.communication and logs.logger | BaseAgent.execute observes installed communication. No protected host is provisioned. Upstream logs stay in the child. Engine diagnostics emit operation, correlation and compatibility metadata. |
| ProvenanceAgent.record_derivation, SafetyAgent.validate_action, ObservabilityAgent.evaluate_performance | No provider invocation for this numeric diagnostic. A producer UUID and digest record a reference, without certifying a derivation. |
| HandlerAgent and ExecutionAgent.perform_task, orchestrator_agent | General task routing and side effects are outside the allowlist. |
| src.agents.learning.external_dispatch.dispatch | Used through LearningAgent.perform_task with mode external, inside the Governance gate. See [lab session](#lab-session). |

SLAI's checkpointing, logs, src and applications/tools trees must be available. The [worker dependencies](../requirements-worker.txt) sufficed in a fresh virtual environment. Torch was absent. The upstream factory reported 35 registrations. Missing optional providers remain visible in health. The diagnostic session launches no training, paid inference, native engine, UI or alternative controller.

## Lab session

Training and experiments use a second worker process, started with [requirements-training.txt](../requirements-training.txt) installed. It proves each capability at its first use: one simulated episode with the Simulation Agent, and one governed decision or update with a throwaway learner. An experiment without a policy therefore does not load PyTorch. `sengine services` prints every operation with its provider, authority, packages and time limit.

| Upstream contract | Use |
| --- | --- |
| LearningAgent.perform_task, mode external | configure, start_episode, decide, executed, feedback, end_episode, abort_episode, checkpoint, restore and metadata. SLAI owns the algorithm, the transition store and the update. SEngine contains no learning code. |
| checkpointing.CheckpointManager | Atomic, verified policy versions with parent links, in the private worker state. |
| SimulationAgent.execute | rollout, monte_carlo, sensitivity and analysis on models that the worker registers. |
| Governance core | authorize, issue_grant, verify_grant, revoke, and the dataset, model and training run registers. |

### How the agents work together

One study or training job is a fixed chain, and every link is a separate governed request:

1. **Governance** decides, registers the lineage and signs the grant.
2. The **Learning Agent** proposes one action for each native world. SEngine checks it against the present state, executes it and reports what it measured.
3. The **Simulation Agent** runs the comparison controllers of an experiment, ranks alternatives in a game, and computes intervals, convergence and effects.
4. The **Spatial Agent** measures distances in the scene.

The host carries the results from one agent to the next. No agent calls another, and no agent acts on the world by itself.

Animation, Planning, Reasoning, Control, Optimization, Quality, Verification, Provenance and the other registered agents are not connected. No operation of SEngine needs them now, and the window does not present them as available. SEngine's rig editing, inverse kinematics and motors are its own deterministic code and are not presented as agent work. SLAI's communication host is not installed, because no messages pass between agents.

Upstream was not changed. On 22 December 2026 `main` was at 8b14b8719c6ae71e6bac93e15837e603ded1e0c8. It differs from the pin in `src/utils/presentation_formats`, `applications/tools/server/http.py` and their tests only. None of these files is loaded, so the lock stays. The development branch SLAI-v.2.5 had moved to 83c7225f968d8cab8034f7576c29ac098dea97ed with 56 changed source files, also in simulation and checkpointing. That revision is not qualified.

On 29 December 2026 the head of SLAI-v.2.5, a13940450300c7241837fa631117a0a014039dce, was tried in its own environment. It does not work with SEngine: commit 70de9230 added Governance rules that require evidence for all agent input (GOV-CLS-02), and SLAI's own classifier accepts only numbers and booleans. Governed calls of SEngine are therefore refused. SEngine does not attest its own input to get past that rule. The lock stays until SLAI offers a way to supply this evidence. See the [record](qualification/hardening-14.md).

## Qualification on 18 December 2026

Linux x86_64, CPython 3.12.16 in separate editor and worker virtual environments, wheel 0.1.0.dev1. Built with `SLAI_ROOT=$PWD/../SLAI python -m pip wheel --no-build-isolation --no-deps . -w ../dist`, installed in both environments. The local editor venv inherited system packages. The clean worker venv did not. From the repository with SLAI_ROOT and SLAI_WORKER_PYTHON set, `../editor/bin/python -m unittest discover -s tests_py -v` ran 74 tests in 43.566 s, 0 failures, 0 errors, 0 skips. The schema comparison above and worker pip check passed. `cmake --preset native` and `cmake --build --preset native` built the existing static scaffold. This says nothing about native gameplay.

The installed smoke command ran outside the checkout in /tmp. Request 877e9b47-1619-4f68-8892-5e4ada34ac59 returned SpatialAgent Euclidean distance 5.0 for [0,0,0] to [3,4,0]. The same request had one ALLOW record in data/governance/decisions.db under policy slai-gov-2a82109feb6ada6d. The engine rejected learning.train as permission (d780510d-3bd6-4f0e-ab9d-35e6aebd65fd) before upstream dispatch. [Health evidence](qualification/linux-smoke.json) omits the host interpreter path.

Tests also cover a second distance (7.0), artifact substitution, invalid revisions, malformed frames, stale replies, replay, absent key, version mismatches, timeout, cancellation, killed child, restart limit, signal shutdown and descriptor counts. This run covers Linux only. Windows IPC was added and tested later, see the [editor qualification](qualification/editor-06.md). macOS IPC remains disabled. No upstream full-suite or remote CI result is implied.
