# SEngine
Common simulation and execution platform for the broader SLAI ecosystem

**Status: architecture scaffold only.** SLAI Engine (SEngine) is intended to unite scene creation, rigging, simulation, training, game development and experimentation around a shared native engine and SLAI intelligence. Modules are intentionally unimplemented at this stage; the repository does not yet provide a working editor, renderer, physics simulation, training service or player.

## Architecture

- `app/`: desktop editor shell, workspaces, viewports, panels and launchers.
- `api/`: application API contracts and transport.
- `configs/`: reserved validated settings and verified upstream integration lock.
- `core/`: C++20 native module hierarchy, headers, bindings and player scaffolding.
- `domain/`: engine domain contracts and schemas.
- `library/`: curated assets and templates.
- `utils/`: shared application utilities.
- `src/slai_engine/`: project, asset and application services.
- `src/slai_engine_worker/`: isolated SLAI service integration.
- `tests_py/`, `tests_c/`, `tests/`: Python, potential C ABI and integrated tests.

SGEO remains owned by upstream SLAI. The integration baseline is recorded in [configs/slai.lock.json](configs/slai.lock.json), pinned to the verified SLAI-v.2.5 commit. No upstream dependency is downloaded or imported automatically by this scaffold.

## Scaffold development

Python 3.10–3.12 (3.11 recommended), a C++20 compiler and CMake 3.20+ are the intended foundational toolchain. Python packages use explicit namespaced mappings from the repository directories; install the project before importing them.

```sh
python -m pip install -e .
python -m unittest discover -s tests_py -v
cmake --preset native
cmake --build --preset native
```

The native build produces only an empty-module static library; it does not produce a functional editor, Python extension or player. `python -m slai_engine` explicitly reports that the runtime is not implemented. Proposed third-party backends and agent integrations will be qualified in a subsequent development phase.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SGEO_INTEGRATION.md](docs/SGEO_INTEGRATION.md). Copy `.env.example` to an ignored local `.env` when needed.
