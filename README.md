# SEngine

![Startup](assets/SEngine_Logo.png)

Common simulation and execution platform for the broader SLAI ecosystem

**Phase 02 includes installed project services and a Linux worker for governed SLAI Spatial distance queries.** See [setup and qualification](docs/SLAI_INTEGRATION.md), [API](docs/API.md) and [security boundaries](docs/SECURITY.md). Phase 03 adds the [C++20 headless runtime, Python player and governed simulation](docs/NATIVE_RUNTIME.md). Phase 04 adds [static SGEO compilation and revisioned editing](docs/SGEO_INTEGRATION.md) through the [installed Python API](docs/API.md#static-sgeo-documents). Phase 06 adds the [desktop editor](docs/EDITOR.md) with Scene, Rigging and Simulation workspaces, on Windows as well as Linux. Phase 07 adds [governed training, experiments and play](docs/TRAINING.md) with SLAI's Learning and Simulation Agents, and the Training, Game and Experiment workspaces. Training is off until you allow it. Phases 08 to 12 make every scene of a project usable as a [task](docs/ENVIRONMENTS.md): create it, rig it, simulate it with physical joints, train a policy on it, evaluate that policy on unseen episodes and play the result as a game. See the [current qualification](docs/qualification/production-12.md) and the [latest hardening record](docs/qualification/hardening-14.md).

![Editor](docs/qualification/editor-06/scene.png)

## Install and validate

Use a C++20 compiler and Python 3.10–3.12. Windows 11 x64 and Linux x86-64 with CPython 3.12 are the tested environments. The build reads six verified modules from the [pinned SLAI checkout](configs/slai.lock.json). It does not fetch code. Inside `SLAI/applications/SEngine` the build finds SLAI automatically. For separate checkouts set `SLAI_ROOT` to the absolute SLAI directory. In PowerShell use `$env:SLAI_ROOT = "G:\GAIA\AI\SLAI"`.

```sh
python -m pip install ".[test]"
python -m slai_engine validate
python -m slai_engine player --ticks 24
python -m unittest discover -s tests_py -v
```

To start the desktop editor, follow the [editor guide](docs/EDITOR.md). `sengine editor --project DIR --play NAME` opens a project as a game.

Training and experiments need the packages in [requirements-training.txt](requirements-training.txt) in the worker environment. The commands are in the [training guide](docs/TRAINING.md#command-line).

The installed wheel includes all defaults and runs independently of the checkout. Use a regular installation. Editable mode does not stage build-time modules. See [settings, exit codes, upstream reuse and qualification](docs/ARCHITECTURE.md) and [.env.example](.env.example). Export variables explicitly.

## Architecture

- `app/`: desktop editor shell, workspaces, viewports, panels and launchers.
- `api/`: application API contracts and transport.
- `configs/`: versioned settings and upstream integration lock.
- `core/`: C++20 native runtime, physics, frame export, binding and headless player.
- `domain/`: engine domain contracts and schemas.
- `library/`: curated assets and templates.
- `utils/`: shared application utilities.
- `src/slai_engine/`: project, asset and application services.
- `src/slai_engine_worker/`: isolated SLAI service integration.
- `tests_py/`, `tests_c/`, `tests/`: Python, native C++ and integrated tests.

SGEO remains owned by upstream SLAI. See [SGEO integration](docs/SGEO_INTEGRATION.md).
