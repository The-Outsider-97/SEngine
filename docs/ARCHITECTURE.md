# Architecture

The design separates editable SGEO documents, C++ native execution, Python application workflows, and isolated SLAI intelligence. All six workspaces share a single native runtime and project lifecycle.

The editor and application API call application services, which validate domain contracts and then use either native core bindings or the isolated SLAI worker. Domain contracts must not import UI, native or SLAI implementation modules. The worker must resolve the upstream checkout separately to avoid importing another project's generic `src` package.

Initial choices: Python 3.11, C++20 and CMake; PySide6, pybind11, bgfx and Jolt are proposed candidates, not installed or qualified by this scaffold. Keep one rendering/physics implementation and no engine-specific agents. Modules are intentionally unimplemented.
