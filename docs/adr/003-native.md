# 003 · Native dependencies

## Decision and evidence

Use one [MuJoCo 3.3.7](https://github.com/google-deepmind/mujoco/tree/3.3.7) runtime for contact dynamics, joint constraints, geometry queries and CPU visualization scene construction. Its Apache-2.0 distribution includes native headers and the shared library in the Python package. Preserve upstream notices when redistributing. CMake locates that package during configuration. The standalone executable needs the shared library at runtime and never starts Python. Use [pybind11 2.13.6](https://github.com/pybind/pybind11/tree/v2.13.6) at build time only. The binding holds a unique runtime owner, copies values, releases the GIL for stepping and avoids writable NumPy views. These choices trade snapshot copying and topology recompilation for simple ownership.

The [tests](../../tests_c/runtime.cpp) compile and execute a rotated, hinged body, reject a degenerate hull transaction, construct an mjvScene with mjv_updateScene and release it. The [wheel tests](../../tests_py/test_native.py) use the same library for contacts, raycasts, trigger pairs, interpolation and frame export. These probes qualify Linux x86-64 CPU use only. No window, graphics driver, GPU frame time or native UI embedding is qualified. Windows build rules target x64 MSVC using exports from the wheel DLL. Windows and macOS need separate runners before support claims.

## Candidates deferred

* [Jolt Physics](https://github.com/jrouwe/JoltPhysics) is an MIT-licensed C++ option for parallel rigid-body workloads. A source build would add compiler, SIMD, allocator and job-system configuration. Before any replacement, pin a tag, build its CMake library for each target, run the same ball, hinge, invalid hull and removal cases in an isolated evaluation and compare single-worker replay, memory and latency. This phase selected the backend with a packaged articulated simulation path. No Jolt build or performance comparison was performed.
* [bgfx](https://github.com/bkaradzic/bgfx) is a BSD-2-Clause graphics candidate. A native integration must coordinate compatible bx, bimg and shader tools, a platform window handle and render-thread ownership. Before adoption, pin those revisions, compile shaders and present a frame from SEF1 poses in a real host window, then resize, recreate and tear down under validation on each target graphics API. Measure CPU submission, GPU frame cost and resource lifetime. This headless build makes no bgfx selection or claim of renderer support.

The native core consumes no agent runtime. Changing the solver, precision, build options, asset convention or thread count requires renewed qualification.
