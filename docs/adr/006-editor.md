# 006 · Desktop toolkit and renderer

## Decision

The editor uses PySide6-Essentials for the window and moderngl on OpenGL 3.3 for drawing. Both are optional dependencies (`sengine[editor]`). The headless engine and the worker do not import them.

`applications/tools` in the pinned SLAI checkout has storage, errors and web server helpers. It has no desktop window toolkit, docking or 3D view to reuse. Its preference storage and SLAI's logger are staged into the wheel with verified digests, as the other shared modules are.

PySide6 was already the proposed candidate in [ARCHITECTURE.md](../ARCHITECTURE.md). It supplies docking, saved layouts, accessibility and high-DPI support. It is LGPL-3.0 and used as an unmodified package. moderngl is MIT.

MuJoCo's CPU visualization scene remains a headless probe. It cannot show SGEO materials, textures, selection or handles. bgfx would add a native window, shader toolchain and a second build matrix. The view needs one forward pass with shadows and an identifier pass for picking, which fits in one Python module.

## Consequences

- There is one renderer. It draws compiled SGEO surfaces with matrices from the native rig player or the native runtime. It holds no scene state.
- Widgets hold no domain logic. [Session](../../app/shell/session.py) is the only path from the interface to documents, runs and the worker. One background thread owns worker calls.
- An edit shows at once as a prediction. The committed revision replaces it. A failed commit restores the last committed state and drops edits that were queued after it.
- Drawing needs OpenGL 3.3. Without it the window opens and the view shows the reason.
