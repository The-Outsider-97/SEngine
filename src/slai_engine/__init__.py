"""SEngine application services and coordination."""

import sys

if sys.platform == "win32":
    import os
    from importlib.metadata import distribution

    _dll_path = os.add_dll_directory(str(distribution("mujoco").locate_file("mujoco")))
