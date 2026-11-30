"""Pytest fixtures + path setup for NanoBanana2 tests.

Tests import the package by name. We register the project root in
sys.path so they can `import gemini_client`, `import shared.conversions`,
etc., without going through ComfyUI's loader.
"""

import os
import sys

# Project root is one level above this conftest.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Stand-in for ComfyUI's folder_paths: input/output/temp folders under one scratch dir.
if "folder_paths" not in sys.modules:
    import tempfile
    import types

    _base = tempfile.mkdtemp(prefix="nb2_folders_")
    folder_paths = types.ModuleType("folder_paths")
    for _name in ("input", "output", "temp"):
        os.makedirs(os.path.join(_base, _name), exist_ok=True)
        setattr(folder_paths, f"get_{_name}_directory",
                (lambda p=os.path.join(_base, _name): p))
    folder_paths.get_annotated_filepath = lambda name: os.path.join(_base, "input", name)
    sys.modules["folder_paths"] = folder_paths
