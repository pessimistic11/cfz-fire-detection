"""Small stdlib test runner for this reconstructed project.

The current workstation Python does not have pytest installed. This runner
imports every tests/test_*.py file and executes top-level test_* functions so
the restored scripts can still be checked without adding dependencies.
"""
from __future__ import annotations

import importlib.util
import inspect
import sys
import tempfile
import traceback
from pathlib import Path


def load_module(path: Path):
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        import pytest
    except ImportError:
        pytest = None

    if pytest is not None:
        # Limit collection to project tests so temporary dependency artifacts
        # under tmp/ cannot be mistaken for repository tests.
        return int(pytest.main([str(root / "tests")]))

    failures = []
    count = 0
    for path in sorted((root / "tests").glob("test_*.py")):
        module = load_module(path)
        for name, fn in sorted(vars(module).items()):
            if name.startswith("test_") and inspect.isfunction(fn):
                count += 1
                try:
                    kwargs = {}
                    sig = inspect.signature(fn)
                    if "tmp_path" in sig.parameters:
                        with tempfile.TemporaryDirectory() as td:
                            kwargs["tmp_path"] = Path(td)
                            fn(**kwargs)
                    else:
                        fn()
                    print(f"PASS {path.name}::{name}")
                except Exception:
                    failures.append((path.name, name, traceback.format_exc()))
                    print(f"FAIL {path.name}::{name}")
    if failures:
        print("\nFailures:")
        for file_name, name, tb in failures:
            print(f"\n--- {file_name}::{name} ---")
            print(tb)
        print(f"\n{len(failures)} failed, {count - len(failures)} passed")
        return 1
    print(f"\n{count} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
