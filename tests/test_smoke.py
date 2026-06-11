"""Smoke tests for the benchmark package.

Real comparative tests use ``mmcontext.simulator`` for synthetic fixtures and
run on Python 3.11-3.13. torch is large, so the full embedding suite runs in CI
/ on the maintainer's machine, not the sandbox; these import-light tests run
anywhere.
"""

import importlib


def test_package_imports():
    """The top-level package and import-light submodules import cleanly."""
    pkg = importlib.import_module("mmcontext_benchmark")
    assert hasattr(pkg, "__version__")
    for sub in ("artifacts", "adapters", "embed", "eval", "collect"):
        importlib.import_module(f"mmcontext_benchmark.{sub}")


def test_adapters_registered():
    """Built-in adapter kinds are discoverable."""
    from mmcontext_benchmark.adapters.registry import available_kinds

    kinds = available_kinds()
    assert {"mmcontext", "scsa", "cellwhisperer"}.issubset(set(kinds))


def test_depends_on_mmcontext():
    """Benchmark imports mmcontext; document the one-way edge."""
    try:
        import mmcontext  # noqa: F401
    except ImportError:
        import pytest

        pytest.skip("mmcontext not installed in this environment")
