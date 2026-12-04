"""External initialization branch (Stage D/E): schemas, prefix reuse, gates and local tests.

This package deliberately stops at the paid boundary: it prepares, verifies, admits capacity and
seals the external branch, and it refuses every GPU stage until a human-confirmed range and an
execution seal exist. The training orchestration is delivered with that paid stage.
"""
from . import adapter, checks, common, fixtures, numerics, schema  # noqa: F401

__all__ = ['adapter', 'checks', 'common', 'fixtures', 'numerics', 'schema']
