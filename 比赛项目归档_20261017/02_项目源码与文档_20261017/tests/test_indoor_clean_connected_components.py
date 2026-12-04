"""Unit tests for scripts.indoor_clean.connected_components.

Per PROJECT_EXECUTION_PLAN §7.6.4 item 4 (Phase A-R1): near-duplicate
relations must use a deterministic union-find connected-component
builder. The pre-existing v1 builder only compared each item to the
cluster HEAD, which is a transitive-comparison bug (A≈B and B≈C
would be linked as two size-2 clusters A-B and B-C, but the system
needs A-B-C as one component).

This module exposes two primitives:

  * ``UnionFind`` — a deterministic union-find with path compression
    and union-by-rank. Ties on rank are broken by sorting on the
    candidate root (so the run is reproducible across processes and
    Python's hash randomization toggle).
  * ``connected_components`` — given a list of (id, hash) and an
    iterable of (id_a, id_b, distance) edges, return a deterministic
    mapping ``root_id -> set[id]``.

The output ordering requirement (root chosen by min-SHA) is the
planner-level invariant: train/holdout splits downstream decide which
component goes where, but if two runs of the same input produce
different component roots, the splits drift.
"""
from __future__ import annotations

from typing import Iterable

import pytest


# -- UnionFind mechanics ----------------------------------------------------


def test_uf_initial_state_each_node_is_its_own_root() -> None:
    from scripts.indoor_clean.connected_components import UnionFind
    uf = UnionFind(["a", "b", "c"])
    for name in ("a", "b", "c"):
        assert uf.find(name) == name


def test_uf_unions_two_nodes() -> None:
    from scripts.indoor_clean.connected_components import UnionFind
    uf = UnionFind(["a", "b", "c"])
    uf.union("a", "b")
    assert uf.find("a") == uf.find("b")
    assert uf.find("c") != uf.find("a")


def test_uf_path_compression_collapses_chain() -> None:
    from scripts.indoor_clean.connected_components import UnionFind
    uf = UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("b", "c")
    uf.union("c", "d")
    # After path compression, all four point to the same root.
    roots = {uf.find(x) for x in ("a", "b", "c", "d")}
    assert len(roots) == 1


def test_uf_unknown_node_raises() -> None:
    from scripts.indoor_clean.connected_components import UnionFind
    uf = UnionFind(["a"])
    with pytest.raises(KeyError):
        uf.find("missing")
    with pytest.raises(KeyError):
        uf.union("a", "missing")


# -- connected_components semantics ----------------------------------------


def _edges(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str, int]]:
    return [(a, b, 2) for a, b in pairs]


def test_connected_components_singleton_clusters_for_no_edges() -> None:
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0xAA), ("b", 0xBB), ("c", 0xCC)]
    components = connected_components(items, edges=[])
    assert len(components) == 3
    assert all(len(v) == 1 for v in components.values())


def test_connected_components_transitive_linkage() -> None:
    """A-B and B-C must end up in the SAME component (the v1 bug)."""
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0x01), ("b", 0x02), ("c", 0x03)]
    edges = _edges([("a", "b"), ("b", "c")])
    components = connected_components(items, edges=edges)
    assert len(components) == 1
    [only] = list(components.values())
    assert only == {"a", "b", "c"}


def test_connected_components_threshold_filters_edges() -> None:
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0x01), ("b", 0x02), ("c", 0x03)]
    # Distance 5 with threshold 4 → no edges accepted.
    edges = [("a", "b", 5), ("b", "c", 5)]
    components = connected_components(items, edges=edges, threshold=4)
    assert len(components) == 3
    components2 = connected_components(items, edges=edges, threshold=6)
    assert len(components2) == 1


def test_connected_components_root_chosen_by_min_content_hash() -> None:
    """Reproducibility: feeding items in different order MUST yield the
    same root per component (chosen by min hash, NOT insertion order,
    because Python's set iteration orderings can vary across hash-
    randomization seeds)."""
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items_a = [
        ("zzz", 0xFF), ("aaa", 0x01), ("mmm", 0x80), ("bbb", 0x10),
    ]
    items_b = list(reversed(items_a))
    edges = _edges([("zzz", "aaa"), ("mmm", "bbb"), ("aaa", "mmm")])
    components_a = connected_components(items_a, edges=edges)
    components_b = connected_components(items_b, edges=edges)
    # Both must merge into one component whose root = argmin by hash.
    roots_a = list(components_a.keys())
    roots_b = list(components_b.keys())
    assert len(roots_a) == 1
    assert len(roots_b) == 1
    assert roots_a == roots_b, (
        f"components differ across orderings: a={roots_a!r} b={roots_b!r}"
    )


def test_connected_components_disjoint_path_a_to_c_via_b() -> None:
    """A-B with distance 2, B-C with distance 2, A-C with distance 9
    (above threshold). Both A-B and B-C should be accepted; the
    component must contain all three ids."""
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0x01), ("b", 0x02), ("c", 0x03)]
    edges = [("a", "b", 2), ("b", "c", 2), ("a", "c", 9)]
    components = connected_components(items, edges=edges, threshold=4)
    assert len(components) == 1
    [only] = list(components.values())
    assert only == {"a", "b", "c"}


def test_connected_components_rejects_edge_with_unknown_id() -> None:
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0x01), ("b", 0x02)]
    edges = [("a", "ghost", 2)]
    with pytest.raises(KeyError):
        connected_components(items, edges=edges)


def test_connected_components_default_threshold_matches_dhash() -> None:
    """The default threshold for connected_components is the §2.3
    dHash64 value of 4 (this is a near-duplicate graph over dHash;
    the DCT pHash layer is separate and has its own threshold)."""
    from scripts.indoor_clean.connected_components import (
        default_threshold,
    )
    assert default_threshold() == 4


def test_connected_components_iter_edges_accepts_iterator() -> None:
    """Edges can be a generator — the builder must consume it once,
    not multiple times."""
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("a", 0x01), ("b", 0x02), ("c", 0x03)]
    edge_iter = iter([("a", "b", 2), ("b", "c", 3), ("a", "c", 1)])
    components = connected_components(items, edges=edge_iter, threshold=4)
    assert len(components) == 1


# -- canonical ordering ----------------------------------------------------


def test_connected_components_output_is_hash_sorted() -> None:
    """The set of components, when listed in stable order (alphabetical
    by root id, alphabetical by member id), must be reproducible
    across runs."""
    from scripts.indoor_clean.connected_components import (
        connected_components,
    )
    items = [("c", 0x03), ("a", 0x01), ("b", 0x02)]
    edges = _edges([("a", "b"), ("b", "c")])
    comps = connected_components(items, edges=edges)
    # Only one component; verify its members are also a set (not a
    # list), and that the root chosen is the min-hash id.
    assert len(comps) == 1
    [only_root] = list(comps.keys())
    assert only_root == "a"  # 0x01 is the min hash
    # Members are a set; no ordering contract for `set`.
    assert comps[only_root] == {"a", "b", "c"}
