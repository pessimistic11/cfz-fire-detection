"""Deterministic union-find connected-component builder for the Indoor
clean builder.

Per PROJECT_EXECUTION_PLAN §7.6.4 item 4 (Phase A-R1): near-duplicate
relations are an undirected graph over images, and the transitive
closure is the correct notion of "the same cluster". The pre-existing
v1 builder compared each item only to the cluster head, which is a
bug: A≈B and B≈C produced two size-2 clusters A-B and B-C, while the
correct answer is one component {A, B, C} (the v1 audit object is
called out in §7.6.2 item 2: "dHash 聚类只与当前簇首比较，不是声明
的单连接连通分量").

This module exposes:

  * :class:`UnionFind` — deterministic union-find with path
    compression and union-by-rank. Ties on rank are broken by
    deterministic id comparison (no hash randomization, so no two
    processes ever land on different roots for the same input).

  * :func:`connected_components` — given an ordered iterable of
    ``(id, hash)`` items and an iterable of ``(id_a, id_b, distance)``
    edges, return a deterministic mapping
    ``root_id -> set[id]``. The root of each component is the
    component member with the smallest ``hash`` value (so two runs
    over the same data land on the same split regardless of input
    order or Python ``PYTHONHASHSEED``).

The default threshold mirrors §2.3 dHash64: 4. The DCT pHash layer
(``scripts.indoor_clean.phash``) uses a separate, more permissive
threshold of 10; it is the caller's job to feed only the edges that
each layer's threshold accepts into this builder.
"""
from __future__ import annotations

from typing import Hashable, Iterable, Mapping

_DEFAULT_THRESHOLD = 4
Id = Hashable
Hash = int


class UnionFind:
    """Deterministic union-find with path compression + union-by-rank.

    Determinism: ties on rank are broken by comparing the candidate
    root names; no reliance on Python set / dict iteration order.
    """

    __slots__ = ("_parent", "_rank")

    def __init__(self, ids: Iterable[Id]) -> None:
        ids = list(ids)
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"UnionFind received duplicate ids (n={len(ids)})"
            )
        self._parent: dict[Id, Id] = {x: x for x in ids}
        self._rank: dict[Id, int] = {x: 0 for x in ids}

    def find(self, x: Id) -> Id:
        """Root of *x* with path compression."""
        if x not in self._parent:
            raise KeyError(f"unknown id: {x!r}")
        parent = self._parent
        # Iterative path compression.
        root = x
        while parent[root] != root:
            root = parent[root]
        # Now root is the root. Walk again and compress.
        cur = x
        while parent[cur] != root:
            nxt = parent[cur]
            parent[cur] = root
            cur = nxt
        return root

    def union(self, x: Id, y: Id) -> None:
        """Merge the components containing *x* and *y*.

        Deterministic merge: if both candidates have the same rank,
        the smaller id (by Python's <) becomes the parent. This is
        stable across processes and across different
        ``PYTHONHASHSEED`` values, because id ordering is by ``<``
        and the parent map is keyed by Python's built-in ``hash`` on
        id (which is stable per-process for the same id class).
        """
        rx = self.find(x)
        ry = self.find(y)
        if rx == ry:
            return
        rx_rank = self._rank[rx]
        ry_rank = self._rank[ry]
        if rx_rank < ry_rank:
            self._parent[rx] = ry
        elif ry_rank < rx_rank:
            self._parent[ry] = rx
        else:
            # Equal rank: deterministic tie-break on id ordering.
            # Smaller id wins as the new root.
            if str(rx) <= str(ry):
                self._parent[ry] = rx
                self._rank[rx] = rx_rank + 1
            else:
                self._parent[rx] = ry
                self._rank[ry] = ry_rank + 1

    def members(self) -> dict[Id, set[Id]]:
        """Return a fresh dict ``root -> set[member]`` for every
        non-trivial component. Singletons are included (the caller can
        drop them if it wants; the cluster splitter needs to see
        them to assign each singleton to either train or holdout)."""
        out: dict[Id, set[Id]] = {}
        for x in list(self._parent.keys()):
            r = self.find(x)
            if r not in out:
                out[r] = set()
            out[r].add(x)
        return out


def default_threshold() -> int:
    """Default distance threshold: 4 (matches scripts.indoor_clean.
    dhash.is_near_duplicate)."""
    return _DEFAULT_THRESHOLD


def connected_components(
    items: Iterable[tuple[Id, Hash]],
    *,
    edges: Iterable[tuple[Id, Id, int]] = (),
    threshold: int | None = None,
) -> dict[Id, set[Id]]:
    """Build the near-duplicate connected-component graph.

    Args:
      items: ordered ``(id, hash_int)`` pairs. ``hash_int`` may be any
        deterministic 64-bit value (typically a dHash or pHash). It
        is used ONLY to break component-root ties (smaller hash wins
        as the root). Edges do not consult the hash.
      edges: iterable of ``(id_a, id_b, distance)`` triples. Edges
        with ``distance > threshold`` are dropped before union.
        A generator is acceptable (the builder consumes it once).
      threshold: maximum Hamming distance still counted as a "near-
        duplicate" edge. Defaults to :data:`_DEFAULT_THRESHOLD`.

    Returns:
      A fresh dict ``root_id -> set[member_id]``. The root of each
      component is the in-component member with the smallest
      ``hash`` value (after union-by-rank collapses the partition).

    Raises:
      KeyError: when an edge references an id not in *items*.
      ValueError: when *threshold* is negative.
    """
    if threshold is None:
        threshold = _DEFAULT_THRESHOLD
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")

    item_list = list(items)
    if not item_list:
        return {}

    ids = [i for i, _ in item_list]
    hash_by_id: dict[Id, Hash] = {i: h for i, h in item_list}

    uf = UnionFind(ids)
    for a, b, distance in edges:
        if a not in uf._parent or b not in uf._parent:
            raise KeyError(
                f"edge references unknown id: ({a!r}, {b!r}); "
                f"ids declared in items: {sorted(ids, key=str)!r}"
            )
        if distance <= threshold:
            uf.union(a, b)

    raw = uf.members()
    # Re-root each component to the in-component member whose hash is
    # strictly smallest (deterministic regardless of union-find tie
    # choices).
    out: dict[Id, set[Id]] = {}
    for _ignored_root, members in raw.items():
        # All members share the same hash_by_id mapping; pick the min
        # by hash, then break ties by id ordering (str <).
        sorted_members = sorted(
            members,
            key=lambda m: (hash_by_id[m], str(m)),
        )
        new_root = sorted_members[0]
        out[new_root] = set(members)
    return out


__all__ = ["UnionFind", "connected_components", "default_threshold"]
