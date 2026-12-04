"""Family / cluster canonical selection for the Indoor clean builder.

When two or more images share a Roboflow ``source_id`` family (or land
in the same dHash64 near-duplicate cluster), exactly one becomes the
canonical representative. Selection follows the priority order in
``docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md``
§2.6:

    1. decode success (caller passes ``can_open=True``);
    2. label-valid (caller passes ``label_valid=True``);
    3. presence of at least one fire bbox (preserves fire knowledge);
    4. highest pixel resolution;
    5. largest byte size;
    6. lexicographically smallest filename (final tie-break).

Each candidate is described by a :class:`FamilyMember`; :func:`pick_canonical`
returns the canonical ``path`` from the non-empty candidate list.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class FamilyMember:
    """One candidate within a source-family / near-duplicate cluster."""

    path: str
    can_open: bool
    label_valid: bool
    has_fire: bool
    width: int
    height: int
    byte_size: int


def _sort_key(member: FamilyMember) -> tuple:
    """Sort key for canonical selection.

    Tuples are ordered lexicographically; ``False`` sorts before
    ``True`` so booleans encoded as 0/1 work the same way. Negate
    width/height/byte_size so larger is "earlier" (canonical wins).
    """
    return (
        0 if member.can_open else 1,
        0 if member.label_valid else 1,
        0 if member.has_fire else 1,
        -int(member.width),
        -int(member.height),
        -int(member.byte_size),
        str(member.path),
    )


def pick_canonical(members: Iterable[FamilyMember]) -> str:
    """Return the canonical path from *members* per spec §2.6.

    Raises :class:`ValueError` when *members* is empty.
    """
    bucket: list[FamilyMember] = list(members)
    if not bucket:
        raise ValueError("cannot pick canonical from empty cluster")
    bucket.sort(key=_sort_key)
    return bucket[0].path


def pick_canonicals(clusters: Sequence[Sequence[FamilyMember]]) -> list[str]:
    """Run :func:`pick_canonical` over a sequence of clusters."""
    return [pick_canonical(cluster) for cluster in clusters]


__all__ = ["FamilyMember", "pick_canonical", "pick_canonicals"]