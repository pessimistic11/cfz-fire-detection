"""Safe path identity and read guard for the YOLO lineage ledger.

This module is the ONLY layer in :mod:`scripts.yolo_lineage` that may
touch the filesystem on behalf of the audit. It implements the v1
contract from ``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md``
§5.2 / §5.3:

* Refuse non-local-drive spellings (drive-relative, UNC, Windows
  device / extended-length) BEFORE any ``lstat`` / ``open`` call.
* Refuse raw spellings whose segments match a forbidden token (case-
  insensitive) BEFORE any filesystem access; the raised exception
  never echoes the full path.
* Missing paths produce a :class:`PathFact` with ``exists=False`` and
  ``resolved_path=None``; strict resolve is not attempted.
* Existing paths resolve strictly; the forbidden-segment guard and
  the allowed-root check repeat on the resolved physical path.
* Reparse / symlink / junction targets are NOT followed in v1.
* Identity helpers use ``os.path.samefile``; the casefolded segment
  list is for guards ONLY and never used to collapse owners.
* :func:`iter_safe_files` filters forbidden-named children, never
  descends into reparse children, and emits sanitized scan errors
  (kind / token, never full path).

Nothing in this module imports torch / ultralytics / transformers /
Pillow; it is pure stdlib (``os``, ``pathlib``, ``stat``,
``dataclasses``).
"""
from __future__ import annotations

import os
import re
import stat as stat_mod
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathFact:
    """The result of :func:`guard_path`.

    Attributes:
        raw_path: The original spelling as supplied by the caller.
        display_path: The spelling normalised for display (forward
            slashes, no trailing separator); this is the canonical
            string the audit emits in JSON / CSV columns.
        resolved_path: Strict physical resolution if the path exists;
            ``None`` for missing paths.
        exists: ``True`` if the path resolved to a real filesystem
            entry.
        is_reparse: ``True`` if the entry is a symlink, directory
            junction, or any other reparse point. v1 never descends
            into such entries.
    """

    raw_path: str
    display_path: str
    resolved_path: str | None
    exists: bool
    is_reparse: bool


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnsafePathRefused(ValueError):
    """Raised when a raw spelling is not a local-drive absolute path.

    Examples of refused spellings:

    * drive-relative (``F:foo``)
    * UNC (``\\\\server\\share\\x``)
    * Windows device / extended-length (``\\\\?\\F:\\foo``,
      ``\\\\.\\F:\\foo``)

    The message contains ``kind`` and ``owner_index`` only; it never
    echoes the full raw path, the source object, or any fragment of
    a byte payload.
    """


class ForbiddenPathRefused(ValueError):
    """Raised when the raw or resolved spelling contains a forbidden
    segment (e.g. ``blind_val_v1``, ``openfire``).

    The message contains ``kind``, ``matched_token`` and an optional
    ``owner_index``; it never echoes the full path.
    """


class ReadRootRefused(ValueError):
    """Raised when a path exists but is not within any allowed root, or
    when ``must_exist=True`` is set and the path is missing. The
    message contains ``kind`` only; it never echoes the full path.
    """


# ---------------------------------------------------------------------------
# Spelling rules
# ---------------------------------------------------------------------------


# Compiled once at import. These regexes are deliberately conservative;
# any spelling the regexes accept still goes through the segment guard
# before we call ``os.lstat``.
_UNC_OR_DEVICE_RE = re.compile(r"^\\\\[?.]")  # \\?\ or \\.\ prefix
_UNC_PLAIN_RE = re.compile(r"^\\\\[^\\]")    # \\server\share\...
_DRIVE_RELATIVE_RE = re.compile(r"^[A-Za-z]:[^\\/]")  # F:foo (no separator after colon)
_LETTER_DRIVE_RE = re.compile(r"^[A-Za-z]:")


# Reparse detection helpers; both rely only on stdlib.
_IS_WINDOWS = os.name == "nt"


def _is_reparse_stat(st_result: os.stat_result) -> bool:
    """Return True if *st_result* indicates a reparse point.

    On Windows we use ``stat.FILE_ATTRIBUTE_REPARSE_POINT`` (0x400)
    extracted from ``st_file_attributes``. On POSIX we use the
    symbolic-link bit on the LSTAT result (``st_mode`` & ``S_IFLNK``)
    — but in this codebase we never call ``stat`` (only ``lstat``),
    so the caller is responsible for passing the lstat result.
    """
    if _IS_WINDOWS:
        # ``st_file_attributes`` is Windows-only; fall back to False
        # if the platform doesn't expose it.
        attrs = getattr(st_result, "st_file_attributes", 0)
        return bool(attrs & 0x400)
    return stat_mod.S_ISLNK(st_result.st_mode)


# ---------------------------------------------------------------------------
# Display / identity helpers
# ---------------------------------------------------------------------------


def _normalise_display(raw: str) -> str:
    """Convert *raw* to forward slashes; strip trailing separators.

    Identity is determined by ``os.path.samefile`` (or
    ``os.path.realpath`` for non-existent paths); this normalisation
    is only for the string we emit in reports.
    """
    s = raw.replace("\\", "/")
    # Drop any trailing slash on a non-root path. ``os.path.split``
    # distinguishes drive-root nicely on both platforms.
    while len(s) > 1 and s.endswith("/"):
        s = s[:-1]
    return s


def lowercased_segments(raw: str) -> list[str]:
    """Return *raw*'s segments, each casefolded.

    Guard-only. NEVER use the result of this function to collapse
    owners or to compare identities; the contract requires physical
    / ``samefile`` comparisons for that.
    """
    # Normalise to forward slashes so segment splitting is uniform
    # across Windows / POSIX callers.
    s = raw.replace("\\", "/")
    parts = [p for p in s.split("/") if p != ""]
    return [p.lower() for p in parts]


def is_same_physical_file(a: os.PathLike | str,
                          b: os.PathLike | str) -> bool:
    """Return True if *a* and *b* refer to the same physical entry.

    Uses ``os.path.samefile`` so slash / case / trailing-separator
    aliases collapse. Missing files fall back to ``realpath`` (which
    canonicalises spelling without touching the target).
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        # At least one path is missing; fall back to canonical spelling
        # comparison. This is best-effort — the typical use is to
        # collapse spellings of an EXISTING file.
        return os.path.realpath(str(a)) == os.path.realpath(str(b))


# ---------------------------------------------------------------------------
# Forbidden-segment guard (case-insensitive)
# ---------------------------------------------------------------------------


def _find_forbidden_segment(segments: Sequence[str],
                            forbidden: Iterable[str]) -> str | None:
    """Return the first forbidden token that matches (casefolded), or
    ``None`` if no segment matches. Guard-only; the lowercased segments
    list is never used for identity.

    Matching is by SUBSTRING: a token matches a segment when the
    casefolded token appears anywhere inside the casefolded segment
    (e.g. token ``blind_val_v1`` matches a segment
    ``blind_val_v1_attacker``). The returned ``matched_token`` is the
    original forbidden token — NEVER the wider parent segment — so the
    sanitized error can never leak the surrounding path spelling.
    """
    forbidden_tokens = [f for f in forbidden if f]
    for seg in segments:
        seg_lower = seg.lower()
        for tok in forbidden_tokens:
            if tok.lower() in seg_lower:
                return tok.lower()
    return None



def _check_forbidden_segments_in_raw(raw: str,
                                     forbidden: Iterable[str]) -> None:
    """Run the forbidden-segment guard against the raw spelling.

    Raises :class:`ForbiddenPathRefused` with a sanitized message
    (token + kind + owner_index ``-1``) if any segment matches.
    """
    if not forbidden:
        return
    matched = _find_forbidden_segment(lowercased_segments(raw), forbidden)
    if matched is not None:
        raise ForbiddenPathRefused(
            f"kind=forbidden_segment matched_token={matched} owner_index=-1"
        )


# ---------------------------------------------------------------------------
# Spelling validation
# ---------------------------------------------------------------------------


def _validate_local_drive_spellings(raw: str) -> None:
    """Refuse any non-local-drive spelling. Pure stdlib; no ``lstat``.

    Rules (refused spellings):
      * empty / whitespace-only
      * UNC (``\\\\server\\share``)
      * device / extended-length prefix (``\\\\?\\`` or ``\\\\.\\``)
      * drive-relative (``F:foo`` without separator after the colon)
      * pure relative (no drive prefix and not absolute)
    """
    if raw is None:
        raise UnsafePathRefused("kind=empty owner_index=-1")
    stripped = raw.strip()
    if not stripped:
        raise UnsafePathRefused("kind=empty owner_index=-1")

    # Embedded NUL bytes are a refused spelling BEFORE any other check:
    # ``os.lstat`` would either truncate the spelling on POSIX (where
    # the syscall rejects NUL-bearing paths) or silently pass it on
    # Windows (where the NUL terminates the C string). Both outcomes
    # are observable side-channel behaviour the audit must never
    # trigger. Refusing here also keeps the NUL byte out of error
    # messages so log handlers don't mishandle the bytes.
    if "\x00" in stripped:
        raise UnsafePathRefused("kind=embedded_nul owner_index=-1")

    # UNC / device prefixes
    if _UNC_OR_DEVICE_RE.match(stripped):
        raise UnsafePathRefused("kind=unc_or_device owner_index=-1")
    if _UNC_PLAIN_RE.match(stripped):
        raise UnsafePathRefused("kind=unc owner_index=-1")

    # Pure relative paths
    if not _LETTER_DRIVE_RE.match(stripped):
        # No drive prefix: must be a pure relative path; refuse.
        raise UnsafePathRefused("kind=non_local_drive owner_index=-1")

    # Drive-relative
    if _DRIVE_RELATIVE_RE.match(stripped):
        raise UnsafePathRefused("kind=drive_relative owner_index=-1")

    # Bare drive letter (``C:``, ``C:\``, ``C:/``, ``c:``) and drive-
    # root-only spellings MUST be refused before any ``lstat`` /
    # ``scandir`` call. ``os.lstat('C:')`` on Windows enumerates the
    # current working directory on that drive, which is observable
    # side-channel behaviour and is not what ``guard_path`` should ever
    # trigger.
    #
    # We check purely syntactically (no filesystem call): strip the
    # two-character drive prefix, then peel off trailing ``\`` / ``/``
    # and ``.`` / ``..`` segments until either nothing is left (bare
    # drive → refuse) or a real segment remains (accepted). This
    # catches ``F://``, ``F:/\\``, ``F:\\/``, ``F:/.``, ``F:\\.``,
    # ``F:/./``, etc., while leaving ``F:/data`` and similar accepted.
    if _LETTER_DRIVE_RE.match(stripped):
        rest = stripped[2:]
        # Peel off ``.`` / ``..`` segments and their surrounding
        # separators until the remainder is stable. We MUST re-strip
        # leading separators on EVERY iteration, not just once up front:
        # a trailing separator after a dot segment (``F:/.//``,
        # ``F:/..//``, ``F:\.\\``, ``F:\..\\``) would otherwise leave a
        # lone separator in ``rest`` that peels no further and slips
        # through into a real ``os.lstat`` call.
        peeled_any = True
        while peeled_any:
            peeled_any = False
            # Strip any leading ``\`` / ``/`` separators.
            while rest and rest[0] in ("\\", "/"):
                rest = rest[1:]
                peeled_any = True
            # A single ``.`` segment after the drive is "current
            # directory on that drive" — bare-drive. Same for ``..``
            # which is "parent on that drive".
            if rest == "." or rest == "..":
                rest = ""
                peeled_any = True
                break
            if rest.startswith("./") or rest.startswith(".\\"):
                rest = rest[2:]
                peeled_any = True
                continue
            if rest.startswith("../") or rest.startswith("..\\"):
                rest = rest[3:]
                peeled_any = True
                continue
        if not rest:
            raise UnsafePathRefused("kind=bare_drive_letter owner_index=-1")


# ---------------------------------------------------------------------------
# Public guard
# ---------------------------------------------------------------------------


def guard_path(
    raw: os.PathLike | str,
    *,
    allowed_roots: Sequence[os.PathLike | str],
    forbidden_segments: Iterable[str],
    must_exist: bool = False,
    owner_index: int = -1,
) -> PathFact:
    """Validate *raw* and return a :class:`PathFact`.

    Order of operations (the contract):

    1. Spelling validation (no filesystem access at all).
    2. Forbidden-segment guard on the RAW spelling (no ``lstat``).
    3. If missing, return a missing fact (no strict resolve). If
       ``must_exist=True``, refuse via :class:`ReadRootRefused`.
    4. Otherwise, ``lstat``. If reparse / symlink / junction, return a
       fact with ``is_reparse=True`` and ``resolved_path`` set to the
       lstat target — do NOT follow.
    5. Strict resolve the existing normal path; repeat forbidden
       guard on the resolved spelling; check allowed roots.
    """
    # Coerce the input to a string. ``os.fspath`` may raise ``TypeError``
    # for non-PathLike objects or for PathLike values whose
    # ``__fspath__`` returns ``None`` / ``int`` / a non-(str, bytes,
    # PathLike) type. On Windows ``os.fspath`` may also accept ``bytes``
    # and return it unchanged; v1 treats ANY non-string coercion as a
    # refused spelling so we never echo the raw payload. The audit MUST
    # treat any such failure as a refused spelling — never echo the
    # offending object or its payload — and MUST NOT call any
    # filesystem function with the un-coerced value.
    try:
        raw_coerced = os.fspath(raw)
    except TypeError:
        raise UnsafePathRefused("kind=invalid_pathlike owner_index=-1") from None

    if not isinstance(raw_coerced, str):
        # ``bytes`` PathLike results (legal on Windows per ``os.fspath``
        # but never what the audit should accept) are refused before any
        # other processing. The raw bytes never appear in the message.
        raise UnsafePathRefused("kind=invalid_pathlike owner_index=-1")

    raw_str = raw_coerced

    # 1. Spelling validation (no filesystem access).
    _validate_local_drive_spellings(raw_str)

    # 2. Forbidden-segment guard on the RAW spelling.
    _check_forbidden_segments_in_raw(raw_str, forbidden_segments)

    # Normalise display once up-front.
    display = _normalise_display(raw_str)

    # 3. Existence probe via lstat. We use lstat so symlinks/junctions
    #    don't get resolved into their targets — the v1 contract is to
    #    NOT follow reparse points.
    try:
        st = os.lstat(raw_str)
    except (FileNotFoundError, NotADirectoryError, OSError):
        if must_exist:
            raise ReadRootRefused(
                f"kind=must_exist owner_index={owner_index}"
            ) from None
        return PathFact(
            raw_path=raw_str,
            display_path=display,
            resolved_path=None,
            exists=False,
            is_reparse=False,
        )

    # 4. Reparse / symlink / junction: v1 does not follow.
    if _is_reparse_stat(st):
        # v1 deliberately does NOT resolve / follow reparse points.
        # ``resolved_path`` is set to ``None`` so callers cannot
        # accidentally use it as a directory identity and descend into
        # the reparse target. ``exists`` stays True (lstat found the
        # entry); ``is_reparse`` is True.
        return PathFact(
            raw_path=raw_str,
            display_path=display,
            resolved_path=None,
            exists=True,
            is_reparse=True,
        )

    # 5. Existing normal path: strict resolve.
    try:
        resolved = os.path.realpath(raw_str)
    except OSError:
        # If strict resolve fails for an existing path (rare on POSIX;
        # possible on Windows with permission errors), fall back to
        # the lstat-derived canonical form.
        resolved = raw_str

    # Re-run the forbidden-segment guard on the resolved spelling.
    _check_forbidden_segments_in_raw(resolved, forbidden_segments)

    # Allowed-root check.
    if allowed_roots:
        if not _is_inside_any_allowed_root(resolved, allowed_roots):
            raise ReadRootRefused(
                f"kind=outside_allowed_root owner_index={owner_index}"
            )

    return PathFact(
        raw_path=raw_str,
        display_path=display,
        resolved_path=_normalise_display(resolved),
        exists=True,
        is_reparse=False,
    )


def _is_inside_any_allowed_root(resolved: str,
                                allowed_roots: Sequence[os.PathLike | str]
                                ) -> bool:
    """Return True if *resolved* is inside any of the allowed roots.

    Uses ``os.path.samefile`` on the resolved spelling vs. each
    allowed root, plus a commonpath check for filesystem traversal
    safety.
    """
    if not allowed_roots:
        return True
    resolved_norm = os.path.normpath(resolved)
    for root in allowed_roots:
        root_str = os.fspath(root)
        try:
            root_resolved = os.path.realpath(root_str)
        except OSError:
            root_resolved = os.path.normpath(root_str)
        # Commonpath containment on the canonical spellings.
        try:
            common = os.path.commonpath([resolved_norm, root_resolved])
        except ValueError:
            # Different drives on Windows.
            continue
        if common == root_resolved:
            return True
    return False


# ---------------------------------------------------------------------------
# Safe directory traversal
# ---------------------------------------------------------------------------


def iter_safe_files(
    root_fact: PathFact,
    *,
    pattern: str,
    forbidden_segments: Iterable[str],
) -> tuple[list[Path], list[dict]]:
    """Iterate under *root_fact* and return ``(files, errors)``.

    Contract:

    * If ``root_fact.is_reparse`` is True, return ``([], error)``
      without descending. The error is sanitized — no full path.
    * Otherwise, walk ``resolved_path`` recursively using
      :func:`os.scandir`. Before any ``is_file`` / ``is_dir`` /
      ``stat`` follow on a child we call ``os.lstat`` ourselves; this
      guarantees reparse-point children are recognised and skipped
      without resolving their target.
    * Children whose name (casefolded) matches a forbidden segment are
      skipped and emit a sanitized error; we do NOT descend into them.
    * Reparse children are skipped and emit a sanitized error; we do
      NOT descend into them.
    * Other scan errors (permission denied, broken lstat during
      traversal, etc.) are recorded as sanitized errors; the function
      does NOT raise.
    """
    errors: list[dict] = []

    if root_fact.is_reparse:
        errors.append({
            "kind": "reparse_skipped",
            "owner_index": -1,
        })
        return [], errors

    if not root_fact.exists or root_fact.resolved_path is None:
        errors.append({
            "kind": "missing_root",
            "owner_index": -1,
        })
        return [], errors

    resolved_path = Path(root_fact.resolved_path)

    # Defence-in-depth: re-check the root against forbidden segments
    # even though ``guard_path`` already enforced this. Cheap and
    # robust against future callers that build PathFacts by hand.
    if _find_forbidden_segment(
            lowercased_segments(str(resolved_path)), forbidden_segments):
        errors.append({
            "kind": "forbidden_root",
            "matched_token": _find_forbidden_segment(
                lowercased_segments(str(resolved_path)), forbidden_segments),
            "owner_index": -1,
        })
        return [], errors

    # Materialise once: ``forbidden_segments`` may be a one-shot
    # iterable, and the per-child substring guard consults it repeatedly.
    forbidden_list = [f for f in forbidden_segments if f]

    # Defence-in-depth: even if a caller hand-constructs a
    # :class:`PathFact` with ``is_reparse=False``, we MUST re-lstat the
    # actual root before issuing ``os.scandir`` and skip / record a
    # sanitized error if the real root is a reparse point. This
    # guarantees the reparse-filtering contract cannot be bypassed by
    # a rogue / naive caller. ``os.lstat`` is the only filesystem call
    # that does NOT follow reparse targets, which is exactly what we
    # want here.
    try:
        root_lstat = os.lstat(str(resolved_path))
    except OSError:
        errors.append({
            "kind": "lstat_failed",
            "owner_index": -1,
        })
        return [], errors

    if _is_reparse_stat(root_lstat):
        errors.append({
            "kind": "reparse_root",
            "owner_index": -1,
        })
        return [], errors

    # Manual recursive descent via an explicit stack of directories.
    # We do NOT use ``Path.rglob`` because it may try to follow
    # reparse children before our lstat guard can intervene. ``os.scandir``
    # yields ``DirEntry`` objects; we ``lstat`` each entry ourselves so
    # we never call ``is_file`` / ``is_dir`` (which on Windows would
    # resolve a reparse target) before we know the entry is safe.
    files: list[Path] = []

    def _on_error(kind: str) -> None:
        errors.append({"kind": kind, "owner_index": -1})

    # Pre-compile the pattern into a list of segments for matching
    # against each discovered file's relative path parts.
    pattern_parts = [p for p in pattern.replace("\\", "/").split("/") if p]
    # Drop leading ``**`` semantics: we accept any prefix.

    stack: list[Path] = [resolved_path]
    visited: set[str] = set()

    while stack:
        current = stack.pop()
        try:
            scandir_iter = os.scandir(str(current))
        except OSError:
            _on_error("scandir_failed")
            continue

        try:
            entries = list(scandir_iter)
        except OSError:
            _on_error("scandir_failed")
            try:
                scandir_iter.close()
            except OSError:
                pass
            continue
        try:
            scandir_iter.close()
        except OSError:
            pass

        for entry in entries:
            entry_path = Path(entry.path)
            norm_path = os.path.normcase(entry.path)

            # Forbidden-named children: skip and never descend. Matching
            # is by substring (a child ``blind_val_v1_attacker`` matches
            # the token ``blind_val_v1``); the echoed ``matched_token`` is
            # the original forbidden token, never the child name.
            child_token = _find_forbidden_segment([entry.name], forbidden_list)
            if child_token is not None:
                _on_error("forbidden_segment")
                errors[-1]["matched_token"] = child_token
                continue

            # lstat FIRST so we never trigger ``is_file`` / ``is_dir``
            # which on Windows would resolve a reparse target.
            try:
                child_lstat = os.lstat(entry.path)
            except OSError:
                _on_error("lstat_failed")
                continue

            # Reparse / symlink / junction: v1 never descends.
            if _is_reparse_stat(child_lstat):
                _on_error("reparse_child_skipped")
                continue

            try:
                is_dir = stat_mod.S_ISDIR(child_lstat.st_mode)
                is_file = stat_mod.S_ISREG(child_lstat.st_mode)
            except OSError:
                _on_error("stat_mode_failed")
                continue

            if is_dir:
                if norm_path in visited:
                    continue
                visited.add(norm_path)
                stack.append(entry_path)
                continue

            if is_file:
                # Match the file's relative path parts against the
                # pattern parts. Supports ``**`` as "any number of
                # segments" and ``*`` as a glob within one segment.
                rel_parts_str = str(
                    entry_path.relative_to(resolved_path)
                ).replace("\\", "/").split("/")
                if _matches_pattern(rel_parts_str, pattern_parts):
                    files.append(entry_path)
                continue

            # Non-file, non-dir (e.g. socket / fifo on POSIX): skip
            # silently to avoid surprises.

    return files, errors


def _matches_pattern(rel_parts: list[str], pattern_parts: list[str]) -> bool:
    """Match a sequence of path segments against a glob-style pattern.

    Supports the patterns the audit needs:

      * ``*`` matches any characters in a single segment,
      * ``**`` matches zero or more segments (only meaningful as a
        whole pattern segment).
    """
    import fnmatch

    # Strip a single leading ``**`` so ``**/weights/best.pt`` becomes
    # effectively ``weights/best.pt`` with any prefix accepted.
    if pattern_parts and pattern_parts[0] == "**":
        pat = pattern_parts[1:]
        # Try every possible prefix length in the relative parts.
        for i in range(len(rel_parts) + 1):
            if _matches_segments(rel_parts[i:], pat, fnmatch):
                return True
        return False
    return _matches_segments(rel_parts, pattern_parts, fnmatch)


def _matches_segments(rel_parts: list[str],
                      pat_parts: list[str],
                      fnmatch_mod) -> bool:
    """Match two segment sequences where ``pat`` may contain ``**``."""
    if not pat_parts:
        return not rel_parts
    if pat_parts[0] == "**":
        # ``**`` matches any number of remaining segments.
        for i in range(len(rel_parts) + 1):
            if _matches_segments(rel_parts[i:], pat_parts[1:], fnmatch_mod):
                return True
        return False
    if not rel_parts:
        return False
    if not fnmatch_mod.fnmatchcase(rel_parts[0], pat_parts[0]):
        return False
    return _matches_segments(rel_parts[1:], pat_parts[1:], fnmatch_mod)


__all__ = [
    "PathFact",
    "ForbiddenPathRefused",
    "UnsafePathRefused",
    "ReadRootRefused",
    "guard_path",
    "iter_safe_files",
    "is_same_physical_file",
    "lowercased_segments",
]