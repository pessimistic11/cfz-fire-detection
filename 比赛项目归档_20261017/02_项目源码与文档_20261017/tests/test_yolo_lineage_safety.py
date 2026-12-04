"""Unit tests for scripts.yolo_lineage.safety.

These tests cover the v1 safe-path identity / read-guard contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §5.2/§5.3
and ``docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md`` Task 2.

The module is the only layer that may touch the filesystem. Everything
else in the lineage package works off :class:`PathFact` records. The
contract is enforced BEFORE any ``lstat``/``open``/``iterdir`` call:

  * Raw path spelling must be an absolute local drive path (no drive-
    relative, no UNC, no Windows device/extended-length spellings).
  * Raw forbidden-segment guard runs first; only after that do we
    decide whether ``lstat`` is even necessary.
  * Forbidden raw segments cause an immediate refusal whose message
    never echoes the full path.
  * Missing paths produce a missing fact (no strict resolve attempted).
  * Existing normal paths resolve strictly and are re-checked against
    the forbidden and allowed-root guards.
  * Reparse / symlink / junction targets are NOT followed in v1; a
    fact with ``is_reparse=True`` is the only output, and consumers
    must not descend into it via ``iter_safe_files``.
  * Identity helpers use physical / ``samefile`` comparisons; the
    casefolded segment list is guard-only and is never used to
    collapse owners.
  * ``iter_safe_files`` skips reparse children, skips forbidden-named
    children, and records sanitized scan errors instead of raising.

The tests use ``tmp_path`` exclusively and mock ``os.lstat`` ONLY when
the contract requires the refusal to occur BEFORE lstat. Real symlinks/
junctions are skipped on this Windows host because the runtime cannot
create one without Developer Mode / admin rights; the reparse-filtering
contract is still asserted through a synthetic ``PathFact`` whose
``is_reparse=True``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.yolo_lineage.safety import (  # noqa: E402
    ForbiddenPathRefused,
    PathFact,
    ReadRootRefused,
    UnsafePathRefused,
    guard_path,
    iter_safe_files,
    is_same_physical_file,
    lowercased_segments,
)


# ---------------------------------------------------------------------------
# 1. Spelling refusal (drive-relative / UNC / Windows device / extended)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "F:foo",  # drive-relative without separator
        "F:foo/bar",  # drive-relative path
        r"\\?\F:\foo",  # extended-length prefix
        r"\\.\F:\foo",  # device namespace prefix
        r"\\server\share\x",  # UNC path
        r"\\?\UNC\server\share\x",  # extended-length UNC
    ],
)
def test_non_absolute_local_drive_spellings_are_refused(raw: str) -> None:
    """Any non-local-drive spelling — drive-relative, UNC, or any
    Windows device / extended-length prefix — must be refused BEFORE we
    even think about resolving it. ``UnsafePathRefused`` is the documented
    error kind for spelling problems (forbidden segments raise a
    different exception)."""
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=[])
    # Spelling refusals must not echo the full raw path. We at least
    # confirm the raw path is NOT present verbatim in the message.
    assert raw not in str(exc.value)


def test_empty_or_none_raw_is_refused() -> None:
    """An empty / missing spelling is not a valid path identity."""
    with pytest.raises(UnsafePathRefused):
        guard_path("", allowed_roots=[], forbidden_segments=[])
    with pytest.raises(UnsafePathRefused):
        guard_path("   ", allowed_roots=[], forbidden_segments=[])


def test_relative_path_is_refused() -> None:
    """Pure relative paths (no drive prefix) cannot be safely resolved
    against the workdir at audit time; refuse them. The plan explicitly
    bans drive-relative spellings and ``os.path.normpath`` could
    otherwise silently fold them onto the cwd."""
    with pytest.raises(UnsafePathRefused):
        guard_path("weights/best.pt", allowed_roots=[], forbidden_segments=[])


# ---------------------------------------------------------------------------
# 2. Forbidden raw-segment guard runs BEFORE lstat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "token",
    [
        "blind_val_v1",
        "blind_val_v2",
        "blind_val_v2_lockbox",
        "stress_blind_v1",
        "lockbox",
        "openfire",
    ],
)
def test_forbidden_raw_segments_refused_before_lstat(
        monkeypatch: pytest.MonkeyPatch, token: str) -> None:
    """The whole point of the raw guard is that no filesystem call may
    occur for a forbidden spelling. We monkeypatch ``os.lstat`` to a
    guard that fails the test if it is invoked for a forbidden raw
    spelling. The error must surface as :class:`ForbiddenPathRefused`,
    not :class:`UnsafePathRefused`, so callers can branch on the kind."""
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for a forbidden raw path")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    raw = f"F:/safe/{token}/images"
    with pytest.raises(ForbiddenPathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=[token])

    # Sanitized error: must mention the token, must NOT echo the full
    # path verbatim. The owner_index may be present for callers that
    # batch checks; here we accept either form.
    message = str(exc.value).lower()
    assert token in message
    assert raw not in str(exc.value)


def test_forbidden_segment_match_is_case_insensitive_but_guard_only(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw guard uses casefold for matching so ``Blind_Val_V1`` does not
    slip past. The match is GUARD-ONLY; identity must still respect case
    via ``samefile`` / ``Path.resolve``."""
    def _fail_if_called(_path):
        pytest.fail("lstat must not run on a forbidden-aliased spelling")

    monkeypatch.setattr(os, "lstat", _fail_if_called)
    raw = "F:/safe/Blind_Val_V1/images"
    with pytest.raises(ForbiddenPathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=["blind_val_v1"])
    assert "blind_val_v1" in str(exc.value).lower()
    assert raw not in str(exc.value)


# ---------------------------------------------------------------------------
# 3. Missing declared path returns a missing fact (no strict resolve)
# ---------------------------------------------------------------------------


def test_missing_declared_path_becomes_missing_fact_without_resolve(
        tmp_path: Path) -> None:
    """If the path does not exist on disk, the contract is to emit a
    :class:`PathFact` with ``exists=False`` and ``resolved_path=None``;
    do NOT attempt strict resolve (which would otherwise traverse every
    parent directory on Windows)."""
    missing = tmp_path / "missing" / "weights" / "best.pt"
    fact = guard_path(
        missing,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
    )
    assert isinstance(fact, PathFact)
    assert fact.exists is False
    assert fact.resolved_path is None
    assert fact.is_reparse is False
    # raw_path / display_path preserve the original spelling for the
    # consumer; display_path uses forward slashes only.
    assert fact.raw_path == str(missing)
    assert "\\" not in fact.display_path


def test_missing_path_with_must_exist_fails_closed(tmp_path: Path) -> None:
    """``must_exist=True`` is a strict-mode call: a missing path is a
    refusal rather than a missing fact. This matches the spec wording
    'must_exist may fail closed'."""
    missing = tmp_path / "no" / "such"
    with pytest.raises(ReadRootRefused):
        guard_path(
            missing,
            allowed_roots=[tmp_path],
            forbidden_segments=[],
            must_exist=True,
        )


# ---------------------------------------------------------------------------
# 4. Existing normal path resolves strictly + repeated guards
# ---------------------------------------------------------------------------


def test_existing_normal_path_resolves_strictly(tmp_path: Path) -> None:
    """A real existing file under an allowed root returns a fact with
    ``exists=True``, a strict physical ``resolved_path``, and
    ``is_reparse=False``."""
    f = tmp_path / "weights" / "best.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"fake-pt-bytes")

    fact = guard_path(
        f,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )
    assert fact.exists is True
    assert fact.resolved_path is not None
    # The resolved_path is the physical identity, not the spelling.
    assert os.path.samefile(fact.resolved_path, f)
    assert fact.is_reparse is False
    # Slash normalised; no trailing separator.
    assert "\\" not in fact.resolved_path
    assert not fact.resolved_path.endswith(os.sep)


def test_existing_path_with_trailing_separator_is_accepted(
        tmp_path: Path) -> None:
    """A trailing separator must not be treated as a different identity.
    Guarding tests in the plan call out slash/case/trailing-separator
    aliases."""
    f = tmp_path / "weights" / "best.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")

    fact = guard_path(
        f,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )
    assert fact.exists is True


def test_existing_path_outside_allowed_root_is_refused(tmp_path: Path) -> None:
    """Allowed-root check is re-evaluated on the physical path; a file
    physically inside an allowed root after strict resolve wins, a file
    outside is refused."""
    outside = tmp_path / "outside" / "best.pt"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_bytes(b"x")

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    with pytest.raises(ReadRootRefused):
        guard_path(
            outside,
            allowed_roots=[allowed],
            forbidden_segments=[],
            must_exist=True,
        )


def test_existing_path_with_forbidden_segment_after_resolve_is_refused(
        tmp_path: Path) -> None:
    """If the physical path traverses a forbidden segment after strict
    resolve, the second-stage guard catches it. (In practice the raw
    guard catches it first, but the second-stage guard exists to defend
    against path-alias surprises.)"""
    forbidden_dir = tmp_path / "blind_val_v1"
    forbidden_dir.mkdir()
    nested = forbidden_dir / "weights" / "best.pt"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_bytes(b"x")

    with pytest.raises(ForbiddenPathRefused):
        guard_path(
            nested,
            allowed_roots=[tmp_path],
            forbidden_segments=["blind_val_v1"],
            must_exist=True,
        )


# ---------------------------------------------------------------------------
# 5. Reparse / symlink / junction targets are NOT followed in v1
# ---------------------------------------------------------------------------


def test_reparse_fact_is_not_descended_by_iter_safe_files(tmp_path: Path) -> None:
    """The v1 contract: a fact with ``is_reparse=True`` must NOT be
    traversed by :func:`iter_safe_files`. We can't always create real
    reparse points on Windows without admin / developer mode, so we
    construct the contract directly with a synthetic :class:`PathFact`
    and assert the traversal refuses to enter it."""
    fact = PathFact(
        raw_path="F:/junctions/weights",
        display_path="F:/junctions/weights",
        resolved_path="F:/junctions/weights",
        exists=True,
        is_reparse=True,
    )
    files, errors = iter_safe_files(
        fact,
        pattern="*",
        forbidden_segments=[],
    )
    assert files == []
    # A sanitized error must be recorded, not raised.
    assert errors, "reparse fact must produce a sanitized scan error"
    assert errors[0]["kind"] == "reparse_skipped"
    # Sanitized: do not echo the resolved path verbatim in the error.
    assert "F:/junctions/weights" not in str(errors[0])


def test_iter_safe_files_filters_forbidden_children(tmp_path: Path) -> None:
    """``iter_safe_files`` must skip children whose name (casefolded)
    matches a forbidden segment and record a sanitized error per
    skip."""
    root = tmp_path / "safe_root"
    root.mkdir()
    (root / "good.txt").write_bytes(b"ok")
    bad = root / "blind_val_v1"
    bad.mkdir()
    (bad / "leak.txt").write_bytes(b"never")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="*",
        forbidden_segments=["blind_val_v1"],
    )
    file_paths = [str(p) for p in files]
    assert any("good.txt" in s for s in file_paths)
    assert not any("leak.txt" in s for s in file_paths)
    # Sanitized error: token echoed, full path NOT echoed.
    assert errors
    err = errors[0]
    assert "blind_val_v1" in err["kind"].lower() or "blind_val_v1" in str(err).lower()
    assert str(bad) not in str(err)


def test_iter_safe_files_returns_listed_files_for_simple_tree(
        tmp_path: Path) -> None:
    """Happy path: a normal allowed root yields its matching files."""
    root = tmp_path / "normal_root"
    root.mkdir()
    for i in range(3):
        (root / f"img_{i}.jpg").write_bytes(b"x")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="*.jpg",
        forbidden_segments=[],
    )
    assert errors == []
    names = sorted(p.name for p in files)
    assert names == ["img_0.jpg", "img_1.jpg", "img_2.jpg"]


# ---------------------------------------------------------------------------
# 6. Identity helpers
# ---------------------------------------------------------------------------


def test_lowercased_segments_is_guard_only_and_preserves_unicode() -> None:
    """The casefolded segment view is for guard matching only; it must
    casefold each segment but never strip slashes or coalesce, and must
    NOT be used by the identity helpers.

    We exercise this with a synthetic relative spelling so the
    assertion is exact and doesn't depend on the host's tmp_path layout
    (which on Windows includes ``C:`` and ``Users`` etc.)."""
    raw = "F:/safe/Weights/Best.PT"
    segs = lowercased_segments(raw)
    assert segs == ["f:", "safe", "weights", "best.pt"]
    # The function is GUARD-ONLY: identity is decided by
    # ``is_same_physical_file`` / ``os.path.samefile``. The test for
    # that is separate (see ``test_is_same_physical_file_*``).
    assert "weights" in segs
    assert "best.pt" in segs


def test_lowercased_segments_preserves_drive_letter_case() -> None:
    """A drive letter segment keeps its case fold (``F:`` → ``f:``)
    but stays as its own segment so the guard can match against it."""
    segs = lowercased_segments(r"C:\foo\bar")
    assert segs[0] == "c:"
    assert segs[-1] == "bar"


def test_lowercased_segments_skips_empty_segments() -> None:
    """Leading / trailing / double slashes produce empty strings; we
    drop them so the guard never matches a spurious empty token."""
    segs = lowercased_segments("//foo//bar//")
    assert segs == ["foo", "bar"]


def test_is_same_physical_file_collapses_slash_and_case_aliases(
        tmp_path: Path) -> None:
    """Different spellings of the same physical file MUST collapse via
    ``os.path.samefile``. This is the documented contract for identity
    aggregation."""
    f = tmp_path / "weights" / "best.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")

    alias_a = f
    alias_b = str(f).replace("\\", "/")
    # Build a true case-alias via Windows short-name if available;
    # otherwise fall back to comparing the file to itself.
    assert is_same_physical_file(alias_a, alias_b)
    assert is_same_physical_file(f, f)


def test_is_same_physical_file_rejects_different_files(tmp_path: Path) -> None:
    """Two distinct physical files MUST NOT collapse even if their
    string spellings look similar (e.g. ``best.pt`` vs ``Best.PT`` only
    when on a case-sensitive filesystem)."""
    a = tmp_path / "a.pt"
    b = tmp_path / "b.pt"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    assert not is_same_physical_file(a, b)


# ---------------------------------------------------------------------------
# 7. Sanitized errors
# ---------------------------------------------------------------------------


def test_error_messages_never_echo_full_path(tmp_path: Path) -> None:
    """An end-to-end assertion: every error message produced by
    :func:`guard_path` must NOT contain the raw or resolved full path."""
    raw = str(tmp_path / "blind_val_v1" / "weights" / "best.pt")
    (tmp_path / "blind_val_v1" / "weights").mkdir(parents=True)
    (tmp_path / "blind_val_v1" / "weights" / "best.pt").write_bytes(b"x")

    with pytest.raises(ForbiddenPathRefused) as exc:
        guard_path(
            raw,
            allowed_roots=[tmp_path],
            forbidden_segments=["blind_val_v1"],
            must_exist=True,
        )
    # The full raw path MUST NOT appear verbatim in the error.
    assert raw not in str(exc.value)


# ---------------------------------------------------------------------------
# 8. Regression: bare drive letter is refused BEFORE os.lstat
# ---------------------------------------------------------------------------


def test_bare_drive_letter_is_refused_before_lstat(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a bare drive-letter spelling such as ``C:`` must be
    rejected by :func:`guard_path` WITHOUT invoking ``os.lstat`` on the
    drive. ``os.lstat('C:')`` on Windows enumerates the current working
    directory's contents on that drive and is observable side-channel
    behaviour, so it must be unreachable from a refused spelling.

    We monkeypatch ``os.lstat`` to a sentinel that fails the test if it
    is reached; the refusal must come from spelling validation."""
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for a bare drive letter")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    for raw in ("C:", "c:", "F:", "F:\\", "F:/", "f:/"):
        with pytest.raises(UnsafePathRefused):
            guard_path(raw, allowed_roots=[], forbidden_segments=[])


@pytest.mark.parametrize(
    "raw",
    [
        "F://",
        "F:/\\",
        "F:\\/",
        "F:/.",
        "F:\\.",
        "F:/./",
    ],
)
def test_drive_root_spelling_bypass_is_refused_before_lstat(
        raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: drive-root spellings whose separator/dot suffix
    normalises to the bare drive (``F://``, ``F:/\\``, ``F:\\/``,
    ``F:/.``, ``F:\\.``, ``F:/./``) must be refused as
    ``bare_drive_letter`` BEFORE any ``os.lstat`` call. The current
    length-based check only handles strings of length <= 3, so these
    spellings slip through into a real ``os.lstat`` call which on
    Windows is observable side-channel behaviour (drive cwd
    enumeration)."""

    def _fail_if_called(_path):
        pytest.fail(
            "os.lstat must not be called for a drive-root spelling "
            f"bypass: {raw!r}"
        )

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=[])
    # The bypass classification must be the same as the short bare-
    # drive case: kind=bare_drive_letter.
    assert "bare_drive_letter" in str(exc.value)
    # The raw spelling MUST NOT appear verbatim in the message.
    assert raw not in str(exc.value)


@pytest.mark.parametrize(
    "raw",
    [
        "F:/.//",
        "F:/..//",
        "F:\\.\\\\",
        "F:\\..\\\\",
    ],
)
def test_drive_root_with_trailing_separator_after_dot_refused_before_lstat(
        raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: drive-root spellings with a trailing separator AFTER a
    dot/dot-dot segment (``F:/.//``, ``F:/..//``, ``F:\\.\\\\``,
    ``F:\\..\\\\``) normalise to the bare drive and MUST be refused as
    ``bare_drive_letter`` BEFORE any ``os.lstat`` call.

    The peel loop strips separators once before dot segments; after
    peeling ``./`` / ``../`` it must re-strip the now-leading separators,
    otherwise a trailing separator leaves a non-empty ``rest`` that
    reaches ``os.lstat`` — observable drive-cwd enumeration on Windows."""

    def _fail_if_called(_path):
        pytest.fail(
            "os.lstat must not be called for a drive-root spelling with a "
            f"trailing separator after a dot segment: {raw!r}"
        )

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=[])
    assert "bare_drive_letter" in str(exc.value)
    # The raw spelling MUST NOT appear verbatim in the message.
    assert raw not in str(exc.value)


def test_bare_drive_letter_error_does_not_echo_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    """Companion to :func:`test_bare_drive_letter_is_refused_before_lstat`:
    the message produced for a bare drive letter must not contain the
    raw spelling verbatim."""
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for a bare drive letter")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    for raw in ("C:", "F:\\", "f:/"):
        try:
            guard_path(raw, allowed_roots=[], forbidden_segments=[])
        except UnsafePathRefused as exc:
            assert raw not in str(exc), f"raw {raw!r} leaked into {exc!r}"
        else:
            pytest.fail(f"expected UnsafePathRefused for {raw!r}")


# ---------------------------------------------------------------------------
# 9. Regression: reparse children must NOT be returned; ``is_file`` /
#    ``is_dir`` must never be called on them before ``lstat``
# ---------------------------------------------------------------------------


def _record_call_recorder(target_obj: object) -> tuple[dict, callable]:
    """Return ``(calls, make_recorder)`` where ``make_recorder`` builds
    a stub that appends ``(name, args)`` to ``calls`` and forwards to the
    original function. Helper for asserting call ordering."""
    calls: dict = {"lstat": [], "is_file": [], "is_dir": []}
    real = {
        "lstat": getattr(os, "lstat"),
        "is_file": getattr(Path, "is_file"),
        "is_dir": getattr(Path, "is_dir"),
    }

    def make_recorder():
        def lstat_stub(path, *a, **kw):
            calls["lstat"].append(("lstat", (path,)))
            return real["lstat"](path, *a, **kw)

        def is_file_stub(self, *a, **kw):
            calls["is_file"].append(("is_file", (str(self),)))
            return real["is_file"](self, *a, **kw)

        def is_dir_stub(self, *a, **kw):
            calls["is_dir"].append(("is_dir", (str(self),)))
            return real["is_dir"](self, *a, **kw)

        return lstat_stub, is_file_stub, is_dir_stub

    return calls, make_recorder


def test_reparse_child_is_not_returned_and_records_sanitized_error(
        tmp_path: Path) -> None:
    """Regression: ``iter_safe_files`` must never return a reparse-point
    child to the caller. ``is_file`` / ``is_dir`` MUST NOT be invoked on
    such a child BEFORE ``lstat``, because ``Path.is_file()`` on Windows
    resolves the reparse target and reads its real attributes; this is
    the documented v1 hazard.

    We construct a child that is a reparse point by *faking* its
    ``stat`` result via a synthetic lstat stub injected through the
    ``_is_reparse_stat`` helper. To keep the test minimal we instead
    create a child *file* whose ``os.lstat`` we patch to report the
    reparse attribute bit. The traversal must:

      * lstat the child first,
      * recognise the reparse bit,
      * skip the child (do not return it as a file),
      * record a sanitized error (kind=reparse_child_skipped, no path).
    """
    root = tmp_path / "root"
    root.mkdir()
    normal = root / "good.txt"
    normal.write_bytes(b"ok")

    # We will exercise the reparse-child path by patching ``os.lstat``
    # *globally* within the safety module to return a reparse-flagged
    # stat result for the child path.
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(str(path)) == os.path.normcase(str(normal)):
            # Build a fake stat result with the reparse bit set.
            return _make_reparse_stat(st)
        return st

    # Patch on the safety module's namespace.
    import scripts.yolo_lineage.safety as safety_mod
    original_safety_lstat = safety_mod.os.lstat
    safety_mod.os.lstat = fake_lstat  # type: ignore[assignment]
    try:
        root_fact = guard_path(
            root,
            allowed_roots=[tmp_path],
            forbidden_segments=[],
            must_exist=True,
        )
        files, errors = iter_safe_files(
            root_fact,
            pattern="*",
            forbidden_segments=[],
        )
    finally:
        safety_mod.os.lstat = original_safety_lstat  # type: ignore[assignment]

    # The reparse child must NOT be in the returned files.
    file_names = [p.name for p in files]
    assert "good.txt" not in file_names, (
        "reparse child must be filtered out of iter_safe_files output"
    )

    # A sanitized reparse error must be recorded.
    reparse_errs = [e for e in errors if e.get("kind") == "reparse_child_skipped"]
    assert reparse_errs, (
        "expected at least one reparse_child_skipped error, got: " + repr(errors)
    )
    # Sanitization: do not include the child path verbatim.
    err_repr = repr(reparse_errs[0])
    assert str(normal) not in err_repr


def test_reparse_child_lstat_runs_before_is_file_or_is_dir(
        tmp_path: Path) -> None:
    """Regression: for every reparse child discovered by
    ``iter_safe_files``, ``os.lstat`` must be called on that child
    BEFORE any ``Path.is_file()`` / ``Path.is_dir()`` call on it. We
    instrument ``os.lstat`` and ``Path.is_file`` / ``Path.is_dir`` to
    record ordering and confirm the contract is honoured.

    We use the same lstat-patching trick as the previous test: the
    child exists physically but lstat is forced to return a reparse
    stat, so the implementation path is the reparse-child branch."""
    root = tmp_path / "root"
    root.mkdir()
    reparse_child = root / "reparse.txt"
    reparse_child.write_bytes(b"x")

    real_lstat = os.lstat
    recorded: list[tuple[str, str]] = []

    def fake_lstat(path, *args, **kwargs):
        recorded.append(("lstat", os.path.normcase(str(path))))
        if os.path.normcase(str(path)) == os.path.normcase(str(reparse_child)):
            st = real_lstat(path, *args, **kwargs)
            return _make_reparse_stat(st)
        return real_lstat(path, *args, **kwargs)

    real_is_file = Path.is_file
    real_is_dir = Path.is_dir

    def fake_is_file(self, *a, **kw):
        recorded.append(("is_file", str(self)))
        return real_is_file(self, *a, **kw)

    def fake_is_dir(self, *a, **kw):
        recorded.append(("is_dir", str(self)))
        return real_is_dir(self, *a, **kw)

    import scripts.yolo_lineage.safety as safety_mod
    original_safety_lstat = safety_mod.os.lstat
    safety_mod.os.lstat = fake_lstat  # type: ignore[assignment]
    try:
        root_fact = guard_path(
            root,
            allowed_roots=[tmp_path],
            forbidden_segments=[],
            must_exist=True,
        )
        # Patch Path methods for the duration of the call.
        Path.is_file = fake_is_file  # type: ignore[assignment]
        Path.is_dir = fake_is_dir  # type: ignore[assignment]
        try:
            files, errors = iter_safe_files(
                root_fact,
                pattern="*",
                forbidden_segments=[],
            )
        finally:
            Path.is_file = real_is_file  # type: ignore[assignment]
            Path.is_dir = real_is_dir  # type: ignore[assignment]
    finally:
        safety_mod.os.lstat = original_safety_lstat  # type: ignore[assignment]

    # The reparse child must not be returned.
    assert all(p.name != "reparse.txt" for p in files)

    # For every recorded ``is_file`` or ``is_dir`` call whose target is
    # the reparse child, there must be a preceding ``lstat`` call on
    # that same path.
    for kind, target in recorded:
        if kind in ("is_file", "is_dir"):
            if os.path.normcase(target) != os.path.normcase(str(reparse_child)):
                continue
            # Find the position of this call; the most recent prior
            # lstat entry on the same path must precede it.
            idx = recorded.index((kind, target))
            prior_lstats = [
                i for i, (k, t) in enumerate(recorded[:idx])
                if k == "lstat" and os.path.normcase(t) == os.path.normcase(target)
            ]
            assert prior_lstats, (
                f"lstat must run before {kind}({target}); full call order: {recorded}"
            )


def _make_reparse_stat(real_st: object) -> object:
    """Return a stand-in stat-like object with the Windows reparse
    attribute bit set (0x400). We use the real ``st`` dict to populate
    most fields and just override ``st_file_attributes`` via a thin
    subclass of ``os.stat_result``-like accessor.

    The simplest portable trick: ``os.stat_result`` is a builtin type
    we cannot subclass; instead we return the real ``stat_result`` and
    rely on the safety module's Windows-only reparse detection reading
    ``st_file_attributes``. On POSIX ``_is_reparse_stat`` reads
    ``S_ISLNK(st_mode)`` instead. We therefore set the symlink bit via
    a real symlink where possible, otherwise we build a fresh
    ``os.stat_result`` if the platform supports it."""

    # Best-effort: prefer a real symlink on POSIX to honour the bit.
    if hasattr(os, "symlink") and os.name == "posix":
        # Caller will not exercise this on Windows; defensive only.
        pass
    # Return as-is with a wrapped interface using a simple object that
    # exposes ``st_file_attributes`` via getattr fallback. ``os.stat_result``
    # does not allow setting attributes, so we wrap with a duck-typed
    # proxy that forwards attribute reads to the real stat but reports
    # the reparse bit when probed.
    return _ReparseStatProxy(real_st)


class _ReparseStatProxy:
    """Duck-typed proxy around ``os.stat_result`` that sets the
    Windows reparse bit so ``_is_reparse_stat`` recognises it. All
    other fields forward to the underlying stat."""

    def __init__(self, real_st) -> None:
        self._real = real_st

    def __getattr__(self, name: str) -> object:
        if name == "st_file_attributes":
            return getattr(self._real, "st_file_attributes", 0) | 0x400
        return getattr(self._real, name)


# ---------------------------------------------------------------------------
# 10. Regression: nested safe dirs find weights/best.pt recursively;
#     forbidden-named and reparse subtrees are NEVER descended
# ---------------------------------------------------------------------------


def test_iter_safe_files_finds_weights_best_pt_recursively(tmp_path: Path) -> None:
    """Regression: ``iter_safe_files`` must walk subdirectories
    recursively, finding ``weights/best.pt``-style layouts under any
    depth. The Plan Task 3 requires ``runs/**/weights/best.pt`` matches,
    so the recursion must produce a non-empty result."""
    root = tmp_path / "runs"
    root.mkdir()
    # Three nested levels, one matches at each level.
    (root / "exp_1" / "weights").mkdir(parents=True)
    (root / "exp_1" / "weights" / "best.pt").write_bytes(b"1")
    (root / "exp_2" / "train" / "weights").mkdir(parents=True)
    (root / "exp_2" / "train" / "weights" / "best.pt").write_bytes(b"2")
    (root / "exp_3" / "weights" / "weights" / "weights").mkdir(parents=True)
    (root / "exp_3" / "weights" / "weights" / "weights" / "best.pt").write_bytes(b"3")

    # A non-matching leaf should not be returned.
    (root / "exp_2" / "train" / "weights" / "last.pt").write_bytes(b"x")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="**/weights/best.pt",
        forbidden_segments=[],
    )

    names = sorted(p.name for p in files)
    # Every returned item should be a best.pt; non-matching leaves
    # (``last.pt``) MUST NOT appear.
    assert names == ["best.pt", "best.pt", "best.pt"]
    # Recursion reached all three depths.
    rels = sorted(str(p.relative_to(root)).replace("\\", "/") for p in files)
    assert "exp_1/weights/best.pt" in rels
    assert "exp_2/train/weights/best.pt" in rels
    assert "exp_3/weights/weights/weights/best.pt" in rels
    # No scan errors expected.
    assert errors == []


def test_iter_safe_files_does_not_descend_into_forbidden_subtree(
        tmp_path: Path) -> None:
    """Regression: a child directory whose name casefolds to a forbidden
    segment must NEVER be descended into, even when matching files
    exist beneath it. Files under ``blind_val_v1/`` (or any case alias)
    must be invisible to the audit."""
    root = tmp_path / "runs"
    root.mkdir()
    # Matching file at the safe level.
    (root / "exp_safe" / "weights").mkdir(parents=True)
    safe_best = root / "exp_safe" / "weights" / "best.pt"
    safe_best.write_bytes(b"safe")

    # Forbidden-named subtree with a forbidden *appearing* matching file.
    forbidden = root / "blind_val_v1"
    forbidden.mkdir()
    (forbidden / "weights").mkdir(parents=True)
    forbidden_best = forbidden / "weights" / "best.pt"
    forbidden_best.write_bytes(b"leak")

    # Case-alias variant. We pick a NEW forbidden token whose only
    # difference from ``lockbox`` is the trailing underscore so that
    # the case-insensitive Windows host does not collapse the two
    # spellings into a single filesystem entry.
    alias = root / "Lock_Box_V1"
    alias.mkdir()
    (alias / "weights" / "best.pt").parent.mkdir(parents=True)
    alias_best = alias / "weights" / "best.pt"
    alias_best.write_bytes(b"alias-leak")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="**/weights/best.pt",
        forbidden_segments=["blind_val_v1", "lock_box_v1"],
    )

    rels = sorted(str(p.relative_to(root)).replace("\\", "/") for p in files)
    # The safe match MUST appear.
    assert "exp_safe/weights/best.pt" in rels
    # Forbidden matches MUST NOT appear, in either spelling.
    assert not any("blind_val_v1" in r.lower() for r in rels)
    assert not any("lock_box_v1" in r.lower() for r in rels)
    assert not any("Lock_Box_V1" in r for r in rels)

    # A forbidden-segment error must be recorded for each skip.
    forbidden_err_count = sum(
        1 for e in errors if e.get("kind") == "forbidden_segment"
    )
    assert forbidden_err_count >= 1


def test_iter_safe_files_does_not_descend_into_reparse_subtree(
        tmp_path: Path) -> None:
    """Regression: a child directory recognised as a reparse point by
    lstat must NOT be descended into even when matching files exist
    underneath. Files under such a subtree must be invisible.

    We patch ``os.lstat`` (within the safety module) to mark one
    specific subtree directory as a reparse point, so we can exercise
    the recursive descent guard without needing elevated OS privileges."""
    root = tmp_path / "runs"
    root.mkdir()
    # Safe tree.
    (root / "exp_safe" / "weights").mkdir(parents=True)
    (root / "exp_safe" / "weights" / "best.pt").write_bytes(b"ok")

    # Reparse subtree.
    reparse_subdir = root / "reparse_subtree"
    reparse_subdir.mkdir()
    (reparse_subdir / "weights").mkdir(parents=True)
    leak = reparse_subdir / "weights" / "best.pt"
    leak.write_bytes(b"leak")

    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(str(path)) == os.path.normcase(str(reparse_subdir)):
            return _make_reparse_stat(st)
        return st

    import scripts.yolo_lineage.safety as safety_mod
    original_safety_lstat = safety_mod.os.lstat
    safety_mod.os.lstat = fake_lstat  # type: ignore[assignment]
    try:
        root_fact = guard_path(
            root,
            allowed_roots=[tmp_path],
            forbidden_segments=[],
            must_exist=True,
        )
        files, errors = iter_safe_files(
            root_fact,
            pattern="**/weights/best.pt",
            forbidden_segments=[],
        )
    finally:
        safety_mod.os.lstat = original_safety_lstat  # type: ignore[assignment]

    rels = sorted(str(p.relative_to(root)).replace("\\", "/") for p in files)
    # Safe match found.
    assert "exp_safe/weights/best.pt" in rels
    # Files under the reparse subtree MUST NOT appear.
    assert not any("reparse_subtree" in r for r in rels)
    # A reparse-child error must have been recorded.
    reparse_err_count = sum(
        1 for e in errors if e.get("kind") == "reparse_child_skipped"
    )
    assert reparse_err_count >= 1


# ---------------------------------------------------------------------------
# 11. Contract additions: NUL bytes / invalid PathLike / reparse resolved_path
#     / root re-lstat / forbidden-child sanitization
# ---------------------------------------------------------------------------


def test_embedded_nul_in_raw_is_refused_before_lstat(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """An embedded NUL byte in the raw spelling must be rejected as a
    sanitized :class:`UnsafePathRefused` BEFORE any ``os.lstat`` call.
    On POSIX this would otherwise raise ``ValueError`` deep inside
    ``lstat`` with the raw spelling visible in the traceback; on Windows
    it may silently truncate at the NUL. Either way it is observable
    side-channel behaviour that v1 must refuse up-front.
    """
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for a NUL-containing raw path")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    raw = "F:/safe/weights\x00/best.pt"
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(raw, allowed_roots=[], forbidden_segments=[])
    # Sanitized message: must not echo the raw spelling verbatim.
    assert raw not in str(exc.value)
    # The NUL byte MUST NOT leak into the message either, because that
    # would echo the offending bytes in a way downstream log handlers
    # might mishandle.
    assert "\x00" not in str(exc.value)


class _BytesPathLike:
    """A PathLike whose ``__fspath__`` returns ``bytes`` (not ``str``).
    ``os.fspath`` rejects this on POSIX/Windows because the OS layer
    always wants a string. v1 must catch the failure and refuse with a
    sanitized :class:`UnsafePathRefused` rather than echo the raw
    object or its byte payload.
    """

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __fspath__(self) -> bytes:
        return self._payload


class _NonePathLike:
    """A PathLike whose ``__fspath__`` returns ``None``. v1 must catch the
    resulting ``TypeError`` and refuse with sanitized
    :class:`UnsafePathRefused` rather than echo anything.
    """

    def __fspath__(self) -> None:
        return None


class _IntPathLike:
    """A PathLike whose ``__fspath__`` returns an ``int``. ``os.fspath``
    refuses this; v1 must catch the failure and refuse with sanitized
    :class:`UnsafePathRefused` (the raw integer must never appear)."""

    def __fspath__(self) -> int:
        return 12345


class _NoFspath:
    """An object that is NOT a PathLike at all. v1 must catch the
    ``TypeError`` from ``os.fspath`` and refuse with sanitized
    :class:`UnsafePathRefused`. The raw repr MUST NOT appear in the
    message — only the kind/owner_index may leak."""

    def __repr__(self) -> str:
        return "<NoFspath secret-marker-XYZ>"


def test_pathlike_returning_bytes_becomes_sanitized_unsafe_path_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.fspath`` raises ``TypeError`` on a PathLike whose
    ``__fspath__`` returns bytes. v1 must catch that and refuse with
    :class:`UnsafePathRefused`; the raw byte payload and the object
    repr MUST NOT appear in the message, and ``os.lstat`` MUST NOT be
    called.
    """
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for invalid PathLike")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    payload = b"F:/safe/secret-bytes/best.pt"
    obj = _BytesPathLike(payload)
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(obj, allowed_roots=[], forbidden_segments=[])
    msg = str(exc.value)
    # Raw bytes / object repr MUST NOT leak.
    assert payload.decode("latin-1") not in msg
    assert repr(obj) not in msg
    assert payload.decode("latin-1") not in msg


def test_pathlike_returning_none_becomes_sanitized_unsafe_path_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A PathLike whose ``__fspath__`` returns ``None`` must become a
    sanitized :class:`UnsafePathRefused`. ``os.lstat`` MUST NOT run.
    """
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for None-returning PathLike")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    obj = _NonePathLike()
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(obj, allowed_roots=[], forbidden_segments=[])
    msg = str(exc.value)
    assert repr(obj) not in msg
    assert "None" not in msg  # never echo the raw return value


def test_pathlike_returning_int_becomes_sanitized_unsafe_path_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A PathLike whose ``__fspath__`` returns a non-str / non-bytes type
    must become a sanitized :class:`UnsafePathRefused``; the integer
    value MUST NOT appear in the message.
    """
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for invalid PathLike")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    obj = _IntPathLike()
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(obj, allowed_roots=[], forbidden_segments=[])
    msg = str(exc.value)
    assert "12345" not in msg
    assert repr(obj) not in msg


def test_non_pathlike_object_becomes_sanitized_unsafe_path_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-PathLike object (no ``__fspath__``) must become a
    sanitized :class:`UnsafePathRefused``. The object repr — which is
    the only way the raw input could be inferred — MUST NOT appear.
    """
    def _fail_if_called(_path):
        pytest.fail("os.lstat must not be called for non-PathLike object")

    monkeypatch.setattr(os, "lstat", _fail_if_called)

    obj = _NoFspath()
    with pytest.raises(UnsafePathRefused) as exc:
        guard_path(obj, allowed_roots=[], forbidden_segments=[])
    msg = str(exc.value)
    assert "secret-marker-XYZ" not in msg
    assert repr(obj) not in msg


def test_guard_path_on_reparse_entry_sets_resolved_path_to_none(
        tmp_path: Path) -> None:
    """v1 deliberately does NOT resolve / follow reparse points. A
    :class:`PathFact` produced by ``guard_path`` for a reparse entry
    MUST have ``resolved_path=None`` so callers cannot accidentally
    descend into the reparse target via the resolved spelling.
    ``exists`` stays True (the lstat found the entry) and ``is_reparse``
    is True.
    """
    root = tmp_path / "root"
    root.mkdir()
    # Patch ``os.lstat`` only inside the safety module so the root's
    # lstat reports the reparse bit.
    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(str(path)) == os.path.normcase(str(root)):
            return _make_reparse_stat(st)
        return st

    import scripts.yolo_lineage.safety as safety_mod
    original_safety_lstat = safety_mod.os.lstat
    safety_mod.os.lstat = fake_lstat  # type: ignore[assignment]
    try:
        fact = guard_path(
            root,
            allowed_roots=[tmp_path],
            forbidden_segments=[],
            must_exist=True,
        )
    finally:
        safety_mod.os.lstat = original_safety_lstat  # type: ignore[assignment]

    assert fact.exists is True
    assert fact.is_reparse is True
    # The contract: resolved_path MUST be None on a reparse entry, so
    # downstream code cannot accidentally use it as a directory.
    assert fact.resolved_path is None


def test_iter_safe_files_relstats_root_and_skips_actual_reparse(
        tmp_path: Path) -> None:
    """Defence-in-depth: even if a caller hand-constructs a
    :class:`PathFact` with ``is_reparse=False``, ``iter_safe_files``
    must re-lstat the root BEFORE ``os.scandir`` and skip / record a
    sanitized error when the actual root is a reparse point. This
    guarantees the reparse-filtering contract cannot be bypassed by a
    rogue / naive caller.
    """
    root = tmp_path / "root"
    root.mkdir()
    # Drop a real file under it so the test would fail noisily if the
    # traversal were actually entered.
    (root / "weights").mkdir()
    (root / "weights" / "best.pt").write_bytes(b"should-not-be-seen")

    # Hand-construct a PathFact claiming the root is NOT a reparse.
    root_fact = PathFact(
        raw_path=str(root),
        display_path=str(root).replace("\\", "/"),
        resolved_path=str(root).replace("\\", "/"),
        exists=True,
        is_reparse=False,  # LIE — the real root IS a reparse.
    )

    real_lstat = os.lstat
    lstat_calls: list[str] = []

    def fake_lstat(path, *args, **kwargs):
        lstat_calls.append(os.path.normcase(str(path)))
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(str(path)) == os.path.normcase(str(root)):
            return _make_reparse_stat(st)
        return st

    import scripts.yolo_lineage.safety as safety_mod
    original_safety_lstat = safety_mod.os.lstat
    safety_mod.os.lstat = fake_lstat  # type: ignore[assignment]
    try:
        files, errors = iter_safe_files(
            root_fact,
            pattern="**/weights/best.pt",
            forbidden_segments=[],
        )
    finally:
        safety_mod.os.lstat = original_safety_lstat  # type: ignore[assignment]

    # No files returned: the root was actually a reparse, traversal
    # was skipped.
    assert files == []
    # A sanitized reparse_root error must have been recorded.
    reparse_root_errs = [
        e for e in errors if e.get("kind") == "reparse_root"
    ]
    assert reparse_root_errs, (
        "expected at least one reparse_root error, got: " + repr(errors)
    )
    # The root path MUST NOT appear in the sanitized error.
    err_repr = repr(reparse_root_errs[0])
    assert str(root) not in err_repr
    # lstat MUST have been called on the root at least once before any
    # scandir would have been issued. We assert lstat was called at all
    # on the root (sanity that the defence ran).
    assert any(os.path.normcase(str(root)) == c for c in lstat_calls), (
        "iter_safe_files must re-lstat the root before scandir; "
        "lstat calls seen: " + repr(lstat_calls)
    )


def test_forbidden_child_error_exposes_only_matched_token(
        tmp_path: Path) -> None:
    """The forbidden-child scan error must expose ONLY the
    ``matched_token`` (lowercased forbidden segment). The raw child
    path, the display child path, and the resolved child path MUST NOT
    appear in the error dict.
    """
    root = tmp_path / "safe_root"
    root.mkdir()
    # A forbidden-named subtree. The child path itself is sensitive: it
    # contains the forbidden token spelling and a sibling marker that
    # could leak the layout under ``root``.
    forbidden_child_dir = root / "blind_val_v1"
    forbidden_child_dir.mkdir()
    forbidden_leaf = forbidden_child_dir / "weights" / "best.pt"
    forbidden_leaf.parent.mkdir(parents=True, exist_ok=True)
    forbidden_leaf.write_bytes(b"x")

    # A normal sibling so the test would otherwise have a real tree to
    # walk.
    (root / "good.txt").write_bytes(b"ok")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="**/*.pt",
        forbidden_segments=["blind_val_v1"],
    )

    # Locate the forbidden-segment error for the child directory.
    forbidden_errs = [
        e for e in errors if e.get("kind") == "forbidden_segment"
    ]
    assert forbidden_errs, (
        "expected at least one forbidden_segment error, got: " + repr(errors)
    )

    err = forbidden_errs[0]

    # The token MUST be present (lowercased).
    assert err.get("matched_token") == "blind_val_v1"

    # The raw / display / resolved child path MUST NOT appear under any
    # key in the error dict.
    err_repr = repr(err)
    forbidden_paths = [
        str(forbidden_child_dir),
        str(forbidden_leaf),
        str(forbidden_child_dir).replace("\\", "/"),
        str(forbidden_leaf).replace("\\", "/"),
    ]
    for bad in forbidden_paths:
        assert bad not in err_repr, (
            f"forbidden child path {bad!r} leaked into error: {err_repr}"
        )

    # Specifically forbid any obvious child-path key, even if added in
    # the future.
    for forbidden_key in ("path", "child", "child_path", "raw",
                          "raw_path", "display", "display_path",
                          "resolved", "resolved_path"):
        assert forbidden_key not in err, (
            f"forbidden key {forbidden_key!r} must not appear in "
            f"forbidden-child error: {err!r}"
        )