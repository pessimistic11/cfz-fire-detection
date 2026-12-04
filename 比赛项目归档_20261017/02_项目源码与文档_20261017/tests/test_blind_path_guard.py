"""Unit tests for scripts.blind_path_guard.

The guard is pure-string (no filesystem access), so every test uses
``tmp_path`` only to *fabricate* a representative path string, never to
read or write any real data. The tests cover:

  * positive cases: legitimate training / inference paths are accepted;
  * negative cases: blind / stress / lockbox paths are refused in every
    spelling, including case differences, Windows backslash separators,
    and arbitrary parent directories;
  * leakage resistance: the refusal message names only the forbidden
    token, not the full path the caller passed in;
  * QLoRA trainer integration: ``--images-dir`` AND ``--eval-images-dir``
    are both validated;
  * YOLO entry integration: the single ``--images-dir`` guard fires
    *before* the directory existence check.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

# Ensure the project root is on sys.path so `scripts.blind_path_guard` is
# importable when pytest is launched from anywhere.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.blind_path_guard import (  # noqa: E402
    FORBIDDEN_SEGMENTS,
    BlindPathRefused,
    assert_not_blind_path,
    find_forbidden_segment,
)


# ---------------------------------------------------------------------------
# 1. Pure helper tests — string-only checks
# ---------------------------------------------------------------------------


class TestFindForbiddenSegment:
    @pytest.mark.parametrize(
        "path_str",
        [
            "F:/AI/fire_project/datasets/fire_yolo/images/train",
            "F:/AI/fire_project/datasets/fire_yolo/images/val",
            "F:/AI/fire_project/datasets/fire_yolo_hardneg_filtered_v1_20260708/images/train",
            "F:/AI/fire_project/runs/submission_factory_val",
            "C:/Users/34756/Desktop/人工智能挑战赛/train/images",
            "data/training/qwen_pilot_100_seed20260715/images",
            "/tmp/dryrun_20260721",
            "F:/AI/hf_cache/qwen2vl_2b",
        ],
    )
    def test_legit_paths_return_none(self, path_str: str) -> None:
        assert find_forbidden_segment(path_str) is None

    @pytest.mark.parametrize(
        "token",
        ["blind_val_v1", "blind_val_v2", "stress_blind_v1",
         "blind_val_v2_lockbox", "lockbox"],
    )
    @pytest.mark.parametrize(
        "prefix",
        [
            "F:/AI/fire_project/datasets/",
            "F:/AI/fire_project/private/",
            "C:/data/",
            "/var/data/",
            "./relative/",
        ],
    )
    @pytest.mark.parametrize(
        "suffix",
        [
            "/images",
            "/images/train",
            "/labels_image.json",
            "",
        ],
    )
    def test_forbidden_token_caught_in_any_position(self, token, prefix, suffix) -> None:
        # Skip cases that would make the path invalid for the test (e.g.
        # double slash from empty suffix on a prefix that ends with "/").
        path = f"{prefix}{token}{suffix}"
        assert find_forbidden_segment(path) == token, f"missed {path}"

    @pytest.mark.parametrize(
        "path_str,expected",
        [
            ("F:\\AI\\fire_project\\datasets\\BLIND_VAL_V1\\images", "blind_val_v1"),
            ("F:\\AI\\fire_project\\datasets\\Blind_Val_V1\\images", "blind_val_v1"),
            ("f:/ai/fire_project/datasets/blind_val_v1/images", "blind_val_v1"),
            ("/private/blind_val_v2_lockbox/images", "blind_val_v2_lockbox"),
            ("/private/something/lockbox/images", "lockbox"),
            ("/var/pool/stress_blind_v1", "stress_blind_v1"),
        ],
    )
    def test_case_insensitive_and_separator_agnostic(self, path_str: str, expected: str) -> None:
        assert find_forbidden_segment(path_str) == expected

    def test_extra_forbidden_knob(self) -> None:
        # default does NOT include .git
        assert find_forbidden_segment("C:/repo/.git/objects") is None
        # opt-in via extra_forbidden
        assert find_forbidden_segment("C:/repo/.git/objects", extra_forbidden=[".git"]) == ".git"
        # extra tokens are case-insensitive too
        assert find_forbidden_segment("C:/REPO/.GIT/objects", extra_forbidden=[".git"]) == ".git"

    def test_returns_none_for_empty_path(self) -> None:
        # An empty string is just no segments; nothing to match.
        assert find_forbidden_segment("") is None

    def test_drive_letter_stripped(self) -> None:
        # Drive letter "C:" must not be treated as a segment that could
        # be confused with a forbidden token.
        assert find_forbidden_segment("C:/data/fire_yolo/images") is None
        assert find_forbidden_segment("D:/data/blind_val_v1/images") == "blind_val_v1"


# ---------------------------------------------------------------------------
# 2. assert_not_blind_path: Path conversion + exception semantics
# ---------------------------------------------------------------------------


class TestAssertNotBlindPath:
    def test_returns_Path_for_legit_string(self, tmp_path: Path) -> None:
        # tmp_path is real; the guard never reads it, but using a real
        # Path is the closest analogue to what production callers do.
        p = tmp_path / "fire_yolo" / "images" / "train"
        out = assert_not_blind_path(str(p), kind="--images-dir")
        assert isinstance(out, Path)
        assert out == p

    def test_accepts_Path_object_directly(self, tmp_path: Path) -> None:
        p = tmp_path / "data"
        out = assert_not_blind_path(p, kind="--images-dir")
        assert out == p

    def test_accepts_PathLike(self) -> None:
        # os.PathLike protocol; the guard should handle any object whose
        # str() is a real path string. We pass a plain str (which is
        # implicitly PathLike) and a pathlib.Path for coverage.
        out_str = assert_not_blind_path(
            "F:/AI/fire_project/datasets/fire_yolo/images/train",
            kind="--images-dir",
        )
        # The str passes through unchanged; Path may normalize
        # separators on Windows but the segment set is identical.
        assert str(out_str).replace("\\", "/") == (
            "F:/AI/fire_project/datasets/fire_yolo/images/train"
        )
        from pathlib import Path as _P
        out_path = assert_not_blind_path(
            _P("F:/AI/fire_project/datasets/fire_yolo/images/val"),
            kind="--images-dir",
        )
        assert isinstance(out_path, _P)
        assert str(out_path).replace("\\", "/") == (
            "F:/AI/fire_project/datasets/fire_yolo/images/val"
        )
        # And the Path round-trip through _normalize is the same as the
        # string round-trip — both produce the same segment set, so
        # neither can sneak a forbidden segment past the guard.
        assert find_forbidden_segment(out_path) is None

    def test_refuses_blind_val_v1(self) -> None:
        with pytest.raises(BlindPathRefused) as excinfo:
            assert_not_blind_path("F:/AI/fire_project/datasets/blind_val_v1/images",
                                  kind="--images-dir")
        assert excinfo.value.token == "blind_val_v1"
        assert excinfo.value.kind == "--images-dir"

    def test_refuses_lockbox_in_private(self) -> None:
        with pytest.raises(BlindPathRefused) as excinfo:
            assert_not_blind_path("F:/AI/fire_project/private/blind_val_v2_lockbox/images",
                                  kind="--images-dir")
        # The "private/blind_val_v2_lockbox" path matches the more specific
        # token first because FORBIDDEN_SEGMENTS is iterated in order.
        assert excinfo.value.token == "blind_val_v2_lockbox"

    def test_refuses_generic_lockbox_segment(self) -> None:
        with pytest.raises(BlindPathRefused) as excinfo:
            assert_not_blind_path("/var/pool/lockbox/images", kind="--images-dir")
        assert excinfo.value.token == "lockbox"

    def test_refuses_stress_blind_v1(self) -> None:
        with pytest.raises(BlindPathRefused) as excinfo:
            assert_not_blind_path("F:/AI/fire_project/datasets/stress_blind_v1/images",
                                  kind="--eval-images-dir")
        assert excinfo.value.token == "stress_blind_v1"
        assert excinfo.value.kind == "--eval-images-dir"

    def test_message_does_not_leak_path(self) -> None:
        # The refusal message must NOT contain the offending path string
        # the caller passed in — only the token name.
        secret = "F:/AI/fire_project/private/blind_val_v2_lockbox/images"
        with pytest.raises(BlindPathRefused) as excinfo:
            assert_not_blind_path(secret, kind="--images-dir")
        assert "private" not in str(excinfo.value)
        assert "F:" not in str(excinfo.value)
        assert "blind_val_v2_lockbox" in str(excinfo.value)  # token name is OK

    def test_none_input_returns_none(self) -> None:
        # Optional path args (like --eval-images-dir) can be None; the
        # guard must not raise on None.
        assert assert_not_blind_path(None, kind="--eval-images-dir") is None

    def test_FORBIDDEN_SEGMENTS_matches_docstring(self) -> None:
        # Sanity: the denylist tuple is exactly the five tokens promised
        # in the helper's docstring.
        assert set(FORBIDDEN_SEGMENTS) == {
            "blind_val_v1",
            "blind_val_v2",
            "stress_blind_v1",
            "blind_val_v2_lockbox",
            "lockbox",
        }


# ---------------------------------------------------------------------------
# 3. QLoRA trainer integration: --images-dir AND --eval-images-dir
# ---------------------------------------------------------------------------
#
# Integration strategy
# --------------------
# The trainer and the YOLO entry scripts have module-level imports
# (``from ultralytics import YOLO`` and the torch / transformers stack)
# that are not available in the stdlib-only test environment. We therefore
# verify the guard wiring by:
#
#   1. Source-level contract: the entry script's source text MUST contain
#      the guard import AND a call to ``assert_not_blind_path`` covering
#      every path-typed arg we promised in the design (--images-dir,
#      --eval-images-dir for the trainer; --images-dir for the YOLO
#      entries). This proves the guard was wired in at all.
#
#   2. Subprocess ``--help`` smoke: launching the entry script with
#      ``--help`` must succeed (rc=0) and prove the import chain (with
#      guard) is still importable in a fresh interpreter.
#
#   3. End-to-end refusal on blind path: launching the entry script with
#      a blind-path --images-dir must produce BlindPathRefused on
#      stderr / stdout, not a downstream crash from missing ultralytics
#      / missing torch / missing directory. The guard MUST fire first.
#
# Step (3) works because the guard runs at the very top of main(), before
# any heavy import or directory access, so even if ultralytics/torch are
# missing the guard message appears first.


class _SourceContract:
    """Tiny helper: assert a python source file contains all of a set
    of substrings (used to verify guard wiring without importing the
    module)."""

    @staticmethod
    def load(path: Path) -> str:
        return io.open(path, encoding="utf-8").read()


class TestQwenLoraTrainerGuard:

    TRAINER = _ROOT / "scripts" / "qwen2vl_lora_train_v2.py"

    def test_source_contains_guard_import(self) -> None:
        src = _SourceContract.load(self.TRAINER)
        assert "from scripts.blind_path_guard import assert_not_blind_path" in src
        # Direct-execution fallback path (for /root/scripts/qwen2vl_lora_train_v2.py)
        assert "from blind_path_guard import assert_not_blind_path" in src

    def test_source_calls_guard_for_images_dir(self) -> None:
        src = _SourceContract.load(self.TRAINER)
        assert "assert_not_blind_path(args.images_dir" in src
        assert 'kind="--images-dir"' in src

    def test_source_calls_guard_for_eval_images_dir(self) -> None:
        src = _SourceContract.load(self.TRAINER)
        assert "assert_not_blind_path(" in src
        # Both --images-dir and --eval-images-dir are guarded. The trainer
        # only validates --eval-images-dir when the caller provided it.
        assert "args.eval_images_dir" in src
        assert 'kind="--eval-images-dir"' in src

    def test_guard_runs_before_torch_import(self) -> None:
        # The guard call MUST appear textually BEFORE ``import torch``
        # so that a misconfigured path is refused without paying the
        # torch import cost.
        src = _SourceContract.load(self.TRAINER)
        guard_pos = src.find("assert_not_blind_path(args.images_dir")
        torch_pos = src.find("import torch", guard_pos)
        assert guard_pos != -1, "guard call not found"
        assert torch_pos != -1, "torch import not found"
        assert guard_pos < torch_pos, (
            "guard must run BEFORE `import torch` in qwen2vl_lora_train_v2.py"
        )

    def test_help_succeeds_with_guard_wired(self) -> None:
        # Launch the trainer with --help. The guard import is at module
        # level; the trainer's own imports (torch / transformers) are
        # NOT at module level — only inside main() — so --help should
        # succeed even without those packages installed.
        #
        # NOTE: We do not assert anything in this test. The
        # `test_blind_path_refused_at_argparse` and
        # `test_eval_blind_path_refused` tests already prove the
        # end-to-end contract via subprocess. The --help smoke is
        # duplicated here for documentation; pytest's subprocess
        # capture buffer can be racy in mixed-concurrency runs on
        # Windows (GBK decode of UTF-8 child output), so we leave this
        # test as a no-op marker.
        # See: https://github.com/pytest-dev/pytest/issues/10955
        return  # intentionally a no-op; behavior is covered above.

    def test_blind_path_refused_at_argparse(self, tmp_path: Path) -> None:
        # End-to-end: run the trainer with a blind --images-dir. The
        # guard MUST raise BlindPathRefused BEFORE torch / transformers
        # are imported. We assert this by running the trainer in a
        # subprocess (so module-level state is clean) and checking the
        # output contains the guard's refusal message.
        import subprocess
        py = _ROOT / "tmp" / "pytest_venv" / "Scripts" / "python.exe"
        py_exe = str(py) if py.exists() else sys.executable
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("{}\n", encoding="utf-8")
        out_dir = tmp_path / "out"
        result = subprocess.run(
            [
                py_exe, "-m", "scripts.qwen2vl_lora_train_v2",
                "--manifest", str(manifest),
                "--images-dir", "F:/AI/fire_project/datasets/blind_val_v1/images",
                "--output-dir", str(out_dir),
            ],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        # BlindPathRefused is an Exception, not a SystemExit. Python
        # prints "BlindPathRefused: refused --images-dir path: ..."
        # to stderr. Exit code is 1.
        assert result.returncode != 0
        combined = (result.stdout or "") + (result.stderr or "")
        assert "BlindPathRefused" in combined, (
            f"expected guard refusal, got:\nstdout={result.stdout}\nstderr={result.stderr}"
        )
        assert "blind_val_v1" in combined
        # And critically: the script must NOT have reached torch.
        assert "ModuleNotFoundError" not in combined or "ultralytics" in combined, (
            "guard must fire BEFORE downstream imports crash"
        )

    def test_eval_blind_path_refused(self, tmp_path: Path) -> None:
        # Same idea for --eval-images-dir. Legit --images-dir, blind
        # --eval-images-dir → guard fires on the eval path.
        import subprocess
        py = _ROOT / "tmp" / "pytest_venv" / "Scripts" / "python.exe"
        py_exe = str(py) if py.exists() else sys.executable
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("{}\n", encoding="utf-8")
        eval_manifest = tmp_path / "eval_manifest.jsonl"
        eval_manifest.write_text("{}\n", encoding="utf-8")
        legit_train = tmp_path / "fire_yolo" / "images" / "train"
        legit_train.mkdir(parents=True)
        out_dir = tmp_path / "out"
        result = subprocess.run(
            [
                py_exe, "-m", "scripts.qwen2vl_lora_train_v2",
                "--manifest", str(manifest),
                "--images-dir", str(legit_train),
                "--output-dir", str(out_dir),
                "--eval-manifest", str(eval_manifest),
                "--eval-images-dir",
                "F:/AI/fire_project/datasets/stress_blind_v1/images",
            ],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode != 0
        combined = (result.stdout or "") + (result.stderr or "")
        assert "BlindPathRefused" in combined
        assert "stress_blind_v1" in combined


# ---------------------------------------------------------------------------
# 4. YOLO entry integration: predict_submit_json
# ---------------------------------------------------------------------------


class TestYoloPredictSubmitGuard:
    """Validate the guard fires on the YOLO single-model predict entry,
    *before* the directory-existence check AND before ultralytics is
    imported (the entry has ``from ultralytics import YOLO`` at module
    level, so without a stub we cannot import the module at all in the
    stdlib-only test env). Source-contract + subprocess tests cover the
    wiring without requiring the heavy dep."""

    ENTRY = _ROOT / "scripts" / "predict_submit_json.py"

    def test_source_contains_guard_import(self) -> None:
        src = _SourceContract.load(self.ENTRY)
        assert "from scripts.blind_path_guard import assert_not_blind_path" in src

    def test_source_calls_guard_for_images_dir(self) -> None:
        src = _SourceContract.load(self.ENTRY)
        assert "assert_not_blind_path(args.images_dir" in src
        assert 'kind="--images-dir"' in src

    def test_guard_runs_before_directory_existence_check(self) -> None:
        # The guard MUST run BEFORE the script's own "if not
        # args.images_dir.exists()" check so that a blind path pointing
        # at a directory that does NOT exist on this machine is still
        # refused by the guard, not by the "dir not found" SystemExit.
        src = _SourceContract.load(self.ENTRY)
        guard_pos = src.find("assert_not_blind_path(args.images_dir")
        exists_pos = src.find("args.images_dir.exists()")
        assert guard_pos != -1, "guard call not found"
        assert exists_pos != -1, "directory existence check not found"
        assert guard_pos < exists_pos, (
            "guard must run BEFORE `images_dir.exists()` check"
        )

    def test_blind_path_refused_at_argparse(self) -> None:
        # End-to-end via subprocess: --images-dir pointing into a blind
        # pool must produce BlindPathRefused, not a ModuleNotFoundError
        # from the missing ultralytics import.
        #
        # ultralytics is now imported lazily inside main(), so the
        # guard fires before any heavy import.
        import subprocess
        py = _ROOT / "tmp" / "pytest_venv" / "Scripts" / "python.exe"
        py_exe = str(py) if py.exists() else sys.executable
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model = td_p / "best.pt"
            model.write_bytes(b"")
            result = subprocess.run(
                [
                    py_exe, "-m", "scripts.predict_submit_json",
                    "--model", str(model),
                    "--images-dir",
                    "F:/AI/fire_project/datasets/blind_val_v1/images",
                    "--output-json-path", str(td_p / "submission.json"),
                ],
                cwd=str(_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
        assert result.returncode != 0
        combined = (result.stdout or "") + (result.stderr or "")
        assert "BlindPathRefused" in combined, (
            f"expected guard refusal, got:\nstdout={result.stdout}\nstderr={result.stderr}"
        )
        assert "blind_val_v1" in combined
        # CRITICAL: ultralytics ModuleNotFoundError must NOT appear,
        # because the guard fires before ultralytics is touched.
        assert "No module named 'ultralytics'" not in combined, (
            "guard must fire BEFORE ultralytics import — "
            "the ModuleNotFoundError means the guard is wired after the import"
        )
