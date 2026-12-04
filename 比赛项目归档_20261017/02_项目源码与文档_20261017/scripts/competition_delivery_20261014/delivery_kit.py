"""delivery_kit: verify frozen C1 assets, stage an explicit release copy,
run an anonymity audit on that copy, and build the delivery manifest.

Role C (delivery preparation) for the 2026-10-14 competition round.
Contract sources: docs/coordination/正式比赛推理与提交多Agent执行分工_20261014.md
section 3 (identities/paths), section 7 (C scope), S3a registration.

Rules encoded here:
- frozen source assets are read-only byte sources; staging copies verify
  source-bytes == manifest expectation == staged bytes (no silent fixing).
- every input is a path passed on the command line; nothing is resolved
  from chat text.
- any identity failure exits nonzero with a JSON receipt on disk and the
  staging dir is abandoned (no partial tree kept).
- the audit never edits members; findings are data for reviewer R.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

CHUNK = 1024 * 1024

# ---- expected identities (full SHA-256 values, from 分工书 §3 and S3a registration) ----
EXPECTATIONS = {
    "c1_original_tar_sha256": "049e9ae6e758a649754f319d0055755433ddeed41c1a00f640491dc3fda53b6f",
    "combined_manifest_sha256": "fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf",
    "combined_config_sha256": "62db5409cd5ef62fc0a569e4c7689a37ce37aa8c0057d930a14d70a4461ca97d",
    "images31_sha256": "3165120c424a1ca03175836168f29a5dcd62d165d79acf77c4716d03fd8debfe",
    "pack_sha256": "efd77395c583bd6a7c1182ae4c5a404186405768960adb16d54a429ff7aa2eb9",
    "v_official_pack_sha256": "8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a",
    "v_external_pack_sha256": "967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207",
    "manifest_member_count": 75,
}

DEFAULT_NAMES = {
    "package_dir_name": "c1_combined_20261011",
    "manifest_name": "combined_manifest_20261011.json",
    "config_name": "combined_config.json",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".zip", ".pdf", ".tif", ".tiff"}
TEXT_SUFFIXES = {".py", ".json", ".md", ".yaml", ".yml", ".txt", ".cfg"}
BINARY_SUFFIXES = {".pt", ".safetensors"}

# ---- anonymity audit patterns ------------------------------------------------------------

BINARY_TOKENS = [
    ("machine_unix_root", b"/root/"),
    ("drive_f_ai", b"F:/AI/"),
    ("drive_f_ai_win", b"F:\\AI\\"),
    ("drive_c_users", b"C:/Users/"),
    ("drive_c_users_win", b"C:\\Users\\"),
    ("username_token", b"34756"),
    ("cloud_host_autodl", b"autodl"),
    ("cloud_host_seeta", b"seetacloud"),
    ("organizer_email", b"hdu.edu.cn"),
]

TEXT_PATTERNS = [
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("cn_identity_number", re.compile(r"\b\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:[0-2]\d|3[01])\d{3}[\dXx]\b")),
    ("cn_mobile_number", re.compile(r"\b1[3-9]\d{9}\b")),
    ("raw_ip_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]

TEXT_TOKENS = [
    ("cloud_host_seeta", "seetacloud"),
    ("cloud_host_autodl", "autodl"),
    ("connect_shell_hop", "connect.west"),
    ("drive_c_users", "C:/Users/"),
    ("drive_c_users_win", "C:\\Users\\"),
    ("unix_home_dir", "/home/"),
    ("unix_root_dir", "/root/"),
    ("drive_f_ai", "F:/AI/"),
    ("drive_f_ai_win", "F:\\AI\\"),
    ("username_token", "34756"),
    ("organizer_email", "hdu.edu.cn"),
    ("ssh_key_material", "BEGIN SSH"),
    ("password_marker", "password="),
]

ZH_IDENTITY_TOKENS = [
    ("zh_school_token_university", "大学"),
    ("zh_school_token_college", "学院"),
    ("zh_school_token_school", "学校"),
    ("zh_advisor_token", "导师"),
    ("zh_name_token", "姓名"),
    ("zh_team_token", "队伍"),
    ("zh_contact_token", "联系方式"),
]

CONTEXT_WINDOW = 48
MAX_CONTEXT_HITS = 6


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    """Non-exclusive writer, kept for selftest fixtures only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
        f.write("\n")


def _write_json_exclusive(path: Path, payload: dict) -> None:
    """Receipt/manifest writer: exclusive creation. Refuses to overwrite an
    existing receipt so audit history can never be silently replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
        f.write("\n")


class IdentityError(RuntimeError):
    """Raised when any actual byte/structure disagrees with the frozen expectation."""


def load_source(root: Path) -> dict:
    manifest_path = root / DEFAULT_NAMES["manifest_name"]
    config_path = root / DEFAULT_NAMES["config_name"]
    if not manifest_path.is_file() or not config_path.is_file():
        raise IdentityError(f"missing required source files under {root}")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return {"manifest": manifest, "config": config}


def disk_closure(root: Path) -> tuple[list[str], list[str]]:
    """Return (missing_declared_paths, extra_disk_paths) for the package tree."""
    src = load_source(root)
    declared = set(src["manifest"]["members"].keys()) | {DEFAULT_NAMES["manifest_name"]}
    walked: list[str] = []
    for folder, _dirs, files in os.walk(root):
        for name in files:
            rel = (Path(folder) / name).relative_to(root)
            walked.append(rel.as_posix())
    extra = sorted(set(walked) - declared)
    missing = sorted(declared - set(walked))
    return missing, extra


def classify_closure(root: Path) -> dict:
    """Disk-state facts for the source tree: missing declared members fail;
    extras split into runtime caches (*.pyc / __pycache__) that are recorded
    and excluded from staging, and unknown extras that fail."""
    missing, extra = disk_closure(root)
    cache_extras = [e for e in extra if "__pycache__" in e.split("/") or e.lower().endswith(".pyc")]
    unknown_extras = [e for e in extra if e not in cache_extras]
    return {"missing": missing, "cache_extras": cache_extras, "unknown_extras": unknown_extras}


def check_source_identity(root: Path, tar_path: Path | None) -> dict:
    """Re-hash the tar (if given), the manifest, the bundle config, images31
    and all 75 declared members; compare against frozen expectations and
    the manifest itself. Read-only."""
    report: dict = {
        "stage": "verify_source",
        "utc": utc_now_iso(),
        "source_root": str(root),
        "member_checks": [],
        "failures": [],
    }

    def ok(label: str, detail) -> None:
        report["member_checks"].append({"item": label, "detail": detail})

    def fail(label: str, detail) -> None:
        report["failures"].append({"item": label, "detail": detail})

    if tar_path is not None:
        if not tar_path.is_file():
            fail("c1_original_tar_present", f"not a file: {tar_path}")
        else:
            got = sha256_file(tar_path)
            if got == EXPECTATIONS["c1_original_tar_sha256"]:
                ok("c1_original_tar_sha256", {"sha256": got, "bytes": tar_path.stat().st_size})
            else:
                fail("c1_original_tar_sha256", f"expected {EXPECTATIONS['c1_original_tar_sha256']}, got {got}")

    src = load_source(root)
    manifest, config = src["manifest"], src["config"]

    got_manifest = sha256_file(root / DEFAULT_NAMES["manifest_name"])
    if got_manifest != EXPECTATIONS["combined_manifest_sha256"]:
        fail("combined_manifest_sha256", f"expected {EXPECTATIONS['combined_manifest_sha256']}, got {got_manifest}")
    else:
        ok("combined_manifest_sha256", got_manifest)

    if manifest.get("pack_sha256") != EXPECTATIONS["pack_sha256"]:
        fail("manifest_pack_sha256_field", manifest.get("pack_sha256"))
    else:
        ok("manifest_pack_sha256_field", manifest["pack_sha256"])

    members = manifest.get("members", {})
    if len(members) != EXPECTATIONS["manifest_member_count"]:
        fail("manifest_member_count", f"expected {EXPECTATIONS['manifest_member_count']}, got {len(members)}")
    else:
        ok("manifest_member_count", len(members))

    for rel, spec in sorted(members.items()):
        if isinstance(spec, str) or "sha256" not in spec:
            fail(f"member_schema:{rel}", spec)
            continue
        p = root / rel
        if not p.is_file():
            fail(f"member_missing:{rel}", spec.get("bytes"))
            continue
        if p.stat().st_size != spec["bytes"]:
            fail(f"member_bytes:{rel}", f"expected {spec['bytes']}, got {p.stat().st_size}")
            continue
        got = sha256_file(p)
        if got == spec["sha256"]:
            ok(f"member_sha256:{rel}", got)
        else:
            fail(f"member_sha256:{rel}", f"expected {spec['sha256']}, got {got}")

    closure = classify_closure(root)
    if closure["missing"] or closure["unknown_extras"]:
        fail("disk_closure", {
            "missing": closure["missing"],
            "unknown_extras": closure["unknown_extras"],
            "cache_extras_recorded_and_excluded": closure["cache_extras"],
        })
    else:
        ok("disk_closure", {"missing": [], "unknown_extras": [], "cache_extras_recorded_and_excluded": closure["cache_extras"]})

    if isinstance(config, dict) and isinstance(config.get("config"), dict):
        cfg = config["config"]
    else:
        cfg = config
    branches = cfg.get("branches", {})
    for branch, expected_field in (("V_official", "v_official_pack_sha256"), ("V_external", "v_external_pack_sha256")):
        got_b = branches.get(branch, {}).get("pack_sha256")
        if got_b == EXPECTATIONS[expected_field]:
            ok(f"branch_identity:{branch}", got_b)
        else:
            fail(f"branch_identity:{branch}", got_b)

    got_cfg = sha256_file(root / DEFAULT_NAMES["config_name"])
    if got_cfg != EXPECTATIONS["combined_config_sha256"]:
        fail("combined_config_sha256", f"expected {EXPECTATIONS['combined_config_sha256']}, got {got_cfg}")
    else:
        ok("combined_config_sha256", got_cfg)

    images31_file = cfg.get("images31", {}).get("file", "images31_20261011.json")
    got_img31 = sha256_file(root / images31_file)
    if got_img31 != EXPECTATIONS["images31_sha256"]:
        fail("images31_sha256", f"expected {EXPECTATIONS['images31_sha256']}, got {got_img31}")
    else:
        ok("images31_sha256", got_img31)

    if cfg.get("threshold_repr") != "0.013605316169559956":
        fail("bundle_threshold_repr", cfg.get("threshold_repr"))
    else:
        ok("bundle_threshold_repr", cfg.get("threshold_repr"))

    report["pass"] = not report["failures"]
    return report


def forbidden_members(root: Path) -> list[str]:
    """Model-package release must not contain image/zip/pdf members."""
    bad = []
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                rel = (Path(folder) / name).relative_to(root)
                bad.append(rel.as_posix())
    return sorted(bad)


def stage_release(source_root: Path, target_root: Path) -> dict:
    bad_types = forbidden_members(source_root)
    if bad_types:
        raise IdentityError(f"source contains forbidden media members: {bad_types}")

    closure = classify_closure(source_root)
    if closure["missing"] or closure["unknown_extras"]:
        raise IdentityError(
            f"source closure broken: missing={closure['missing']} unknown_extras={closure['unknown_extras']}"
        )
    cache_extras = closure["cache_extras"]

    if target_root.exists():
        raise IdentityError(f"staging target already exists, refusing no-clobber: {target_root}")

    target_root.mkdir(parents=True)
    report = {
        "stage": "stage_release",
        "utc": utc_now_iso(),
        "source_root": str(source_root),
        "target_root": str(target_root),
        "source_cache_extras_excluded": cache_extras,
        "members": [],
        "failures": [],
    }

    src = load_source(source_root)
    members = src["manifest"]["members"]
    rel_paths = sorted(set(members.keys()) | {DEFAULT_NAMES["manifest_name"]})
    # Half-done staging is preserved on any mid-copy failure: the partial tree
    # plus the failure receipt are the failure scene; nothing is auto-deleted.
    try:
        for rel in rel_paths:
            s = source_root / rel
            t = target_root / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, t)
            got_source = sha256_file(s)
            got_target = sha256_file(t)
            spec_sha = members.get(rel, {}).get("sha256")
            entry = {"rel": rel, "bytes": s.stat().st_size, "source_sha256": got_source, "target_sha256": got_target}
            if got_source != got_target or (spec_sha is not None and got_target != spec_sha):
                report["failures"].append({"item": f"member:{rel}", "entry": entry})
            else:
                report["members"].append(entry)
    except Exception as exc:  # failure scene stays on disk, no cleanup
        report["failures"].append({"item": "copy_or_hash_exception", "detail": repr(exc)})
        report["half_done_preserved"] = True
        report["members_copied_before_failure"] = len(report["members"])

    report["member_count"] = len(report["members"])
    report["pass"] = not report["failures"]
    return report


# ---- anonymity audit -------------------------------------------------------------------


def _scan_text(payload: str) -> list[dict]:
    hits: list[dict] = []
    for name, rx in TEXT_PATTERNS:
        count = 0
        for m in rx.finditer(payload):
            if count >= MAX_CONTEXT_HITS:
                break
            count += 1
            start = max(0, m.start() - 20)
            hits.append({
                "category": name,
                "kind": "regex",
                "value": m.group(0),
                "context": payload[start : m.end() + CONTEXT_WINDOW].replace("\n", " "),
            })
    for name, token in TEXT_TOKENS:
        idx = payload.find(token)
        if idx >= 0:
            hits.append({
                "category": name,
                "kind": "literal",
                "value": token,
                "context": payload[max(0, idx - 20) : idx + len(token) + CONTEXT_WINDOW].replace("\n", " "),
            })
    for name, token in ZH_IDENTITY_TOKENS:
        idx = payload.find(token)
        if idx >= 0:
            hits.append({
                "category": name,
                "kind": "zh_identity",
                "value": token,
                "context": payload[max(0, idx - 20) : idx + len(token) + CONTEXT_WINDOW].replace("\n", " "),
            })
    return hits


def _scan_binary(data: bytes) -> list[dict]:
    hits = []
    for name, token in BINARY_TOKENS:
        idx = data.find(token)
        if idx >= 0:
            window = data[max(0, idx - 20) : idx + len(token) + 60]
            hits.append({
                "category": name,
                "kind": "binary_literal",
                "value": token.decode("latin-1"),
                "context": re.sub(rb"[^\x20-\x7e]", b".", window).decode("latin-1"),
            })
    return hits


def audit_anonymity(root: Path) -> dict:
    report = {
        "stage": "audit_anonymity",
        "utc": utc_now_iso(),
        "root": str(root),
        "members_scanned": [],
        "findings": [],
        "quarantined_text_members": [],
        "note": "findings are recorded facts for reviewer R; the kit never edits members",
    }
    for folder, _dirs, files in os.walk(root):
        for name in sorted(files):
            p = Path(folder) / name
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            is_text = p.suffix.lower() in TEXT_SUFFIXES or (p.suffix == "" and b"\x00" not in data[:4096])
            if is_text:
                # Strict UTF-8 decode only: no silent fallback. A member that
                # is not valid UTF-8 is quarantined (recorded for manual
                # review) and still scanned with the binary token set.
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError as exc:
                    report["quarantined_text_members"].append({"rel": rel, "detail": repr(exc)})
                    report["findings"].append({
                        "category": "text_decode_failure", "kind": "decode", "value": repr(exc),
                        "context": "", "member": rel,
                    })
                    hits = _scan_binary(data)
                else:
                    hits = _scan_text(text)
            else:
                hits = _scan_binary(data)
            report["members_scanned"].append({"rel": rel, "bytes": len(data), "type": "text" if is_text else "binary"})
            for h in hits:
                h["member"] = rel
                report["findings"].append(h)
    return report


# ---- delivery manifest -------------------------------------------------------------------


MANIFEST_OUTPUT_GLOB = "C_delivery_manifest*.json"


def build_manifest(attempt_root: Path, out_path: Path, extra: dict) -> dict:
    """Inventory the attempt tree, excluding every manifest output (current
    and older generations): a manifest can never contain its own or a
    predecessor's hash inside itself; outer receipts record those SHAs."""
    entries = []
    excluded_manifest_outputs = []
    for folder, _dirs, files in os.walk(attempt_root):
        for name in sorted(files):
            p = Path(folder) / name
            rel = p.relative_to(attempt_root).as_posix()
            if p.name.startswith("C_delivery_manifest") and p.suffix == ".json":
                excluded_manifest_outputs.append({"rel": rel, "bytes": p.stat().st_size})
                continue
            entries.append({"rel": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    entries.sort(key=lambda e: e["rel"])
    manifest = {
        "scope": "competition_delivery_20261014",
        "role": "C",
        "utc": utc_now_iso(),
        "attempt_root": str(attempt_root),
        "entries": entries,
        "excluded_manifest_outputs": excluded_manifest_outputs,
        "extra": extra,
    }
    _write_json_exclusive(out_path, manifest)
    return manifest
