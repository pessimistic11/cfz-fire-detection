"""Stdlib-only unpacker for the YOLO hard-negative cloud bundle (revision 2).

Same guarantees as image_classifier_20261001.safe_unpack.py, adapted to this
bundle's manifest schema (files = list of {path, bytes, sha256}) and to the
single top-level directory the tarball was created with.  Run this BEFORE any
environment or protocol step; refuses to write into an existing directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(archive, expected_sha256, output):
    if digest(archive) != expected_sha256.lower():
        raise ValueError("archive SHA256 mismatch; extraction not started")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    prefixes = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or ":" in member.name or "\\" in member.name or member.issym() or member.islnk():
                raise ValueError("unsafe archive path/link")
            if len(path.parts) < 1:
                raise ValueError("empty archive member name")
            prefixes.add(path.parts[0])
        if len(prefixes) != 1:
            raise ValueError(f"expected exactly one top-level directory, got {sorted(prefixes)}")
        prefix = prefixes.pop() + "/"
        seen = set()
        for member in tar.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("unsafe archive member")
            relative = member.name[len(prefix):]
            if not relative or relative in seen:
                raise ValueError("empty or duplicate archive member")
            seen.add(relative)
        manifest = json.loads(
            tar.extractfile(next(m for m in tar.getmembers() if m.isfile() and m.name[len(prefix):] == "bundle_manifest.json")).read_text(encoding="utf-8")
        )["files"]
        expected = {record["path"] for record in manifest} | {"bundle_manifest.json"}
        if seen != expected:
            missing = sorted(expected - seen)[:5]
            extra = sorted(seen - expected)[:5]
            raise ValueError(f"upload file membership mismatch; missing={missing} extra={extra}")
        for member in tar.getmembers():
            if member.isdir():
                continue
            relative = member.name[len(prefix):]
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as handle:
                shutil.copyfileobj(source, handle)
    for record in manifest:
        path = destination / record["path"]
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError("unpacked file hash mismatch: " + record["path"])
    return {
        "verified_archive": True,
        "sha256": expected_sha256,
        "files": len(seen),
        "bundle_manifest_verified": True,
        "formal_protocol_and_data_verification": "run runner --stage prepare after installing pinned environment",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(unpack(a.archive, a.sha256, a.output), indent=2))
