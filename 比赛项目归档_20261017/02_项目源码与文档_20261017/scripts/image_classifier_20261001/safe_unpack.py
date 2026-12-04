"""Standard-library-only upload/result unpacker, usable before environment setup."""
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
        for chunk in iter(lambda: handle.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def unpack(archive, expected_sha256, output, result=False):
    if digest(archive) != expected_sha256.lower():
        raise ValueError("archive SHA256 mismatch; extraction not started")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as tar:
        seen = set()
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            # Result tar uses ./ and directory entries, unlike the allowlist upload.
            if path.is_absolute() or ".." in path.parts or ":" in member.name or "\\" in member.name or member.issym() or member.islnk():
                raise ValueError("unsafe archive path/link")
            if member.isdir() and result:
                continue
            if not member.isfile() or path.as_posix() in seen:
                raise ValueError("unsafe or duplicate archive member")
            seen.add(path.as_posix())
        for member in tar.getmembers():
            if not member.isfile(): continue
            target = destination/member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as handle: shutil.copyfileobj(source, handle)
    if not result:
        manifest = json.loads((destination/"bundle_manifest.json").read_text(encoding="utf-8"))["files"]
        if seen != set(manifest)|{"bundle_manifest.json"}:
            raise ValueError("upload file membership mismatch")
        for name, record in manifest.items():
            path = destination/name
            if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
                raise ValueError("unpacked file hash mismatch: "+name)
    return {"verified_archive": True, "sha256": expected_sha256, "files": len(seen), "bundle_manifest_verified": not result,
            "formal_protocol_and_data_verification": "run CLI verify after installing pinned environment" if not result else "run CLI verify-results locally"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True); p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--result", action="store_true")
    a = p.parse_args(); print(json.dumps(unpack(a.archive, a.sha256, a.output, a.result), indent=2))
