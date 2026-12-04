"""Install the exact uv-selected Linux Python archive from a verified local upload."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--archive", type=Path, required=True); p.add_argument("--sha256", required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
h = hashlib.sha256()
with a.archive.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""): h.update(chunk)
if h.hexdigest() != a.sha256:
    raise ValueError("runtime archive hash mismatch")
a.output.mkdir(parents=True, exist_ok=False)
with tarfile.open(a.archive, "r:gz") as tar:
    tar.extractall(a.output, filter="data")
record = {"python": "3.11.13", "distribution": "astral python-build-standalone 20250918 x86_64 GNU", "archive_sha256": a.sha256,
          "reason": "remote GitHub download slow; same uv-selected binary uploaded from local", "protocol_changed": False}
(a.output/"runtime_origin.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
