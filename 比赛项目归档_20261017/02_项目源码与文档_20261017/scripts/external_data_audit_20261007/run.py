"""D-Fire source -> selective download -> audit -> visual review -> release.

Exit 0 means this requested stage completed. Release returns 20 unless all
2,000 reviewed, component-independent training members are actually available.
No GPU, model fitting, official labels, or external valid/test images are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile

DATE = "20261007"
DATA_REV = "4bf9c31b18fadcd44d5f0b6d66f82bc56fa5e328"
CODE_REV = "9d99b0e71fd4cc930da053a41b79de1c58aabdf2"
DATA_REPO = "gaia-solutions-on-demand/DFireDataset"
CODE_REPO = "pedbrgs/Fire-Detection"
DEFAULT_OUTPUT = Path("F:/AI/fire_project/datasets/dfire_audit_20261007")
PROTECTED = {"blind", "lockbox", "private", ".git", ".ssh", ".credentials", "holdout", "stress"}
TARGETS = {"fire": 1000, "pure_smoke": 500, "background": 500}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def safe_path(path: Path):
    if any(p.lower() in PROTECTED or any(s in p.lower() for s in ("credential", "secret", "private")) for p in path.parts):
        raise ValueError("protected path rejected")
    for ancestor in (path, *path.parents):
        if ancestor.exists() and (ancestor.is_symlink() or getattr(ancestor.stat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("junction/symlink rejected")


def read_public(url, *, method="GET", headers=None, limit=1024 * 1024):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "D-Fire-author-audit/20261007", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as f:
        content = f.read(limit + 1) if method != "HEAD" else b""
        if len(content) > limit:
            raise ValueError("metadata response too large")
        # Never record or print a redirect URL, which may contain a signed token.
        return content, dict(f.headers), f.status


def sources(output: Path):
    safe_path(output)
    directory = output / "sources"
    existing_receipt = directory / f"author_source_receipt_{DATE}.json"
    if existing_receipt.is_file():
        verify_sources(existing_receipt)
        return json_read(existing_receipt)
    directory.mkdir(parents=True, exist_ok=False)
    definitions = [
        (DATA_REPO, DATA_REV, "README.md", f"README_source_{DATE}.md"),
        (DATA_REPO, DATA_REV, "LICENSE", f"LICENSE_source_{DATE}.txt"),
        (CODE_REPO, CODE_REV, "data/dfire.yaml", f"dfire_author_config_{DATE}.yaml"),
    ]
    files = []
    errors = []
    for repo, revision, remote, local in definitions:
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{remote}"
        try:
            raw, _, _ = read_public(url)
            p = directory / local
            p.write_bytes(raw)
            files.append({"path": local, "sha256": sha(p), "size_bytes": len(raw), "public_source": url, "revision": revision})
        except Exception as e:
            errors.append({"file": local, "error_type": type(e).__name__, "http_status": getattr(e, "code", None)})
    receipt = {"schema_version": 1, "dataset": "D-Fire", "dataset_revision": DATA_REV, "config_revision": CODE_REV,
               "class_map": {"0": "smoke", "1": "fire"}, "files": files, "errors": errors,
               "author_split_train_category_counts": "UNKNOWN", "official_data_uploaded": False}
    if len(files) == 3:
        readme = (directory / definitions[0][3]).read_text(encoding="utf-8")
        license_text = (directory / definitions[1][3]).read_text(encoding="utf-8")
        config = (directory / definitions[2][3]).read_text(encoding="utf-8")
        if "CC0 1.0 Universal" not in license_text or not re.search(r"names:\s*\['smoke',\s*'fire'\]", config):
            raise ValueError("author license/class mapping does not match frozen choice")
        # This is the author's split archive link, never the unsplit image pack.
        m = re.search(r"\[Training, validation and test sets\]\(([^\s)]+)\)", readme)
        if m:
            receipt["author_split_public_share"] = m.group(1)
            receipt["status"] = "AUTHOR_METADATA_VERIFIED_DOWNLOAD_PENDING"
        else:
            receipt["status"] = "STOP_AUTHOR_TRAIN_UNAVAILABLE"
    else:
        receipt["status"] = "STOP_AUTHOR_METADATA_UNAVAILABLE"
    write_json(directory / f"author_source_receipt_{DATE}.json", receipt)
    return receipt


class RemoteRange(io.RawIOBase):
    """ZIP central-directory reader; refuses servers that send the whole pack."""
    def __init__(self, url):
        self.url, self.pos, self.fetched_bytes = url, 0, 0
        _, h, _ = read_public(url, method="HEAD")
        self.size = int(h.get("Content-Length", "0"))
        self.etag = h.get("ETag", "")
        if self.size < 22:
            raise ValueError("author link does not expose an anonymous range archive")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if not 0 <= self.pos <= self.size:
            raise ValueError("invalid range offset")
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n == 0:
            return b""
        headers = {"Range": f"bytes={self.pos}-{self.pos + n - 1}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        data, h, status = read_public(self.url, headers=headers, limit=n)
        if status != 206 or h.get("Content-Range") != f"bytes {self.pos}-{self.pos + n - 1}/{self.size}" or len(data) != n:
            raise ValueError("range request rejected; whole-pack fallback is forbidden")
        if self.etag and h.get("ETag", self.etag) != self.etag:
            raise ValueError("archive changed during download")
        self.pos += n
        self.fetched_bytes += n
        return data


def train_zip_member(name):
    name = name.replace("\\", "/")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or ":" in name or any(s.lower() in PROTECTED for s in p.parts):
        raise ValueError("unsafe ZIP member")
    parts = [s.lower() for s in p.parts]
    if any(s in {"valid", "val", "test", "validation", "testing"} for s in parts):
        return None
    # Only author's train/{images,labels}; no evaluation member bytes are read.
    if "train" not in parts:
        return None
    k = parts.index("train")
    tail = p.parts[k + 1:]
    if len(tail) != 2 or tail[0].lower() not in {"images", "labels"}:
        return None
    if tail[0].lower() == "images" and p.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    if tail[0].lower() == "labels" and p.suffix.lower() != ".txt":
        return None
    return PurePosixPath(tail[0].lower(), tail[1])


def download_train(output):
    source = output / "sources" / f"author_source_receipt_{DATE}.json"
    receipt = json_read(source)
    verify_sources(source)
    result = {"schema_version": 1, "source_receipt_sha256": sha(source), "partition": "train",
              "selection_policy": "author_train_only", "evaluation_images_downloaded": 0, "entries": []}
    destination = output / "author_train"
    safe_path(destination)
    destination.mkdir(exist_ok=True)
    try:
        archive = RemoteRange(receipt["author_split_public_share"])
        archive.seek(-22, 2)
        end_record = archive.read(22)
        if end_record[:4] != b"PK\x05\x06" or end_record[-2:] != b"\x00\x00":
            # zipfile's long comment scan can otherwise fetch trailing evaluation
            # payload. Refuse it rather than pretend those bytes are metadata.
            raise ValueError("ZIP comments/EOCD layout unsupported for train-only transfer")
        with zipfile.ZipFile(archive) as z:
            selected = []
            targets = set()
            for entry in z.infolist():
                rel = train_zip_member(entry.filename)
                if rel is None:
                    continue
                if rel.as_posix().lower() in targets:
                    raise ValueError("duplicate member target")
                targets.add(rel.as_posix().lower())
                if entry.file_size > 50 * 1024 * 1024 or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("oversized or linked ZIP entry")
                selected.append((entry, rel))
            if not selected:
                raise ValueError("author train partition not identified")
            old_path = output / f"download_members_{DATE}.json"
            old = json_read(old_path) if old_path.is_file() else {"entries": []}
            if old.get("entries") and old.get("source_receipt_sha256") != sha(source):
                raise ValueError("resume journal is bound to another author source")
            known = {e["relative_path"]: e for e in old["entries"]}
            for entry, rel in selected:
                path = destination.joinpath(*rel.parts)
                key = rel.as_posix()
                if path.exists():
                    prior = known.get(key)
                    if not prior or sha(path) != prior["sha256"] or prior["archive_crc32"] != entry.CRC:
                        raise ValueError("existing download is unbound or corrupt")
                    result["entries"].append(prior)
                    continue
                path.parent.mkdir(exist_ok=True, parents=True)
                raw = z.read(entry)  # zipfile checks entry CRC; only selected train entries.
                with path.open("xb") as f:
                    f.write(raw)
                row = {"relative_path": key, "archive_member": entry.filename, "size_bytes": len(raw),
                       "archive_crc32": entry.CRC, "sha256": sha(path)}
                result["entries"].append(row)
                # Atomic evolving download journal is the only intentionally replaceable file.
                temp = old_path.with_suffix(".partial")
                temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                temp.replace(old_path)
            result.update(status="AUTHOR_TRAIN_DOWNLOADED", archive_size_bytes=archive.size,
                          metadata_and_selected_entry_bytes_fetched=archive.fetched_bytes)
            temp = old_path.with_suffix(".partial")
            temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temp.replace(old_path)
    except Exception as e:
        result.update(status="STOP_AUTHOR_TRAIN_UNAVAILABLE", error_type=type(e).__name__, http_status=getattr(e, "code", None))
    attempts = len(list(output.glob("download_attempt_*_20261007.json"))) + 1
    write_json(output / f"download_attempt_{attempts}_{DATE}.json", result)
    return result


def verify_sources(source):
    r = json_read(source)
    if r["dataset_revision"] != DATA_REV or r["config_revision"] != CODE_REV or r["class_map"] != {"0": "smoke", "1": "fire"}:
        raise ValueError("author identity mismatch")
    if len(r["files"]) != 3:
        raise ValueError("missing author source snapshots")
    for row in r["files"]:
        if sha(source.parent / row["path"]) != row["sha256"]:
            raise ValueError("source snapshot corrupt")


def parse_labels(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 5 or tokens[0] not in {"0", "1"}:
            raise ValueError("invalid D-Fire class/label")
        vals = [float(v) for v in tokens[1:]]
        if any(not 0 <= v <= 1 for v in vals) or not vals[2] > 0 or not vals[3] > 0:
            raise ValueError("invalid box geometry")
        x, y, w, h = vals
        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            raise ValueError("out of bounds box")
        rows.append((int(tokens[0]), *vals))
    classes = {r[0] for r in rows}
    category = "fire" if 1 in classes else "pure_smoke" if 0 in classes else "background"
    return category, rows


def phash(path):
    # Exactly the official manifest's original DCT pHash protocol (no EXIF transpose).
    import numpy as np
    from PIL import Image
    n = 32
    a, b = np.arange(n, dtype=np.float64)[:, None], np.arange(n, dtype=np.float64)[None, :]
    d = np.cos((np.pi / n) * (b + .5) * a)
    d[0] *= (1 / n) ** .5
    d[1:] *= (2 / n) ** .5
    with Image.open(path) as image:
        image.load()
        pix = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    v = (d @ pix @ d.T)[:8, :8].flatten()
    bits = v >= float(np.median(v[1:]))
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


def components(rows, references):
    """Single linkage, full-component contamination/label conflict quarantine."""
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def join(i, j):
        a, b = root(i), root(j)
        if a != b:
            parents[max(a, b)] = min(a, b)
    # Eight 8-bit bands: distance <=4 necessarily shares at least four bands.
    buckets = {}
    for i, row in enumerate(rows):
        value = int(row["phash64"], 16)
        possible = set()
        for k in range(8):
            possible.update(buckets.get((k, (value >> (k * 8)) & 255), []))
        for j in possible:
            if row["sha256"] == rows[j]["sha256"] or hamming(row["phash64"], rows[j]["phash64"]) <= 4:
                join(i, j)
        for k in range(8):
            buckets.setdefault((k, (value >> (k * 8)) & 255), []).append(i)
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(root(i), []).append(i)
    boundary = []
    for ids in groups.values():
        digests = sorted({rows[i]["sha256"] for i in ids})
        cid = "dfire_pc_" + hashlib.sha256("\n".join(digests).encode()).hexdigest()
        reasons = set()
        categories = {rows[i]["category"] for i in ids}
        if len(categories) > 1:
            reasons.add("component_category_conflict")
        for i in ids:
            reasons.update(filter(None, rows[i].get("quarantine_reasons", "").split(";")))
            for ref in references:
                distance = hamming(rows[i]["phash64"], ref["phash64"])
                if rows[i]["sha256"] == ref["sha256"] or distance <= 4:
                    reasons.add("official_overlap" if ref["kind"] == "official" else "existing_training_overlap")
                elif distance <= 8:
                    boundary.append({"file_name": rows[i]["file_name"], "component_id": cid,
                                     "image_sha256": rows[i]["sha256"], "reference_sha256": ref["sha256"],
                                     "reference_file_name": ref["file_name"], "reference_kind": ref["kind"], "distance": distance,
                                     "decision": "pending", "reviewer": "", "evidence": ""})
                    reasons.add("borderline_pending_review")
        for i in ids:
            rows[i].update(component_id=cid, component_size=len(ids), quarantine_reasons=";".join(sorted(reasons)), training_allowed=0)
    return rows, boundary


def audit(output, official_manifest, existing_train_manifests):
    from PIL import Image
    safe_path(output)
    source = output / "sources" / f"author_source_receipt_{DATE}.json"
    verify_sources(source)
    download = json_read(output / f"download_members_{DATE}.json")
    if download.get("status") != "AUTHOR_TRAIN_DOWNLOADED" or download.get("partition") != "train" or download.get("selection_policy") != "author_train_only" or download["source_receipt_sha256"] != sha(source):
        raise ValueError("download is not bound to author train")
    root = output / "author_train"
    references = []
    for kind, path in [("official", official_manifest), *[("existing_train", p) for p in existing_train_manifests]]:
        safe_path(path)
        for row in csv_read(path):
            if kind != "official" and row.get("split", "train") != "train":
                raise ValueError("non-training reference manifest rejected")
            references.append({"kind": kind, "file_name": row["file_name"], "sha256": row["sha256"], "phash64": row["phash64"]})
    entries = {e["relative_path"]: e for e in download["entries"]}
    rows = []
    for rel, member in sorted(entries.items()):
        safe_path(root / rel)
        if train_zip_member("train/" + rel) is None:
            raise ValueError("unexpected download manifest path")
        path = root / rel
        if sha(path) != member["sha256"] or path.stat().st_size != member["size_bytes"]:
            raise ValueError("corrupt downloaded member")
        if not rel.startswith("images/"):
            continue
        label_rel = "labels/" + Path(rel).stem + ".txt"
        if label_rel not in entries:
            raise ValueError("missing train label")
        category, boxes = parse_labels(root / label_rel)
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            exif_orientation = image.getexif().get(274, 1)
        rows.append({"file_name": Path(rel).name, "image_path": str(path), "label_path": str(root / label_rel),
                     "label_sha256": entries[label_rel]["sha256"], "sha256": member["sha256"], "phash64": phash(path),
                     "width": width, "height": height, "category": category, "image_label": int(category == "fire"),
                     "n_fire_boxes": sum(b[0] == 1 for b in boxes), "n_smoke_boxes": sum(b[0] == 0 for b in boxes),
                     "quarantine_reasons": "exif_rotated_bbox_unverified" if exif_orientation != 1 else ""})
    # Reject casefold/stem collisions; labels may otherwise be paired ambiguously.
    if len({Path(r["file_name"]).stem.casefold() for r in rows}) != len(rows):
        raise ValueError("image filename/stem collision")
    rows, boundary = components(rows, references)
    directory = output / "audit"
    directory.mkdir(exist_ok=False)
    write_csv(directory / f"audit_members_{DATE}.csv", rows, list(rows[0]) if rows else ["file_name"])
    write_csv(directory / f"borderline_review_{DATE}.csv", boundary, ["file_name", "component_id", "image_sha256", "reference_sha256", "reference_file_name", "reference_kind", "distance", "decision", "reviewer", "evidence"])
    review = [{**r, "visual_category": "pending", "reviewer": "", "evidence": "", "reviewed_image_sha256": ""} for r in rows if not r["quarantine_reasons"] or r["quarantine_reasons"] == "borderline_pending_review"]
    fields = [*list(rows[0]), "visual_category", "reviewer", "evidence", "reviewed_image_sha256"] if rows else ["file_name"]
    write_csv(directory / f"visual_review_queue_{DATE}.csv", review, fields)
    summary = {"status": "REVIEW_REQUIRED", "n_author_train_images": len(rows), "official_manifest_path": str(official_manifest), "official_manifest_sha256": sha(official_manifest),
               "existing_training_references": [{"path": str(p), "sha256": sha(p)} for p in existing_train_manifests],
               "author_source_receipt_sha256": sha(source), "download_manifest_sha256": sha(output / f"download_members_{DATE}.json"),
               "audit_manifest_sha256": sha(directory / f"audit_members_{DATE}.csv"),
               "borderline_manifest_sha256": sha(directory / f"borderline_review_{DATE}.csv"),
               "quarantined_images": sum(bool(r["quarantine_reasons"]) for r in rows), "borderline_pairs": len(boundary),
               "official_labels_modified": False, "all_near_duplicates_guaranteed_removed": False}
    write_json(directory / f"audit_summary_{DATE}.json", summary)
    return summary


def select_reviewed(rows, review, targets=TARGETS):
    seen = set()
    approved = {}
    blocked_components = set()
    by_name = {r["file_name"]: r for r in rows}
    for observation in review:
        name = observation["file_name"]
        if name in seen or name not in by_name:
            raise ValueError("duplicate or extra visual review member")
        seen.add(name)
        row = by_name[name]
        if observation.get("reviewed_image_sha256") != row["sha256"]:
            raise ValueError("unbound visual observation")
        category = observation.get("visual_category", "pending")
        if category not in {"fire", "pure_smoke", "background", "uncertain", "pending"}:
            raise ValueError("invalid visual category")
        if category in {"uncertain", "pending"}:
            if category == "uncertain":
                blocked_components.add(row["component_id"])
            continue
        if not observation.get("reviewer") or not observation.get("evidence"):
            raise ValueError("missing visual review evidence")
        if category != row["category"] or row["quarantine_reasons"]:
            blocked_components.add(row["component_id"])
            continue  # Never use observations to relabel the imported annotation.
        cid = row["component_id"]
        approved.setdefault(cid, []).append({**row, "visual_reviewer": observation["reviewer"], "visual_evidence": observation["evidence"]})
    selected = []
    counts = {}
    for category, target in targets.items():
        representatives = [min(group, key=lambda r: (r["sha256"], r["file_name"])) for cid, group in approved.items() if cid not in blocked_components and group[0]["category"] == category]
        representatives.sort(key=lambda r: (hashlib.sha256(("dfire-20261007\0" + r["component_id"]).encode()).hexdigest(), r["component_id"]))
        counts[category] = len(representatives)
        selected.extend(representatives[:target])
    ready = all(counts[k] >= v for k, v in targets.items())
    return ready, counts, selected if ready else []


def resolve_borderline(rows, pairs, decisions):
    expected = {(p["file_name"], p["reference_file_name"], p["reference_kind"]): p for p in pairs}
    supplied = {}
    for d in decisions:
        key = (d["file_name"], d["reference_file_name"], d["reference_kind"])
        if key not in expected or key in supplied:
            raise ValueError("extra or duplicate borderline decision")
        p = expected[key]
        if d.get("image_sha256") != p["image_sha256"] or d.get("reference_sha256") != p["reference_sha256"] or d.get("component_id") != p["component_id"]:
            raise ValueError("borderline observation hash/member mismatch")
        if d.get("decision") not in {"distinct", "same_source", "uncertain", "pending"}:
            raise ValueError("invalid borderline decision")
        if d["decision"] == "distinct" and (not d.get("reviewer") or not d.get("evidence")):
            raise ValueError("unexplained borderline release")
        supplied[key] = d
    component_keys = {}
    for key, p in expected.items():
        component_keys.setdefault(p["component_id"], []).append(key)
    clear = {cid for cid, keys in component_keys.items() if all(k in supplied and supplied[k]["decision"] == "distinct" for k in keys)}
    result = []
    for row in rows:
        r = dict(row)
        if r["component_id"] in clear:
            r["quarantine_reasons"] = ";".join(s for s in r["quarantine_reasons"].split(";") if s != "borderline_pending_review")
        result.append(r)
    return result


def release(output, review_path, borderline_path=None):
    safe_path(review_path)
    source = output / "sources" / f"author_source_receipt_{DATE}.json"
    verify_sources(source)
    summary = json_read(output / "audit" / f"audit_summary_{DATE}.json")
    if summary["author_source_receipt_sha256"] != sha(source) or summary["download_manifest_sha256"] != sha(output / f"download_members_{DATE}.json") or summary["audit_manifest_sha256"] != sha(output / "audit" / f"audit_members_{DATE}.csv"):
        raise ValueError("audit provenance corrupt")
    if sha(Path(summary["official_manifest_path"])) != summary["official_manifest_sha256"] or any(sha(Path(r["path"])) != r["sha256"] for r in summary["existing_training_references"]):
        raise ValueError("cross-corpus reference manifest changed")
    rows = csv_read(output / "audit" / f"audit_members_{DATE}.csv")
    if borderline_path:
        safe_path(borderline_path)
        pair_path = output / "audit" / f"borderline_review_{DATE}.csv"
        if sha(pair_path) != summary["borderline_manifest_sha256"]:
            raise ValueError("borderline source manifest corrupt")
        rows = resolve_borderline(rows, csv_read(pair_path), csv_read(borderline_path))
    # Recheck every downloaded image/label before release; damaged cache is never approved.
    for r in rows:
        if sha(Path(r["image_path"])) != r["sha256"] or sha(Path(r["label_path"])) != r["label_sha256"]:
            raise ValueError("raw member corrupt at release")
    ready, counts, selected = select_reviewed(rows, csv_read(review_path))
    directory = output / "release"
    directory.mkdir(exist_ok=False)
    result = {"status": "EXTERNAL_DATA_READY" if ready else "STOP_EXTERNAL_DATA_READY", "targets": TARGETS,
              "eligible_reviewed_components": counts, "selected_count": len(selected), "source_partition": "author_train",
              "review_sha256": sha(review_path), "audit_manifest_sha256": sha(output / "audit" / f"audit_members_{DATE}.csv"),
              "borderline_decisions_sha256": sha(borderline_path) if borderline_path else None,
              "training_started": False, "evaluation_images_used": False, "official_labels_modified": False}
    if ready:
        for row in selected:
            row["training_allowed"] = 1
        manifest = directory / f"dfire_author_train_allowlist_{DATE}.csv"
        write_csv(manifest, selected, list(selected[0]))
        result["manifest_sha256"] = sha(manifest)
    write_json(directory / f"data_readiness_{DATE}.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sources", "download-train", "audit", "release"])
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--official-manifest", type=Path, default=Path("data/n3_20260820/official1100_grouped_folds.csv"))
    p.add_argument("--existing-train-manifest", action="append", type=Path, default=[])
    p.add_argument("--review", type=Path)
    p.add_argument("--borderline-review", type=Path, help="dated, separately saved visual duplicate adjudication CSV")
    args = p.parse_args()
    safe_path(args.output)
    if args.stage == "sources":
        r = sources(args.output)
    elif args.stage == "download-train":
        r = download_train(args.output)
    elif args.stage == "audit":
        r = audit(args.output, args.official_manifest, args.existing_train_manifest)
    else:
        if args.review is None:
            p.error("release requires --review")
        r = release(args.output, args.review, args.borderline_review)
    # Only a compact status; source receipts may contain public share links.
    print(json.dumps({"stage": args.stage, "status": r["status"], "selected_count": r.get("selected_count", 0)}))
    return 20 if r["status"].startswith("STOP_") else 0


if __name__ == "__main__":
    raise SystemExit(main())
