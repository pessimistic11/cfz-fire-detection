"""Full download: pull all ~7935 images from pyronear/openfire.

Layout:
    F:/AI/fire_project/external/openfire/images/{train,val}/{0,1}/<basename>
    F:/AI/fire_project/external/openfire/full/summary.json
    F:/AI/fire_project/external/openfire/full/failures.csv
    F:/AI/fire_project/external/openfire/full/progress.jsonl   # one line per attempt, append-only

Estimated: ~5500 successful downloads (70% rate from dry-run), ~3.4 GB on disk,
~50 minutes wall time at 32 workers.

Resume behavior: a record is skipped if its target file already exists with
>= MIN_BYTES. progress.jsonl is append-only for audit; resumption reads it
to detect already-recorded (ok|fail) entries and short-circuits.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path("F:/AI/fire_project/external/openfire")
IMG_DIR = ROOT / "images"
LOG_DIR = ROOT / "full"
PROGRESS_PATH = LOG_DIR / "progress.jsonl"
SUMMARY_PATH = LOG_DIR / "summary.json"
FAILURES_PATH = LOG_DIR / "failures.csv"

MAX_WORKERS = 32
TIMEOUT_S = 10
MAX_RETRIES = 2
MIN_BYTES = 1024  # smaller than this = placeholder, treat as fail

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def safe_basename(url: str, max_len: int = 80) -> str:
    path = urlparse(url).path
    name = os.path.basename(path) or "img"
    if len(name) > max_len:
        stem, _, ext = name.rpartition(".")
        if ext and len(ext) <= 5:
            name = stem[: max_len - len(ext) - 1] + "." + ext
        else:
            name = name[:max_len]
    return name


def unique_fp(dest_dir: Path, split: str, label: str, url: str) -> Path:
    """Return a unique target path. If basename collides with an existing file
    from a different URL, append an 8-char sha1(url) suffix to disambiguate.
    """
    base = safe_basename(url)
    fp = dest_dir / split / label / base
    if not fp.exists():
        return fp
    # collision: append hash
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    stem, _, ext = base.rpartition(".")
    if ext and len(ext) <= 5:
        new_name = f"{stem}__{h}.{ext}"
    else:
        new_name = f"{base}__{h}"
    return dest_dir / split / label / new_name


def fetch_one(rec: dict) -> dict:
    """Return dict {url, split, label, status, bytes, fp_or_reason}."""
    label = "1" if rec["is_wildfire"] else "0"
    split = rec["_split"]
    fp = unique_fp(IMG_DIR, split, label, rec["image_url"])
    fp.parent.mkdir(parents=True, exist_ok=True)

    if fp.exists() and fp.stat().st_size >= MIN_BYTES:
        return {"url": rec["image_url"], "split": split, "label": label,
                "status": "skip", "bytes": fp.stat().st_size, "fp": str(fp)}

    last_err = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.get(
                rec["image_url"],
                timeout=TIMEOUT_S,
                headers={"User-Agent": UA, "Accept": "image/*,*/*;q=0.8"},
            )
            if r.status_code == 200:
                data = r.content
                if len(data) >= MIN_BYTES:
                    fp.write_bytes(data)
                    return {"url": rec["image_url"], "split": split, "label": label,
                            "status": "ok", "bytes": len(data), "fp": str(fp)}
                last_err = f"tiny({len(data)})"
            else:
                last_err = f"http{r.status_code}"
        except Exception as e:
            last_err = type(e).__name__
        time.sleep(0.3 * (attempt + 1))
    return {"url": rec["image_url"], "split": split, "label": label,
            "status": "fail", "bytes": 0, "fp": last_err}


def _load_openfire_index() -> tuple[list[dict], list[dict]]:
    """See download_openfire_dryrun.py for schema details."""
    from huggingface_hub import hf_hub_download

    def _load_one(filename: str) -> list[dict]:
        path = hf_hub_download(
            repo_id="pyronear/openfire",
            repo_type="dataset",
            filename=filename,
        )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out: list[dict] = []
        for label_str, urls in data.items():
            is_fire = bool(int(label_str))
            for u in urls:
                out.append({"image_url": u, "is_wildfire": is_fire})
        return out

    train = _load_one("data/openfire_train.json")
    val = _load_one("data/openfire_val.json")
    return train, val


def _load_progress() -> dict[str, dict]:
    """Map image_url -> last recorded result. Lets us skip already-tried records on resume."""
    if not PROGRESS_PATH.exists():
        return {}
    out: dict[str, dict] = {}
    with PROGRESS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[rec["url"]] = rec
            except Exception:
                continue
    return out


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.touch(exist_ok=True)

    print(f"[full] loading OpenFire JSON index from HF", flush=True)
    train_records, val_records = _load_openfire_index()
    records = []
    for r in train_records:
        records.append({**r, "_split": "train"})
    for r in val_records:
        records.append({**r, "_split": "val"})

    # Resume: skip URLs we already have a recorded outcome for
    prior = _load_progress()
    todo = [r for r in records if r["image_url"] not in prior]
    skipped_prior = len(records) - len(todo)
    print(f"[full] total records: {len(records)} | already logged: {skipped_prior} | to do: {len(todo)}",
          flush=True)
    print(f"[full] workers: {MAX_WORKERS} | timeout: {TIMEOUT_S}s | retries: {MAX_RETRIES}", flush=True)

    if not todo:
        print("[full] nothing to do, summary will be regenerated from progress.jsonl", flush=True)
        _write_summary(records, t0_offset=0)
        return 0

    t0 = time.time()
    with PROGRESS_PATH.open("a", encoding="utf-8") as logf:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(fetch_one, rec): rec for rec in todo}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                logf.write(json.dumps(res, ensure_ascii=False) + "\n")
                logf.flush()
                done += 1
                if done % 100 == 0 or done == len(todo):
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1)
                    eta_s = (len(todo) - done) / max(rate, 0.01)
                    print(f"[full] {done}/{len(todo)} | {rate:.2f}/s | ETA {eta_s:.0f}s",
                          flush=True)

    _write_summary(records, t0_offset=skipped_prior)
    return 0


def _write_summary(all_records: list[dict], t0_offset: int) -> None:
    """Rebuild summary.json + failures.csv from progress.jsonl."""
    if not PROGRESS_PATH.exists():
        return
    by_status: dict[str, int] = {}
    size_ok: list[int] = []
    by_domain: dict[str, dict[str, int]] = {}
    by_split_label: dict[tuple[str, str], dict[str, int]] = {}
    failures: list[dict] = []
    with PROGRESS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            st = r["status"]
            by_status[st] = by_status.get(st, 0) + 1
            if st in ("ok", "skip"):
                size_ok.append(r["bytes"])
            domain = urlparse(r["url"]).netloc or "?"
            by_domain.setdefault(domain, {"total": 0, "ok": 0, "fail": 0})
            by_domain[domain]["total"] += 1
            if st in ("ok", "skip"):
                by_domain[domain]["ok"] += 1
            else:
                by_domain[domain]["fail"] += 1
            key = (r["split"], r["label"])
            by_split_label.setdefault(key, {"total": 0, "ok": 0})
            by_split_label[key]["total"] += 1
            if st in ("ok", "skip"):
                by_split_label[key]["ok"] += 1
            if st == "fail":
                failures.append(r)

    summary = {
        "n_attempted": len(all_records),
        "by_status": by_status,
        "success_rate_pct": round(100 * (by_status.get("ok", 0) + by_status.get("skip", 0)) / max(len(all_records), 1), 1),
        "size_bytes": {
            "min": min(size_ok) if size_ok else None,
            "max": max(size_ok) if size_ok else None,
            "mean": round(sum(size_ok) / len(size_ok)) if size_ok else None,
            "total_mb": round(sum(size_ok) / 1024 / 1024, 1) if size_ok else 0,
        },
        "by_split_label": {f"{s}_{l}": c for (s, l), c in sorted(by_split_label.items())},
        "domain_count": len(by_domain),
        "domains_top20_by_failure": sorted(
            ({"domain": d, **c, "fail_rate": round(100 * c["fail"] / c["total"], 1)}
             for d, c in by_domain.items() if c["fail"] > 0),
            key=lambda x: -x["fail"],
        )[:20],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    with FAILURES_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_url", "split", "label", "reason"])
        for r in failures:
            w.writerow([r["url"], r["split"], r["label"], r["fp"]])

    print("\n[full] FINAL SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[full] wrote {SUMMARY_PATH}")
    print(f"[full] wrote {FAILURES_PATH} ({len(failures)} failures)")
    print(f"[full] images at {IMG_DIR}")


if __name__ == "__main__":
    sys.exit(main())