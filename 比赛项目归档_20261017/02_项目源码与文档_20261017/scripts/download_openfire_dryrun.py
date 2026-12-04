"""Dry-run: pull 100 samples from pyronear/openfire and report download metrics.

Goal: gauge URL stability, typical file sizes, opt-out / dead-link rate
BEFORE committing to a full 7935-image download.

Layout:
    F:/AI/fire_project/external/openfire/dryrun/{split}/{label}/<basename>
    F:/AI/fire_project/external/openfire/dryrun/summary.json
    F:/AI/fire_project/external/openfire/dryrun/failures.csv

NOT used as training data; only as a feasibility probe. Will be deleted
after full-download decision.

Why dryrun/ instead of tmp/: we want to keep results together with the
intake plan so future audits can see what we measured before committing.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq
import requests

DRYRUN_ROOT = Path("F:/AI/fire_project/external/openfire/dryrun")
SUMMARY_PATH = DRYRUN_ROOT / "summary.json"
FAILURES_PATH = DRYRUN_ROOT / "failures.csv"

N_TRAIN = 60
N_VAL = 40
MAX_WORKERS = 32
TIMEOUT_S = 10
MAX_RETRIES = 2
MIN_BYTES = 1024  # anything smaller = corrupt / placeholder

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


def fetch_one(rec: dict, dest_dir: Path) -> tuple[str, str, int, str]:
    """Return (image_url, status, bytes, final_path_or_reason)."""
    label = "1" if rec["is_wildfire"] else "0"
    split = rec["_split"]
    fn = safe_basename(rec["image_url"])
    fp = dest_dir / split / label / fn
    fp.parent.mkdir(parents=True, exist_ok=True)

    # dedupe within dir if same basename already downloaded
    if fp.exists() and fp.stat().st_size >= MIN_BYTES:
        return rec["image_url"], "skip", fp.stat().st_size, str(fp)

    last_err = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.get(
                rec["image_url"],
                timeout=TIMEOUT_S,
                headers={"User-Agent": UA, "Accept": "image/*,*/*;q=0.8"},
                stream=True,
            )
            if r.status_code == 200:
                data = r.content
                if len(data) >= MIN_BYTES:
                    fp.write_bytes(data)
                    return rec["image_url"], "ok", len(data), str(fp)
                last_err = f"tiny({len(data)})"
            else:
                last_err = f"http{r.status_code}"
        except Exception as e:
            last_err = type(e).__name__
        time.sleep(0.3 * (attempt + 1))
    return rec["image_url"], "fail", 0, last_err


def _load_openfire_index() -> tuple[list[dict], list[dict]]:
    """Download JSON index files directly via huggingface_hub (no `datasets` dep).

    HF schema for ``data/openfire_{train,val}.json``::

        {"0": [url, url, ...],   # negatives (is_wildfire=False)
         "1": [url, url, ...]}   # positives (is_wildfire=True)

    Returns (train_records, val_records). Each record is a dict with
    ``image_url`` (str) and ``is_wildfire`` (bool).
    """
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


def main() -> int:
    DRYRUN_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"[dryrun] loading OpenFire parquet index from HF", flush=True)
    train_records, val_records = _load_openfire_index()

    records = []
    for r in train_records[:N_TRAIN]:
        records.append({**r, "_split": "train"})
    for r in val_records[:N_VAL]:
        records.append({**r, "_split": "val"})

    print(f"[dryrun] attempting {len(records)} downloads ({MAX_WORKERS} workers)", flush=True)
    t0 = time.time()
    results: list[tuple[str, str, int, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_one, rec, DRYRUN_ROOT): rec for rec in records}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 10 == 0 or i == len(records):
                print(f"[dryrun] {i}/{len(records)}", flush=True)
    elapsed = time.time() - t0

    # Stats
    by_status: dict[str, int] = {}
    size_ok: list[int] = []
    by_domain: dict[str, dict[str, int]] = {}
    failures: list[tuple[str, str, str]] = []
    for url, status, nbytes, info in results:
        by_status[status] = by_status.get(status, 0) + 1
        if status == "ok":
            size_ok.append(nbytes)
        domain = urlparse(url).netloc or "?"
        by_domain.setdefault(domain, {"total": 0, "ok": 0, "fail": 0})
        by_domain[domain]["total"] += 1
        if status in ("ok", "skip"):
            by_domain[domain]["ok"] += 1
        else:
            by_domain[domain]["fail"] += 1
        if status == "fail":
            failures.append((url, status, info))

    summary = {
        "n_attempted": len(records),
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "elapsed_s": round(elapsed, 1),
        "by_status": by_status,
        "success_rate_pct": round(100 * (by_status.get("ok", 0) + by_status.get("skip", 0)) / len(records), 1),
        "size_bytes": {
            "min": min(size_ok) if size_ok else None,
            "max": max(size_ok) if size_ok else None,
            "mean": round(sum(size_ok) / len(size_ok)) if size_ok else None,
        },
        "domains_top10": sorted(
            ({"domain": d, **c, "fail_rate": round(100 * c["fail"] / c["total"], 1)}
             for d, c in by_domain.items()),
            key=lambda x: -x["total"],
        )[:10],
        "domain_count": len(by_domain),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    with FAILURES_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_url", "status", "reason"])
        w.writerows(failures)

    print("\n[dryrun] SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[dryrun] wrote {SUMMARY_PATH}")
    print(f"[dryrun] wrote {FAILURES_PATH} ({len(failures)} failures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())