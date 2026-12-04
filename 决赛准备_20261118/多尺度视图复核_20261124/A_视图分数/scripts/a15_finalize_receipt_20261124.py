"""A15: finalise the view-cache receipt.

The receipt was regenerated from the journal so that it can bind the cache's own
SHA-256 (B's `view_receipt` requires it). A journal-reuse pass performs no forward,
so its `init_seconds` and `peak_cuda_reserved_mib` describe the regeneration, not
the extraction. This script moves the authoritative extraction numbers from the run
log into an `extraction_run` block and labels the regeneration separately, so the
two are never confused.
"""
import hashlib
import json
import re
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"
LOG = A_ROOT / "logs" / "extract_1200.log"
RECEIPT = OUT / "A_21视图分数回执_20261124.json"
CACHE = OUT / "A_21视图分数_20261124.jsonl"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    text = LOG.read_text(encoding="utf-8")
    matches = re.findall(r"^\{(.*)\}$", text, flags=re.MULTILINE)
    if not matches:
        raise SystemExit("no summary line in the extraction log")
    extraction = json.loads("{" + matches[-1] + "}")

    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    receipt["extraction_run"] = {
        "source": str(LOG),
        "images": extraction["images"],
        "init_seconds": extraction["init_seconds"],
        "forward_seconds_sum": extraction["forward_seconds_sum"],
        "forward_seconds_mean": extraction["forward_seconds_mean"],
        "predicted_fire_at_t0": extraction["predicted_fire_at_t0"],
        "peak_cuda_reserved_mib": extraction["peak_cuda_reserved_mib"],
    }
    receipt["receipt_regeneration"] = {
        "note": "the receipt was rewritten from the per-image journal to bind the cache's "
                "own SHA-256 for B's view_receipt check; no forward was executed, so the "
                "top-level init/peak fields describe regeneration only",
        "forward_seconds_source": "sum of per-image seconds recorded during extraction "
                                  "(identical to extraction_run.forward_seconds_sum)",
    }
    receipt["score_cache_sha256"] = sha256_file(CACHE)
    receipt["score_cache_bytes"] = CACHE.stat().st_size
    receipt["score_cache_lines"] = len(CACHE.read_text(encoding="utf-8").splitlines())
    RECEIPT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"extraction_run": receipt["extraction_run"],
                      "score_cache_sha256": receipt["score_cache_sha256"],
                      "lines": receipt["score_cache_lines"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
