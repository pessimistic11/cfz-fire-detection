from __future__ import annotations

import csv
from pathlib import Path


QUEUE = Path("data/dfs_reliability_20260829/semantic_review/semantic_review_queue.csv")
OUTPUT = Path("data/dfs_reliability_20260829/semantic_review/dfs_semantic_decisions_round1.csv")

# Visual review of all 16 Q1 contact sheets on 2026-08-29.  These IDs contain
# visible flame under the competition's image-level definition and therefore
# must never be released as negative training examples.
VISIBLE_FIRE_IDS = {
    "dfs_neg_0001", "dfs_neg_0002", "dfs_neg_0003", "dfs_neg_0004", "dfs_neg_0005",
    "dfs_neg_0006", "dfs_neg_0007", "dfs_neg_0008", "dfs_neg_0009", "dfs_neg_0010",
    "dfs_neg_0011", "dfs_neg_0013", "dfs_neg_0014", "dfs_neg_0015", "dfs_neg_0016",
    "dfs_neg_0017", "dfs_neg_0018", "dfs_neg_0019", "dfs_neg_0020", "dfs_neg_0023",
    "dfs_neg_0024", "dfs_neg_0025", "dfs_neg_0026", "dfs_neg_0027", "dfs_neg_0028",
    "dfs_neg_0029", "dfs_neg_0030", "dfs_neg_0031", "dfs_neg_0032", "dfs_neg_0033",
    "dfs_neg_0034", "dfs_neg_0036", "dfs_neg_0037", "dfs_neg_0039", "dfs_neg_0041",
    "dfs_neg_0042", "dfs_neg_0043", "dfs_neg_0046", "dfs_neg_0048", "dfs_neg_0049",
    "dfs_neg_0056", "dfs_neg_0057", "dfs_neg_0058", "dfs_neg_0059", "dfs_neg_0061",
    "dfs_neg_0064", "dfs_neg_0066", "dfs_neg_0067", "dfs_neg_0072", "dfs_neg_0073",
    "dfs_neg_0075", "dfs_neg_0122", "dfs_neg_0126", "dfs_neg_0127", "dfs_neg_0130",
    "dfs_neg_0135", "dfs_neg_0147", "dfs_neg_0148", "dfs_neg_0150", "dfs_neg_0151",
    "dfs_neg_0152", "dfs_neg_0153", "dfs_neg_0154", "dfs_neg_0171", "dfs_neg_0176",
    "dfs_neg_0177", "dfs_neg_0178", "dfs_neg_0181", "dfs_neg_0182", "dfs_neg_0184",
    "dfs_neg_0188", "dfs_neg_0189", "dfs_neg_0190", "dfs_neg_0191", "dfs_neg_0192",
    "dfs_neg_0194", "dfs_neg_0206", "dfs_neg_0208", "dfs_neg_0214", "dfs_neg_0216",
    "dfs_neg_0427",
}

# Contact-sheet resolution or smoke/illumination makes these unsafe to release.
UNCERTAIN_IDS = {
    "dfs_neg_0022", "dfs_neg_0035", "dfs_neg_0038", "dfs_neg_0040", "dfs_neg_0051",
    "dfs_neg_0054", "dfs_neg_0068", "dfs_neg_0069", "dfs_neg_0071", "dfs_neg_0079",
    "dfs_neg_0101", "dfs_neg_0137", "dfs_neg_0146", "dfs_neg_0167", "dfs_neg_0193",
    "dfs_neg_0203", "dfs_neg_0204",
}

# This item is a physical/paper house model with no visible smoke or flame.
CLEAR_NONFIRE_IDS = {"dfs_neg_0144"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    rows = [row for row in read_rows(QUEUE) if row["semantic_tier"] == "Q1_smoke_boundary"]
    q1_ids = {row["review_id"] for row in rows}
    explicit = VISIBLE_FIRE_IDS | UNCERTAIN_IDS | CLEAR_NONFIRE_IDS
    missing = sorted(explicit - q1_ids)
    if missing:
        raise RuntimeError(f"round1 contains IDs outside Q1: {missing}")
    if len(rows) != 183 or len(q1_ids) != 183:
        raise RuntimeError(f"expected 183 unique Q1 rows, got {len(rows)} / {len(q1_ids)}")

    fields = (
        "review_id", "file_name", "semantic_tier", "manual_decision",
        "manual_confidence", "manual_notes",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["review_id"]):
            review_id = row["review_id"]
            if review_id in VISIBLE_FIRE_IDS:
                decision = "exclude_visible_fire"
                confidence = "high"
                notes = "visible flame observed in Q1 contact-sheet visual review"
            elif review_id in UNCERTAIN_IDS:
                decision = "exclude_uncertain"
                confidence = "medium"
                notes = "possible small/distant flame or illumination ambiguity; conservative quarantine"
            elif review_id in CLEAR_NONFIRE_IDS:
                decision = "approved_clear_nonfire"
                confidence = "high"
                notes = "no smoke or visible flame; non-fire physical/paper scene"
            else:
                decision = "approved_pure_smoke"
                confidence = "medium"
                notes = "smoke/steam/residual-smoke scene with no visible flame in Q1 contact-sheet review"
            writer.writerow(
                {
                    "review_id": review_id,
                    "file_name": row["file_name"],
                    "semantic_tier": row["semantic_tier"],
                    "manual_decision": decision,
                    "manual_confidence": confidence,
                    "manual_notes": notes,
                }
            )

    print(
        {
            "rows": len(rows),
            "exclude_visible_fire": len(VISIBLE_FIRE_IDS),
            "exclude_uncertain": len(UNCERTAIN_IDS),
            "approved_clear_nonfire": len(CLEAR_NONFIRE_IDS),
            "approved_pure_smoke": len(rows) - len(explicit),
            "output": str(OUTPUT),
        }
    )


if __name__ == "__main__":
    main()
