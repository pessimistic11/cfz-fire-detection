from __future__ import annotations

import csv
from pathlib import Path


QUEUE = Path("data/dfs_reliability_20260829/semantic_review/semantic_review_queue.csv")
ROUND2 = Path("data/dfs_reliability_20260829/semantic_review/dfs_semantic_decisions_round2.csv")
OUTPUT = Path("data/dfs_reliability_20260829/semantic_review/dfs_semantic_decisions_round3.csv")

# Full visual review of all 42 Q3 contact sheets on 2026-08-29.
VISIBLE_FIRE_IDS = {"dfs_neg_0050"}
UNCERTAIN_IDS = {
    "dfs_neg_0143",
    "dfs_neg_0404",
    "dfs_neg_0409",
    "dfs_neg_0415",
    "dfs_neg_0689",
    "dfs_neg_1138",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    queue = read_rows(QUEUE)
    q3_rows = [row for row in queue if row["semantic_tier"] == "Q3_low_risk_other"]
    q3_ids = {row["review_id"] for row in q3_rows}
    if len(q3_rows) != 501 or len(q3_ids) != 501:
        raise RuntimeError(f"expected 501 unique Q3 rows, got {len(q3_rows)} / {len(q3_ids)}")
    if (VISIBLE_FIRE_IDS | UNCERTAIN_IDS) - q3_ids:
        raise RuntimeError("round3 exception ID is outside Q3")
    if VISIBLE_FIRE_IDS & UNCERTAIN_IDS:
        raise RuntimeError("round3 visible-fire and uncertain sets overlap")

    prior = read_rows(ROUND2)
    prior_ids = {row["review_id"] for row in prior}
    if len(prior) != 724 or len(prior_ids) != 724:
        raise RuntimeError("round2 must contain exactly 724 unique rows")
    if prior_ids & q3_ids:
        raise RuntimeError("round2 and Q3 decisions overlap")

    additions: list[dict[str, str]] = []
    for row in q3_rows:
        review_id = row["review_id"]
        if review_id in VISIBLE_FIRE_IDS:
            decision = "exclude_visible_fire"
            confidence = "high"
            notes = "visible flame observed in full Q3 contact-sheet visual review"
        elif review_id in UNCERTAIN_IDS:
            decision = "exclude_uncertain"
            confidence = "medium"
            notes = "extreme darkness, blur, or color wash prevents reliable fire/nonfire judgment"
        else:
            decision = "approved_clear_nonfire"
            confidence = "high"
            notes = "no visible flame in full Q3 contact-sheet review; valid nonfire/distractor"
        additions.append(
            {
                "review_id": review_id,
                "file_name": row["file_name"],
                "semantic_tier": row["semantic_tier"],
                "manual_decision": decision,
                "manual_confidence": confidence,
                "manual_notes": notes,
            }
        )

    rows = sorted(prior + additions, key=lambda row: row["review_id"])
    if len(rows) != 1225 or len(rows) != len({row["review_id"] for row in rows}):
        raise RuntimeError("combined round3 decisions must contain 1225 unique rows")
    fields = (
        "review_id",
        "file_name",
        "semantic_tier",
        "manual_decision",
        "manual_confidence",
        "manual_notes",
    )
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(
        {
            "rows": len(rows),
            "q3_approved": len(q3_rows) - len(VISIBLE_FIRE_IDS) - len(UNCERTAIN_IDS),
            "q3_visible_fire": len(VISIBLE_FIRE_IDS),
            "q3_uncertain": len(UNCERTAIN_IDS),
            "output": str(OUTPUT),
        }
    )


if __name__ == "__main__":
    main()
