from __future__ import annotations

import csv
from pathlib import Path


QUEUE = Path("data/dfs_reliability_20260829/semantic_review/semantic_review_queue.csv")
ROUND1 = Path("data/dfs_reliability_20260829/semantic_review/dfs_semantic_decisions_round1.csv")
OUTPUT = Path("data/dfs_reliability_20260829/semantic_review/dfs_semantic_decisions_round2.csv")

# Full visual review of all 46 Q2 contact sheets on 2026-08-29.
VISIBLE_FIRE_IDS = {"dfs_neg_0065", "dfs_neg_0215"}
UNCERTAIN_IDS = {"dfs_neg_0053", "dfs_neg_0141", "dfs_neg_0416", "dfs_neg_0445"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    queue = read_rows(QUEUE)
    q2_rows = [row for row in queue if row["semantic_tier"] == "Q2_high_risk_other"]
    q2_ids = {row["review_id"] for row in q2_rows}
    if len(q2_rows) != 541 or len(q2_ids) != 541:
        raise RuntimeError(f"expected 541 unique Q2 rows, got {len(q2_rows)} / {len(q2_ids)}")
    if (VISIBLE_FIRE_IDS | UNCERTAIN_IDS) - q2_ids:
        raise RuntimeError("round2 exception ID is outside Q2")

    prior = read_rows(ROUND1)
    prior_ids = {row["review_id"] for row in prior}
    if len(prior) != 183 or len(prior_ids) != 183:
        raise RuntimeError("round1 must contain exactly 183 unique rows")

    additions: list[dict[str, str]] = []
    for row in q2_rows:
        review_id = row["review_id"]
        if review_id in VISIBLE_FIRE_IDS:
            decision = "exclude_visible_fire"
            confidence = "high"
            notes = "visible flame observed in full Q2 contact-sheet visual review"
        elif review_id in UNCERTAIN_IDS:
            decision = "exclude_uncertain"
            confidence = "medium"
            notes = "distant/low-light fire-like region; conservative quarantine"
        else:
            decision = "approved_clear_nonfire"
            confidence = "high"
            notes = "no visible flame in full Q2 contact-sheet review; hard negative/distractor"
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
    if len(rows) != len({row["review_id"] for row in rows}):
        raise RuntimeError("combined round2 decisions contain duplicate review IDs")
    fields = (
        "review_id", "file_name", "semantic_tier", "manual_decision",
        "manual_confidence", "manual_notes",
    )
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(
        {
            "rows": len(rows),
            "q2_approved": len(q2_rows) - len(VISIBLE_FIRE_IDS) - len(UNCERTAIN_IDS),
            "q2_visible_fire": len(VISIBLE_FIRE_IDS),
            "q2_uncertain": len(UNCERTAIN_IDS),
            "output": str(OUTPUT),
        }
    )


if __name__ == "__main__":
    main()
