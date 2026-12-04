"""A43: choose night frames for one Bristol node from the metadata CSV.

Rule frozen before fetching: keep rows with the node's serial and daynight == 1,
then take evenly spaced ranks over the chronological night sequence. The chosen
rows keep their timestamps so the sample can be audited; the frames themselves are
fetched by a42 and labelled after scoring.
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    with open(args.csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("serial") != args.node:
                continue
            if not row.get("image_name"):
                continue
            if str(row.get("daynight", "")).strip() not in ("1.0", "1"):
                continue
            rows.append(row)
    if len(rows) < args.count:
        raise SystemExit(f"only {len(rows)} night rows for {args.node}")

    ranks = sorted({round(i * (len(rows) - 1) / max(1, args.count - 1))
                    for i in range(args.count)})
    chosen = [rows[rank] for rank in ranks]
    names = [row["image_name"] for row in chosen]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(names) + "\n", encoding="utf-8")
    receipt = {
        "script": "a43_bristol_select_20261124.py",
        "csv": str(args.csv), "node": args.node,
        "night_rows_total": len(rows),
        "first_night": rows[0]["date"], "last_night": rows[-1]["date"],
        "count": len(chosen), "ranks": ranks,
        "rule": "daynight == 1, evenly spaced ranks over the chronological night sequence",
        "chosen": [{"image_name": row["image_name"], "date": row["date"],
                    "lat": row["lat"], "lon": row["lon"]} for row in chosen],
    }
    (out.parent / f"{args.node}_selection.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("node", "night_rows_total", "first_night", "last_night", "count")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
