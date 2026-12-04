"""Package-plan vs assembled-release checker (stdlib; CPU only; no network).

Verifies a planned external-package layout (the 对外清单) against an assembled
directory before the package SHA / anonymity audit are finalized:

- plan member rel paths unique and no case-insensitive collisions (Windows-safe);
- every file member present, with sha256 verified when declared;
- every tree member present, with expected file count verified when declared;
- no unexpected files inside the package root (missing/extra detection);
- optional license-index re-verification (bytes + sha256 per entry).

Members marked "pending" in the plan are reported as PENDING and are not
checked (used while F/N3 assets or the frozen portfolio mirror are not yet
released). Findings never mutate the plan or the package.

Usage:
    python -m scripts.competition_delivery_20261014.package_plan_check \
        --plan PLAN.json --root PACKAGE_DIR --out-dir DIR \
        [--receipt-name package_plan_check_20261014.json] \
        [--license-index LICENSES_INDEX.json --license-root LICENSES_DIR]

Exit codes: 0 pass; 2 problems found; 3 usage error; 1 unexpected.
Receipt is written with exclusive create (never overwrites).
"""
import argparse
import json
import sys
from pathlib import Path

from .delivery_kit import _write_json_exclusive, sha256_file, utc_now_iso


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _walk_files(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = p
    return out


def check_plan(plan: dict, root: Path, license_index: Path = None,
               license_root: Path = None) -> dict:
    problems = []
    checks = {"files_checked": 0, "trees_checked": 0, "pending": [], "info": []}

    members = plan.get("members") or []
    rels = [m["rel"] for m in members]
    seen = {}
    for rel in rels:
        low = rel.lower()
        if low in seen:
            problems.append({"kind": "plan_duplicate_rel",
                             "rel": rel, "detail": "collides with " + seen[low]})
        seen[low] = rel

    actual = _walk_files(root)
    actual_lower = {}
    for rel in actual:
        actual_lower.setdefault(rel.lower(), []).append(rel)
    for low, group in sorted(actual_lower.items()):
        if len(group) > 1:
            problems.append({"kind": "package_case_collision",
                             "rel": low,
                             "detail": "case-insensitive collision: " + ", ".join(sorted(group))})

    covered_prefixes = []
    for m in members:
        rel = m["rel"]
        mtype = m.get("type", "file")
        status = m.get("status", "present")
        if mtype == "tree":
            covered_prefixes.append(rel.rstrip("/") + "/")
        else:
            covered_prefixes.append(rel)
        if status == "pending":
            checks["pending"].append(rel)
            if rel in actual or any(k.startswith(covered_prefixes[-1]) for k in actual):
                checks["info"].append({"kind": "pending_member_has_files",
                                       "rel": rel,
                                       "detail": "files present although plan marks pending"})
            continue
        if mtype == "tree":
            checks["trees_checked"] += 1
            count = sum(1 for k in actual if k.startswith(covered_prefixes[-1]))
            if count == 0:
                problems.append({"kind": "missing_tree", "rel": rel, "detail": "no files"})
            exp = m.get("expected_files")
            if exp is not None and count != exp:
                problems.append({"kind": "tree_count_mismatch", "rel": rel,
                                 "detail": "expected %s files, found %d" % (exp, count)})
        else:
            checks["files_checked"] += 1
            if rel not in actual:
                problems.append({"kind": "missing_file", "rel": rel, "detail": ""})
                continue
            exp_sha = m.get("sha256")
            if exp_sha:
                got = sha256_file(actual[rel])
                if got != exp_sha:
                    problems.append({"kind": "file_sha_mismatch", "rel": rel,
                                     "detail": "expected %s got %s" % (exp_sha, got)})

    for rel in sorted(actual):
        if not any(rel == pre or rel.startswith(pre) for pre in covered_prefixes):
            problems.append({"kind": "extra_file", "rel": rel,
                             "detail": "not covered by any plan member"})

    lic = None
    if license_index is not None:
        idx = load_json(license_index)
        entries = idx.get("entries") or []
        lic = {"entries": len(entries), "verified": 0, "problems": 0}
        base = license_root if license_root is not None else root
        for e in entries:
            member = e["member"]
            fpath = base / member
            if not fpath.is_file():
                lic["problems"] += 1
                problems.append({"kind": "license_missing", "rel": member, "detail": ""})
                continue
            got_bytes = fpath.stat().st_size
            got_sha = sha256_file(fpath)
            if e.get("bytes") is not None and got_bytes != e["bytes"]:
                lic["problems"] += 1
                problems.append({"kind": "license_bytes_mismatch", "rel": member,
                                 "detail": "expected %s got %s" % (e["bytes"], got_bytes)})
            elif e.get("sha256") and got_sha != e["sha256"]:
                lic["problems"] += 1
                problems.append({"kind": "license_sha_mismatch", "rel": member,
                                 "detail": "expected %s got %s" % (e["sha256"], got_sha)})
            else:
                lic["verified"] += 1

    return {
        "stage": "package_plan_check",
        "utc": utc_now_iso(),
        "plan_path": str(plan.get("_path", "")),
        "plan_sha256": plan.get("_sha256", ""),
        "root": str(root),
        "members_total": len(members),
        "checks": checks,
        "license_index": lic,
        "problems": problems,
        "pass": len(problems) == 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="package_plan_check", description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--receipt-name", default="package_plan_check_20261014.json")
    parser.add_argument("--license-index")
    parser.add_argument("--license-root")
    try:
        args = parser.parse_args(argv)
        plan_path = Path(args.plan)
        root = Path(args.root)
        if not plan_path.is_file():
            print("plan not found: %s" % plan_path, file=sys.stderr)
            return 3
        if not root.is_dir():
            print("package root not found: %s" % root, file=sys.stderr)
            return 3
        plan = load_json(plan_path)
        plan["_path"] = str(plan_path)
        plan["_sha256"] = sha256_file(plan_path)
        receipt = check_plan(plan, root,
                             Path(args.license_index) if args.license_index else None,
                             Path(args.license_root) if args.license_root else None)
        out = Path(args.out_dir) / args.receipt_name
        _write_json_exclusive(out, receipt)
        print(json.dumps({
            "pass": receipt["pass"],
            "members_total": receipt["members_total"],
            "pending": receipt["checks"]["pending"],
            "problems": len(receipt["problems"]),
            "license_index": receipt["license_index"],
            "receipt": str(out),
        }, ensure_ascii=False))
        return 0 if receipt["pass"] else 2
    except SystemExit:
        raise
    except Exception as exc:  # report and fail loudly, never silently pass
        import traceback
        traceback.print_exc()
        print("Unexpected %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
