"""Engineering anchor lists: A31 (recorded plan) and B17 (deterministic selection).

B17 selection rule (fixed before any GPU forward):
- candidates = official-1100 folds rows of the class, excluding every A31 member;
- rank(name) = SHA256(UTF-8("F17|" + file_name));
- take one member per available source family, families in lexicographic order, choosing
  the family's smallest-rank member; then fill the remaining quota in ascending rank order;
- record the full ranking, the picks, and the decoded-orientation/size distribution.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .common import (
    A31_BATCH_GROUPS,
    B17_BATCH_GROUPS,
    B17_NEGATIVE,
    B17_POSITIVE,
    B17_RANK_SALT,
    FOLDS_CSV_PATH,
    InputError,
    TRAIN_IMAGES_FLAT_DIR,
    json_names_sha256,
    sha256_file,
)


def a31_images() -> dict:
    from .protocol_io import load_a31_plan

    plan, plan_sha, names, members = load_a31_plan()
    paths = [TRAIN_IMAGES_FLAT_DIR / name for name in names]
    mismatches = []
    for path, (member_name, member_sha) in zip(paths, members):
        if path.name != member_name:
            raise InputError(f"A31 plan path/name mismatch: {path.name} != {member_name}")
        if not path.is_file():
            raise InputError(f"A31 image missing: {path}")
        if sha256_file(path) != member_sha:
            mismatches.append(member_name)
    if mismatches:
        raise InputError(f"A31 image byte sha mismatches: {mismatches[:5]}")
    return {
        "set": "A31",
        "plan": str(plan["manifest"]) if plan.get("manifest") else None,
        "plan_sha256": plan_sha,
        "images_root": str(TRAIN_IMAGES_FLAT_DIR),
        "count": len(names),
        "batch_groups": list(A31_BATCH_GROUPS),
        "names": names,
        "paths": [str(p) for p in paths],
        "image_shas": {name: sha for (name, sha) in members},
        "names_sha256": json_names_sha256(names),
    }


def _rank(name: str) -> str:
    return hashlib.sha256((B17_RANK_SALT + name).encode("utf-8")).hexdigest()


def b17_selection(folds: list[dict], a31_names: list[str]) -> dict:
    a31 = set(a31_names)
    result: dict = {"set": "B17", "rank_salt": B17_RANK_SALT, "excluded_A31": sorted(a31),
                    "classes": {}, "folds_csv": str(FOLDS_CSV_PATH), "folds_csv_sha256": sha256_file(FOLDS_CSV_PATH)}

    picks_all: list[tuple[str, str]] = []  # (class, name) in final list order
    for label, quota in (("1", B17_POSITIVE), ("0", B17_NEGATIVE)):
        candidates = [row["file_name"] for row in folds
                      if row["label"] == label and row["file_name"] not in a31]
        ranked = sorted(candidates, key=_rank)
        family_of = {row["file_name"]: row["source_family"] for row in folds}
        families: dict[str, list[str]] = {}
        for name in ranked:
            families.setdefault(family_of[name], []).append(name)
        family_picks: list[dict] = []
        picked: list[str] = []
        for family in sorted(families):
            pick = families[family][0]  # smallest rank within the family
            family_picks.append({"family": family, "file_name": pick, "rank": _rank(pick)})
            picked.append(pick)
        remaining = [name for name in ranked if name not in set(picked)]
        fill: list[dict] = []
        for name in remaining:
            if len(picked) >= quota:
                break
            fill.append({"file_name": name, "rank": _rank(name), "family": family_of[name]})
            picked.append(name)
        if len(picked) != quota:
            raise InputError(f"B17 class {label}: could not fill quota {quota} (got {len(picked)})")
        order = [item["file_name"] for item in family_picks] + [item["file_name"] for item in fill]
        result["classes"][label] = {
            "quota": quota,
            "candidates": len(candidates),
            "ranked_top10": [{"file_name": n, "rank": _rank(n), "family": family_of[n]} for n in ranked[:10]],
            "family_picks": family_picks,
            "fill_picks": fill,
            "final_order": order,
        }
        picks_all.extend((label, name) for name in order)

    names = [name for _, name in picks_all]
    rows = {row["file_name"]: row for row in folds}
    result["names"] = names
    result["count"] = len(names)
    result["batch_groups"] = list(B17_BATCH_GROUPS)
    result["classes_distribution"] = {label: sum(1 for l, _ in picks_all if l == label)
                                      for label in ("1", "0")}
    result["orientation_size"] = [
        {"file_name": n, "label": rows[n]["label"], "family": rows[n]["source_family"],
         "width": int(rows[n]["width"]), "height": int(rows[n]["height"]),
         "orientation": "landscape" if int(rows[n]["width"]) >= int(rows[n]["height"]) else "portrait",
         "sha256": rows[n]["sha256"]}
        for n in names
    ]
    # physical presence + byte sha against the official flat training directory
    paths = [TRAIN_IMAGES_FLAT_DIR / n for n in names]
    for path, name in zip(paths, names):
        if not path.is_file():
            raise InputError(f"B17 image missing: {path}")
        if sha256_file(path) != rows[name]["sha256"]:
            raise InputError(f"B17 image byte sha mismatch: {name}")
    result["paths"] = [str(p) for p in paths]
    result["names_sha256"] = json_names_sha256(names)
    return result
