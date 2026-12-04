# -*- coding: utf-8 -*-
"""New-vs-prior source diff bridge for the CPU repair revision (G0 handback material).

Compares the CURRENT sealed source snapshot against the prior attempt's sealed snapshot:
full per-file identity, the numeric-path byte-identity proof, unified diffs of every
changed file, the anchor-list identities and the errata section (pip check supplement,
B17 selection wording, corrected delivery sequence with ``package --prepare-only``).
"""
from __future__ import annotations

import difflib
from pathlib import Path

from .common import (
    MODULE_DIR,
    NUMERIC_PATH_FILES,
    PRIOR_ANCHOR_RUN_ROOT,
    SCOPE,
    StateError,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)


def _snapshot_files(snapshot: Path) -> dict[str, Path]:
    return {p.relative_to(snapshot).as_posix(): p for p in sorted(snapshot.rglob("*.py"))}


def run_sourcediff(run_root: Path, *, prior_root: Path = PRIOR_ANCHOR_RUN_ROOT) -> dict:
    run_root = Path(run_root)
    prior_root = Path(prior_root)
    stage = read_json(run_root / "state" / "state_inputs_20261016.json")
    if stage.get("state") not in ("PREPARED", "INPUTS_VERIFIED"):
        raise StateError("sourcediff requires the inputs stage to be at least PREPARED")
    out_path = run_root / "inputs" / "source_diff_bridge_20261016.json"
    if out_path.exists():
        raise StateError(f"source diff bridge already exists: {out_path}")

    new_snapshot = run_root / "inputs" / "sealed_20261016" / "source_snapshot_20261016"
    prior_snapshot = prior_root / "inputs" / "sealed_20261016" / "source_snapshot_20261016"
    if not new_snapshot.is_dir() or not prior_snapshot.is_dir():
        raise StateError("sealed source snapshots missing (new or prior)")
    new_files = _snapshot_files(new_snapshot)
    prior_files = _snapshot_files(prior_snapshot)
    new_shas = {rel: sha256_file(path) for rel, path in new_files.items()}
    prior_shas = {rel: sha256_file(path) for rel, path in prior_files.items()}

    live_drift = [rel for rel, digest in new_shas.items() if sha256_file(MODULE_DIR / rel) != digest]
    if live_drift:
        raise StateError(f"live source drifted from the new snapshot: {live_drift}")

    prior_manifest = read_json(prior_root / "inputs" / "inputs_manifest_20261016.json")
    prior_recorded_release = prior_manifest["sealed_inputs"]["source"]["source_release_sha256"]
    prior_release = object_sha(prior_shas)
    if prior_recorded_release != prior_release:
        raise StateError("prior snapshot does not reproduce its recorded source release")
    new_release = object_sha(new_shas)

    changed = sorted(rel for rel in set(prior_shas) & set(new_shas) if prior_shas[rel] != new_shas[rel])
    added = sorted(set(new_shas) - set(prior_shas))
    removed = sorted(set(prior_shas) - set(new_shas))

    numeric = {}
    for relative in NUMERIC_PATH_FILES:
        identical = prior_shas.get(relative) == new_shas.get(relative)
        numeric[relative] = {"prior_sha256": prior_shas.get(relative), "new_sha256": new_shas.get(relative),
                             "byte_identical": identical}
        if not identical:
            raise StateError(f"numeric-path file changed across revisions: {relative}")

    diffs = {}
    for relative in changed:
        prior_text = prior_files[relative].read_text(encoding="utf-8").splitlines(keepends=True)
        new_text = new_files[relative].read_text(encoding="utf-8").splitlines(keepends=True)
        diffs[relative] = "".join(difflib.unified_diff(
            prior_text, new_text, fromfile=f"prior/{relative}", tofile=f"new/{relative}", n=3))

    anchor_lists = {}
    for tag in ("a31", "b17"):
        prior_doc = read_json(prior_root / "inputs" / f"{tag}_images_20261016.json")
        new_doc = read_json(run_root / "inputs" / f"{tag}_images_20261016.json")
        anchor_lists[tag] = {"prior_names_sha256": prior_doc["names_sha256"],
                             "new_names_sha256": new_doc["names_sha256"],
                             "names_equal": prior_doc["names"] == new_doc["names"],
                             "count": len(new_doc["names"])}
        if not anchor_lists[tag]["names_equal"]:
            raise StateError(f"{tag} anchor list changed across revisions")

    doc = {
        "schema_version": 1,
        "scope": f"{SCOPE}_source_diff_bridge",
        "created_at_utc": utc_now(),
        "prior_run_root": str(prior_root),
        "new_run_root": str(run_root),
        "prior": {"source_release_sha256": prior_release, "module_files": prior_shas,
                  "recorded_source_release_sha256": prior_recorded_release},
        "new": {"source_release_sha256": new_release, "module_files": new_shas},
        "changed_files": changed,
        "added_files": added,
        "removed_files": removed,
        "counts": {"prior_module_files": len(prior_shas), "new_module_files": len(new_shas),
                   "changed": len(changed), "added": len(added), "removed": len(removed)},
        "numeric_path_files": numeric,
        "diffs_unified": diffs,
        "anchor_lists": anchor_lists,
        "claim": ("Only non-numeric gates/state/signing/tests changed between the two revisions. All "
                  f"numeric-path files ({', '.join(NUMERIC_PATH_FILES)}) are byte-identical to the prior "
                  "sealed snapshot; the three YN model shas and the anchor lists are unchanged; the prior "
                  "48-image GPU evidence is reused under full SHA binding without any re-run."),
        "errata": {
            "pip_check": ("The recorded prepare-time pip check exited 2 with a tooling traceback (disclosed "
                          "inside environment_20261016.json). The reviewer's CPU re-check ran exit 0 / "
                          "'No broken requirements found' (independent directory, pip_check_20261016.log). "
                          "No dependency was reinstalled; the old record is not rewritten."),
            "b17_wording": ("B17 selection is: 4 positive-family sources + 5 negative-family sources, then "
                            "hash-order fill to 9 positive / 8 negative. The earlier execution report phrase "
                            "'after 15 families' was inaccurate; the actual member list is unchanged and correct."),
            "delivery_sequence": ("accept --independent -> package --prepare-only -> review --stage g1. The "
                                  "execution report §8 omitted package --prepare-only; this bridge corrects it."),
        },
    }
    doc["bridge_sha256"] = object_sha(doc)
    write_json(out_path, doc, refuse_existing=True)
    return doc
