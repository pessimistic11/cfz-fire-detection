"""D 独立验收：A 外置CPU portfolio 工具（R复审二轮 D-01/D-02 修复后，attempt6 证据）。

R《A修订1与D组合验收及C组包预检独立复审》§2：D-01 duplicates 必须以独立重算的
标签字典相等关系生成期望对（空/部分/全部皆合法），缺对/假对/重复记录/自配对/错行数
即拒；D-02 portfolio_source_binding 必须**单字段独立**核验（files 逐件重哈希、
object_sha(files)、批准的 v2 源对象 `3c408487…`），receipt 的 portfolio 绑定与
依赖 bindings 必须与 manifest 一致。不调用 A 的 verify。
电池：三正例（all_positive=10对、partial=1对、mixed=0对）+ 15负例；informational：
A v2 validate31_attempt3 真实 panel 全链。全部 CPU。
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path("C:/Users/34756/Desktop/人工智能挑战赛").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.competition_acceptance_20261014.a_schema_20261014 import (  # noqa: E402
    load_a_branch_scores,
    object_sha,
)
from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    C1_THRESHOLD_REPR,
    AcceptanceFailure,
    sha256_file,
)
from scripts.competition_acceptance_20261014.portfolio_schema_20261014 import (  # noqa: E402
    CANONICAL_REGISTRY,
    candidate_rule,
    verify_portfolio_tree,
)
from scripts.competition_acceptance_20261014 import test_df_fixes_attempt2_20261014 \
    as dfmod

B4 = Path("F:/AI/fire_project/runs/competition_day_20261014/B_inference/attempt4_20261014")
A_V2_PANEL = Path("F:/AI/fire_project/runs/competition_day_20261014/"
                  "A_engineering/portfolio_20261014/validate31_attempt3_20261014")
REAL_PLAN31 = Path("F:/AI/fire_project/runs/competition_day_20261014/"
                   "A_engineering/chunk_plan_31_20261014.json")
RESULT_DIR = Path("F:/AI/fire_project/runs/competition_day_20261014/"
                  "D_acceptance/attempt6_20261014/portfolio_acceptance_20261014")
MANIFEST_NAME = "portfolio_manifest_20261014.json"
BOUNDARY = ("CPU derivation from frozen branch outputs of an engineering-mode "
            "plan; this is NOT an official test result and NOT a submission approval")

THRESHOLD_OLD = 0.014730332884937525
THRESHOLD_EXT = 0.009277916047722101

SCORE_SCHEMES = {
    # 全部候选与 C1 标签一致：恰 10 个正确重复对
    "all_positive": lambda index: [0.05, 0.05],
    # C1 与 V_official 恰好相等（b0/b2/b3 桶），仅 1 个正确重复对，其余不同
    "partial": lambda index: {0: [0.02, 0.0082], 1: [0.001, 0.02],
                              2: [0.03, 0.03], 3: [0.028, 0.0012]}[index % 4],
    # 五份映射两两不同：0 个重复对
    "mixed": lambda index: {0: [0.028, 0.0011], 1: [0.001, 0.02],
                            2: [0.05, 0.05], 3: [0.001, 0.001]}[index % 4],
}


def build_tree_scheme(root, scheme):
    original = dfmod.scores_for
    dfmod.scores_for = lambda index: (
        SC := SCORE_SCHEMES[scheme](index)) and (SC[0], SC[1],
                                                 (SC[0] + SC[1]) / 2.0,
                                                 int((SC[0] + SC[1]) / 2.0
                                                     >= float(C1_THRESHOLD_REPR)))
    try:
        return dfmod.build_tree(root, "engineering")
    finally:
        dfmod.scores_for = original


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="")
    return path


def branch_score_maps(tree):
    old, ext = {}, {}
    for index, _ in tree["shards"]:
        c1_dir = (tree["root"] / "run_attempt" / "chunks" /
                  ("shard_%02d" % index) / "c1")
        old.update(load_a_branch_scores(c1_dir / "branch_V_official" /
                                        "detailed_scores.csv"))
        ext.update(load_a_branch_scores(c1_dir / "branch_V_external" /
                                        "predictions_20261009.csv"))
    return {"old": old, "ext": ext}


def candidate_thresholds(name):
    if name == "V_external":
        return {"threshold": THRESHOLD_EXT}
    if name == "V_official":
        return {"threshold": THRESHOLD_OLD}
    return {"V_official": THRESHOLD_OLD, "V_external": THRESHOLD_EXT}


def equal_label_pairs(labels, names_count):
    groups = sorted(labels)  # labels keys already cover C1 + selected
    pairs = []
    for i, left in enumerate(groups):
        for right in groups[i + 1:]:
            if labels[left] == labels[right]:
                pairs.append({"candidates": [left, right], "rows": names_count})
    return pairs


def build_panel(tree, panel_dir):
    """Fixture portfolio panel (A shape); pairs generated from actual label maps."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads(tree["plan"].read_text(encoding="utf-8"))
    names = [name for shard in plan["shards"] for name in shard["names"]]
    scores = branch_score_maps(tree)
    labels = {name: candidate_rule(name, scores["old"], scores["ext"])
              for name in ("C1", *CANONICAL_REGISTRY)}
    selected = ["V_external", "V_official", "V_OR", "V_AND"]
    run_manifest_document = json.loads(tree["run_manifest"].read_text(encoding="utf-8"))
    bindings = {key: value for key, value in run_manifest_document["bindings"].items()
                if key not in ("mode", "test_manifest_sha256")}
    source_document = json.loads(tree["source_binding"].read_text(encoding="utf-8"))
    source_binding = {"root": source_document["root"],
                      "files": source_document["files"],
                      "source_sha256": source_document["source_sha256"]}
    duplicate_pairs = equal_label_pairs(labels, len(names))
    candidates = {}
    for name in selected:
        spec = CANONICAL_REGISTRY[name]
        target = panel_dir / "candidates" / name
        target.mkdir(parents=True, exist_ok=True)
        submission_path = target / "submission_20261014.json"
        submission_path.write_text(
            json.dumps({key: labels[name][key] for key in sorted(labels[name])},
                       sort_keys=True, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="")
        receipt_path = target / "receipt_20261014.json"
        write_json(receipt_path, {
            "schema_version": 1, "scope": "competition_portfolio_20261014_derive",
            "pass": True, "candidate": name, "kind": spec["kind"],
            "created_at_utc": "2026-10-14T00:00:00Z", "mode": "engineering",
            "formula": spec["formula"], "thresholds": candidate_thresholds(name),
            "plan_sha256": sha256_file(tree["plan"]),
            "run_root": str(tree["root"] / "run_attempt"),
            "run_manifest_sha256": sha256_file(tree["run_manifest"]),
            "bindings": bindings, "portfolio_source_binding": source_binding,
            "images": len(names), "labels_positive": sum(labels[name].values()),
            "names_sha256": object_sha(sorted(names)),
            "shards": [{"shard": shard["name"], "count": shard["count"]}
                       for shard in plan["shards"]],
            "boundary": BOUNDARY, "formal_test_inference_started": False,
            "note": "synthetic fixture panel", "artifacts": {}})
        candidates[name] = {
            "kind": spec["kind"], "formula": spec["formula"],
            "thresholds": candidate_thresholds(name), "optional": spec["optional"],
            "priority": spec["priority"], "images": len(names),
            "labels_positive": sum(labels[name].values()),
            "submission": {"path": "candidates/%s/submission_20261014.json" % name,
                           "sha256": sha256_file(submission_path)},
            "receipt": {"path": "candidates/%s/receipt_20261014.json" % name,
                        "sha256": sha256_file(receipt_path)}}
    write_json(panel_dir / "duplicates_20261014.json", {
        "schema_version": 1,
        "scope": "competition_portfolio_20261014_manifest_duplicates",
        "created_at_utc": "2026-10-14T00:00:00Z", "pairs": duplicate_pairs})
    merged_receipt_path = tree["merged"] / "merged_run_receipt_20261014.json"
    write_json(panel_dir / MANIFEST_NAME, {
        "schema_version": 1, "scope": "competition_portfolio_20261014_manifest",
        "pass": True, "created_at_utc": "2026-10-14T00:00:01Z",
        "mode": "engineering", "plan_sha256": sha256_file(tree["plan"]),
        "run_root": str(tree["root"] / "run_attempt"),
        "run_manifest_sha256": sha256_file(tree["run_manifest"]),
        "bindings": bindings,
        "package": "F:\\AI\\fire_project\\dist\\c1_combined_delivery_20261011\\"
                   "package_attempt3\\c1_combined_20261011",
        "portfolio_source_binding": source_binding,
        "registry": CANONICAL_REGISTRY, "selected": selected,
        "candidates": candidates,
        "c1_reference": {
            "kind": "reference", "merged_dir": str(tree["merged"]),
            "merged_receipt": {"path": str(merged_receipt_path),
                               "sha256": sha256_file(merged_receipt_path)},
            "artifacts": {"submission_20261014.json":
                              sha256_file(tree["merged"] / "submission_20261014.json"),
                          "predictions_20261014.csv":
                              sha256_file(tree["merged"] / "predictions_20261014.csv")},
            "labels_positive": sum(labels["C1"].values()),
            "note": "synthetic fixture C1 reference"},
        "duplicates": "duplicates_20261014.json", "duplicate_pairs": duplicate_pairs,
        "complete": True, "missing": [], "c1_threshold_repr": C1_THRESHOLD_REPR,
        "boundary": BOUNDARY, "formal_test_inference_started": False})
    return {"manifest": panel_dir / MANIFEST_NAME, "plan": tree["plan"],
            "run_root": tree["root"] / "run_attempt", "names": names,
            "labels": labels, "scores": scores}


def load_manifest(panel_dir):
    return json.loads((panel_dir / MANIFEST_NAME).read_text(encoding="utf-8"))


def save_manifest(panel_dir, document):
    (panel_dir / MANIFEST_NAME).write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="")


def rewrite_dup_pairs(panel_dir, pairs):
    target = panel_dir / "duplicates_20261014.json"
    document = json.loads(target.read_text(encoding="utf-8"))
    document["pairs"] = pairs
    target.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="")


def rebind_receipt_sha(panel_dir, name):
    """Refresh the recorded receipt SHA after the receipt file is tampered."""
    manifest = load_manifest(panel_dir)
    record = manifest["candidates"][name]
    receipt_path = panel_dir / record["receipt"]["path"]
    record["receipt"]["sha256"] = sha256_file(receipt_path)
    save_manifest(panel_dir, manifest)


def flip_and_rebind(panel_dir):
    manifest = load_manifest(panel_dir)
    record = manifest["candidates"]["V_official"]
    sub_path = panel_dir / record["submission"]["path"]
    submission = json.loads(sub_path.read_text(encoding="utf-8"))
    victim = next(key for key in sorted(submission) if submission[key] == 0)
    submission[victim] = 1
    sub_path.write_text(json.dumps(submission, sort_keys=True, ensure_ascii=False,
                                   indent=2) + "\n", encoding="utf-8", newline="")
    record["submission"]["sha256"] = sha256_file(sub_path)
    record["labels_positive"] += 1
    save_manifest(panel_dir, manifest)
    receipt_path = panel_dir / record["receipt"]["path"]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["labels_positive"] += 1
    write_json(receipt_path, receipt)
    rebind_receipt_sha(panel_dir, "V_official")


def drop_member(panel_dir):
    manifest = load_manifest(panel_dir)
    record = manifest["candidates"]["V_official"]
    sub_path = panel_dir / record["submission"]["path"]
    submission = json.loads(sub_path.read_text(encoding="utf-8"))
    victim = next(key for key in sorted(submission) if submission[key] == 0)
    submission.pop(victim)
    sub_path.write_text(json.dumps(submission, sort_keys=True, ensure_ascii=False,
                                   indent=2) + "\n", encoding="utf-8", newline="")
    record["submission"]["sha256"] = sha256_file(sub_path)
    save_manifest(panel_dir, manifest)


def manifest_set(panel_dir, field, value):
    document = load_manifest(panel_dir)
    holder = document
    parts = field.split(".")
    for part in parts[:-1]:
        holder = holder[int(part)] if part.isdigit() else holder[part]
    holder[parts[-1]] = value
    save_manifest(panel_dir, document)


# ------------ negative cases (reuse partial scheme unless stated)

ALL_PAIR_NAMES = sorted(["C1", *CANONICAL_REGISTRY])


def case_fabricated_pairs(_tree, panel):
    fabricated = [{"candidates": [left, right], "rows": 31}
                  for i, left in enumerate(ALL_PAIR_NAMES)
                  for right in ALL_PAIR_NAMES[i + 1:]]
    manifest = load_manifest(panel)
    manifest["duplicate_pairs"] = fabricated
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, fabricated)


def case_missing_pair(_tree, panel):
    manifest = load_manifest(panel)
    remaining = [pair for pair in manifest["duplicate_pairs"]
                 if pair["candidates"] != ["C1", "V_official"]]
    manifest["duplicate_pairs"] = remaining
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, remaining)


def case_fake_pair(_tree, panel):
    manifest = load_manifest(panel)
    manifest["duplicate_pairs"].append(
        {"candidates": ["V_external", "V_OR"], "rows": 31})
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, manifest["duplicate_pairs"])


def case_duplicate_record(_tree, panel):
    manifest = load_manifest(panel)
    manifest["duplicate_pairs"] = list(manifest["duplicate_pairs"]) \
        + list(manifest["duplicate_pairs"])
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, manifest["duplicate_pairs"])


def case_self_pair(_tree, panel):
    manifest = load_manifest(panel)
    manifest["duplicate_pairs"].append(
        {"candidates": ["V_external", "V_external"], "rows": 31})
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, manifest["duplicate_pairs"])


def case_portfolio_source_only_zero(_tree, panel):
    manifest_set(panel, "portfolio_source_binding.source_sha256", "0" * 64)


def case_receipt_portfolio_drift(_tree, panel):
    receipt_path = panel / "candidates" / "V_external" / "receipt_20261014.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["portfolio_source_binding"] = dict(receipt["portfolio_source_binding"],
                                               source_sha256="0" * 64)
    write_json(receipt_path, receipt)
    rebind_receipt_sha(panel, "V_external")


def case_receipt_bindings_drift(_tree, panel):
    receipt_path = panel / "candidates" / "V_external" / "receipt_20261014.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["bindings"] = dict(receipt["bindings"],
                               acceptance_receipt_sha256="0" * 64)
    write_json(receipt_path, receipt)
    rebind_receipt_sha(panel, "V_external")


def case_candidate_formula_half(_tree, panel):
    manifest_set(panel, "candidates.V_external.formula", "ext_visual_score >= 0.5")
    manifest_set(panel, "candidates.V_external.thresholds.threshold", 0.5)


def case_registry_or_always(_tree, panel):
    manifest_set(panel, "registry.V_OR.formula", "always_positive")


def case_formal_flag_true(_tree, panel):
    manifest_set(panel, "formal_test_inference_started", True)


def case_boundary_claim(_tree, panel):
    manifest_set(panel, "boundary",
                 "official test result accepted; submission approved for release")


def case_labels_drift(_tree, panel):
    manifest_set(panel, "candidates.V_official.labels_positive", 999)


def case_submission_flip(_tree, panel):
    flip_and_rebind(panel)


def case_member_drop(_tree, panel):
    drop_member(panel)


def case_dup_rows_30(_tree, panel):
    manifest = load_manifest(panel)
    manifest["duplicate_pairs"][0]["rows"] = 30
    save_manifest(panel, manifest)
    rewrite_dup_pairs(panel, manifest["duplicate_pairs"])


def case_complete_string(_tree, panel):
    manifest_set(panel, "complete", "true")


CASES = [
    ("portfolio_fabricated_pairs_on_different", "mixed",
     case_fabricated_pairs, ("equal-label pairs",)),
    ("portfolio_missing_equal_pair", "partial",
     case_missing_pair, ("equal-label pairs",)),
    ("portfolio_fake_pair", "partial",
     case_fake_pair, ("equal-label pairs",)),
    ("portfolio_duplicate_record", "partial",
     case_duplicate_record, ("equal-label pairs",)),
    ("portfolio_self_pair", "partial",
     case_self_pair, ("malformed",)),
    ("portfolio_portfolio_source_only_zero", "partial",
     case_portfolio_source_only_zero, ("portfolio source sha differs",)),
    ("portfolio_receipt_binding_drift", "partial",
     case_receipt_portfolio_drift, ("portfolio source binding drift",)),
    ("portfolio_receipt_dependency_bindings_drift", "partial",
     case_receipt_bindings_drift, ("dependency bindings drift",)),
    ("portfolio_candidate_formula_half", "partial",
     case_candidate_formula_half, ("metadata drift", "threshold drift")),
    ("portfolio_registry_or_always", "partial",
     case_registry_or_always, ("registry is not the fixed canonical table",)),
    ("portfolio_formal_flag_true", "partial",
     case_formal_flag_true, ("formal_test_inference_started=false",)),
    ("portfolio_boundary_claim", "partial",
     case_boundary_claim, ("required disclaimer",)),
    ("portfolio_labels_drift", "partial",
     case_labels_drift, ("labels_positive drift",)),
    ("portfolio_submission_flip", "partial",
     case_submission_flip, ("labels_positive drift", "submission label drift")),
    ("portfolio_member_drop", "partial",
     case_member_drop, ("membership mismatch",)),
    ("portfolio_dup_rows_30", "partial",
     case_dup_rows_30, ("rows != full image count",)),
    ("portfolio_complete_string", "partial",
     case_complete_string, ("not a strict boolean",)),
]

POSITIVE_PANELS = [("positive_panel_all_positive", "all_positive"),
                   ("positive_panel_partial", "partial"),
                   ("positive_panel_mixed", "mixed")]


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    log = summary.append

    try:
        real = verify_portfolio_tree(A_V2_PANEL / MANIFEST_NAME, REAL_PLAN31,
                                     B4 / "run31")
        log({"case": "info_real_A_v2_panel", "informational": True,
             "expected_pass": True,
             "pass": all(entry["labels_positive"] >= 0
                         for entry in real["candidates"].values()),
             "detail": {name: entry["labels_positive"]
                        for name, entry in real["candidates"].items()}})
    except Exception as exc:  # noqa: BLE001
        log({"case": "info_real_A_v2_panel", "informational": True,
             "expected_pass": True, "pass": False,
             "detail": type(exc).__name__ + ": " + str(exc)[:240]})

    tmp_root = Path(tempfile.mkdtemp(prefix="d_portfolio_"))
    try:
        for name, scheme in POSITIVE_PANELS:
            tree = build_tree_scheme(tmp_root / ("tree_" + name), scheme)
            panel = build_panel(tree, tmp_root / ("panel_" + name))
            try:
                facts = verify_portfolio_tree(panel["manifest"], panel["plan"],
                                              panel["run_root"], fixture=True,
                                              environment_path=tree["environment"])
                log({"case": name, "expected_pass": True, "pass": True,
                     "detail": {k: v["labels_positive"]
                                for k, v in facts["candidates"].items()},
                     "dup_pairs": facts["duplicates"]["expected"]})
            except Exception as exc:  # noqa: BLE001
                log({"case": name, "expected_pass": True, "pass": False,
                     "detail": type(exc).__name__ + ": " + str(exc)[:240]})

        for name, scheme, mutator, phrases in CASES:
            case_tree = build_tree_scheme(tmp_root / ("tree_" + name), scheme)
            case_panel = build_panel(case_tree, tmp_root / ("panel_" + name))
            case_panel_dir = case_panel["manifest"].parent
            try:
                mutator(case_tree, case_panel_dir)
                verify_portfolio_tree(case_panel["manifest"], case_panel["plan"],
                                      case_panel["run_root"], fixture=True,
                                      environment_path=case_tree["environment"])
                log({"case": name, "expected_pass": False, "pass": True,
                     "detail": "rejected-expected but no mutation caught"})
            except AcceptanceFailure as exc:
                detail = str(exc)[:240]
                expected_block = any(phrase in detail for phrase in phrases)
                log({"case": name, "expected_pass": False,
                     "pass": not expected_block, "detail": detail})
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    scored = [c for c in summary if not c.get("informational")]
    positives = [c for c in scored if c["expected_pass"] is True and c["pass"]]
    negatives = [c for c in scored if c["expected_pass"] is False and not c["pass"]]
    problems = [c for c in scored
                if (c["expected_pass"], c["pass"]) not in ((True, True),
                                                           (False, False))]
    (RESULT_DIR / "summary_20261014.json").write_text(
        json.dumps({"scope": "competition_acceptance_20261014.portfolio_attempt6",
                    "cases": summary,
                    "counts": {"positive_ok": len(positives),
                               "negative_ok": len(negatives),
                               "problems": len(problems)}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case_row in problems:
        print("PROBLEM", case_row.get("case"), (case_row.get("detail") or "")[:220])
    for case_row in [c for c in summary if c.get("informational")]:
        print("INFO", case_row.get("case"), "pass" if case_row.get("pass") else "FAIL",
              str(case_row.get("detail"))[:160])
    print(json.dumps({"counts": {"positive_ok": len(positives),
                                 "negative_ok": len(negatives),
                                 "problems": len(problems)}}))


if __name__ == "__main__":
    main()
