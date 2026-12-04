"""D 阶段补强（多候选方案§6-D 最小补项）：load_a_plan 显式拒绝 len(names)!=count。

R 复审发现的对象：31 图计划实际 15/15 名却声明 16/15；5313 计划首两片实际
511/513 名却声明 512/512——摘要自洽但成员数与声明不符。本电池：
  负例1 31图：shard_00 弹出1个成员，digest 全部重算自洽 → 必须仍拒绝
  负例2 5313：shard_00 弹出1个、shard_01 注入1个（全局升序保持）→ 必须拒绝
  informational：A 真实发布计划（31/5313）与 B attempt4 真实工程树在读层复用
全部 CPU；不覆盖既有 attempt1/attempt2 回执；证据写 attempt3。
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
    AcceptanceFailure,
    load_a_merged_receipt,
    load_a_plan,
    load_a_run_manifest,
    load_a_shard_bundle,
    object_sha,
)

PYTHON = sys.executable
A_ROOT = Path("F:/AI/fire_project/runs/competition_day_20261014/A_engineering")
PLAN31 = A_ROOT / "chunk_plan_31_20261014.json"
PLAN5313 = A_ROOT / "chunk_plan_20261014.json"
B4 = Path("F:/AI/fire_project/runs/competition_day_20261014/B_inference/"
          "attempt4_20261014")
RESULT_DIR = Path("F:/AI/fire_project/runs/competition_day_20261014/"
                  "D_acceptance/attempt3_20261014/member_count_20261014")


def repair_plan_digests(document):
    for shard in document["shards"]:
        shard["names_sha256"] = object_sha(shard["names"])
        shard["members_sha256"] = object_sha(shard["members"])
    ordered = [n for s in document["shards"] for n in s["names"]]
    all_paths = [p for s in document["shards"] for p in s["paths"]]
    document["names_sha256"] = object_sha(ordered)
    document["paths_sha256"] = object_sha(all_paths)


def mutated_plan_copy(source, target):
    shutil.copyfile(source, target)
    return json.loads(Path(target).read_text(encoding="utf-8"))


def drop_last_member(shard):
    shard["names"].pop()
    shard["members"].pop()
    shard["paths"].pop()


def inset_member_between(shard_next_barrier, shard_b):
    """Add one member to shard_b whose name sorts strictly between shard_b's
    tail and the next shard's first name (both live in one ascending global
    list), keeping every digest self-consistent."""
    last_b = shard_b["members"][-1][0]
    next_first = shard_next_barrier["members"][0][0]
    picked = None
    for position in range(min(len(last_b), len(next_first))):
        if next_first[position] != last_b[position]:
            gap = ord(next_first[position]) - ord(last_b[position])
            if gap >= 2:
                picked = (next_first[:position] + chr(ord(next_first[position]) - 1)
                          + "a.jpg")
                break
    assert picked is not None and last_b < picked < next_first, (last_b, next_first)
    shard_b["members"].append([picked, "c" * 64])
    shard_b["names"].append(picked)
    shard_b["paths"].append(picked)


def main():
    summary = []
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # informational: real published plans and B attempt4 tree through patched loader
    try:
        plan31 = load_a_plan(PLAN31, expect_count=31, expect_shard_count=2)
        plan5313 = load_a_plan(PLAN5313, expect_count=5313, expect_shard_count=11)
        merged31 = load_a_merged_receipt(B4 / "merged31", PLAN31, plan31,
                                         expect_mode="engineering")
        load_a_run_manifest(B4 / "run31" / "run_manifest_20261014.json",
                            merged31["receipt"],
                            environment_path=B4 / "run31" / "environment_20261014.json")
        verified = 0
        for index in range(2):
            bundle = load_a_shard_bundle(
                B4 / "run31" / "chunks" / ("shard_%02d" % index), plan31, index,
                expect_bindings=merged31["bindings"])
            verified += bundle["state"]["state"] == "VERIFIED"
        summary.append({"case": "info_real_B_attempt4_consumption",
                        "informational": True, "expected_pass": True,
                        "pass": verified == 2 and merged31["mode"] == "engineering",
                        "detail": "b4_verified=%d merged=%s" % (verified,
                                                                merged31["mode"])})
        summary.append({"case": "info_published_plans_load", "informational": True,
                        "expected_pass": True, "pass": True,
                        "detail": "plan31+plan5313 strict load OK"})
    except Exception as exc:  # noqa: BLE001
        summary.append({"case": "info_real_consumption", "informational": True,
                        "expected_pass": True, "pass": False,
                        "detail": type(exc).__name__ + ": " + str(exc)[:240]})

    with tempfile.TemporaryDirectory(prefix="d_member_count_") as tmp:
        tmp = Path(tmp)
        # negative 1: 31-image plan, shard_00 actually 15 names, declares 16
        document31 = mutated_plan_copy(PLAN31, tmp / "plan31_delta.json")
        drop_last_member(document31["shards"][0])
        repair_plan_digests(document31)
        (tmp / "plan31_delta.json").write_text(
            json.dumps(document31, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="")
        try:
            load_a_plan(tmp / "plan31_delta.json", expect_count=31,
                        expect_shard_count=2)
            summary.append({"case": "negative_31_declared16_actual15",
                            "expected_pass": False, "pass": True,
                            "detail": "plan unexpectedly accepted"})
        except AcceptanceFailure as exc:
            rejection = "declares count" in str(exc) or "names but" in str(exc)
            summary.append({"case": "negative_31_declared16_actual15",
                            "expected_pass": False, "pass": not rejection,
                            "detail": str(exc)[:240]})

        # negative 2: 5313 plan, shard_00 drops to 511, shard_01 grows to 513
        document53 = mutated_plan_copy(PLAN5313, tmp / "plan5313_delta.json")
        drop_last_member(document53["shards"][0])
        inset_member_between(document53["shards"][2], document53["shards"][1])
        repair_plan_digests(document53)
        assert document53["shards"][0]["count"] == 512 \
            and len(document53["shards"][0]["names"]) == 511 \
            and document53["shards"][1]["count"] == 512 \
            and len(document53["shards"][1]["names"]) == 513
        (tmp / "plan5313_delta.json").write_text(
            json.dumps(document53, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="")
        try:
            load_a_plan(tmp / "plan5313_delta.json", expect_count=5313,
                        expect_shard_count=11)
            summary.append({"case": "negative_5313_declared512_actual511_513",
                            "expected_pass": False, "pass": True,
                            "detail": "plan unexpectedly accepted"})
        except AcceptanceFailure as exc:
            rejection = "declares count" in str(exc) or "names but" in str(exc)
            summary.append({"case": "negative_5313_declared512_actual511_513",
                            "expected_pass": False, "pass": not rejection,
                            "detail": str(exc)[:240]})

    scored = [c for c in summary if not c.get("informational")]
    positives = [c for c in scored if c["expected_pass"] is True and c["pass"]]
    negatives = [c for c in scored if c["expected_pass"] is False and not c["pass"]]
    problems = [c for c in scored
                if (c["expected_pass"], c["pass"]) not in ((True, True),
                                                           (False, False))]
    (RESULT_DIR / "summary_20261014.json").write_text(
        json.dumps({"scope": "competition_acceptance_20261014.member_count",
                    "cases": summary,
                    "counts": {"positive_ok": len(positives),
                               "negative_ok": len(negatives),
                               "problems": len(problems)}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case in problems:
        print("PROBLEM", case.get("case"), (case.get("detail") or "")[:220])
    informational = [c for c in summary if c.get("informational")]
    for case in informational:
        print("INFO", case.get("case"), "pass" if case.get("pass") else "FAIL",
              (case.get("detail") or "")[:160])
    print(json.dumps({"counts": {"positive_ok": len(positives),
                                 "negative_ok": len(negatives),
                                 "problems": len(problems)}}))


if __name__ == "__main__":
    main()
