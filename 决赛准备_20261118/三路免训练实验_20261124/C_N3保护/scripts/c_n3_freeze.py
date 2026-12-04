"""C / N3 protection: freeze the rule, code, weights, inputs and environment lock.

Run after the label-free box extraction and protection pass, before any label is
read.  The evaluation script refuses to run unless every hash below still holds.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
LOGS = BASE / "三路免训练实验_20261124/C_N3保护/logs"
SCRIPTS = BASE / "三路免训练实验_20261124/C_N3保护/scripts"
WEIGHTS = Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/models/n3_final")
N3_PROTOCOL = Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/configs"
                   "/n3_threshold_portfolio_rev2_20261016/protocol_rev2_20261016.json")
A_CACHE = BASE / "光源定位复判实施_20261124/A/R1_b_handoff_01"
LIGHT = BASE / "光源定位复判实施_20261124/D/只查光源实测_20261124_尝试2/只查光源结果_20261124.json"
N3_ENV = Path("F:/AI/n3_env_20261124/Scripts/python.exe")
SEEDS = [20260721, 20260722, 20260723]
RULE = {
    "conf_min_inclusive": 0.25,
    "iou_min_inclusive": 0.30,
    "distinct_seeds_required": 2,
    "seed_order": SEEDS,
    "centre_test": "centre inside the highest-scoring view box, original half-open "
                   "coordinates, inclusive lower boundary",
    "fire_class": 0,
    "boxes_may_overlap_bright_areas": True,
    "only_direction": "0->1 restoration of a pure-0.55 alarm withdrawn by the light branch",
    "predict": {"imgsz": 640, "rect": False, "half": False, "conf": 0.001, "iou": 0.7,
                "max_det": 300, "augment": False, "agnostic_nms": False, "classes": [0],
                "tf32_matmul": False, "tf32_cudnn": False},
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    lock = {
        "python": subprocess.run([str(N3_ENV), "-c", "import sys;print(sys.version)"],
                                 capture_output=True, text=True, check=True).stdout.strip(),
        "pip_freeze": subprocess.run([str(N3_ENV), "-m", "pip", "freeze"],
                                     capture_output=True, text=True, check=True).stdout,
        "versions": subprocess.run(
            [str(N3_ENV), "-c",
             "import torch,ultralytics,cv2,numpy,PIL;"
             "print(torch.__version__, torch.version.cuda, ultralytics.__version__,"
             " cv2.__version__, numpy.__version__, PIL.__version__, sep='|')"],
            capture_output=True, text=True, check=True).stdout.strip(),
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    lock_path = LOGS / "C_N3环境锁_20261124.txt"
    lock_path.write_text(lock["python"] + "\n" + lock["versions"] + "\n\n" + lock["pip_freeze"],
                         encoding="utf-8")

    protected = json.load(open(OUT / "C_N3保护回执_20261124.json", encoding="utf-8"))
    if protected["rule"]["conf_min_inclusive"] != RULE["conf_min_inclusive"]:
        raise SystemExit("conf constant mismatch")
    if protected["rule"]["iou_min_inclusive"] != RULE["iou_min_inclusive"]:
        raise SystemExit("iou constant mismatch")
    if protected["rule"]["seed_order"] != RULE["seed_order"]:
        raise SystemExit("seed order mismatch")

    paths = {
        "prepare_code": SCRIPTS / "c_n3_prepare.py",
        "extract_code": SCRIPTS / "c_n3_extract.py",
        "protect_code": SCRIPTS / "c_n3_protect.py",
        "smoke_code": SCRIPTS / "c_n3_smoke.py",
        "manifest": OUT / "C_N3输入清单_20261124.jsonl",
        "boxes": OUT / "C_N3三种子火焰框_20261124.jsonl",
        "predictions": OUT / "C_N3保护配对_20261124.jsonl",
        "light_result": LIGHT,
        "a_cache_historical": A_CACHE / "A_D284_recheck.jsonl",
        "a_cache_independent": A_CACHE / "A_C49_recheck.jsonl",
        "n3_protocol": N3_PROTOCOL,
        "environment_lock": lock_path,
    }
    for seed in SEEDS:
        paths[f"weight_seed{seed}"] = WEIGHTS / f"seed{seed}.pt"
    frozen = {
        "candidate": "N3_two_of_three_seed_box_protection",
        "rule": RULE,
        "paths": {name: str(path) for name, path in paths.items()},
        "hashes": {name: sha256_file(path) for name, path in paths.items()},
        "frozen_from": str(OUT / "C_N3保护回执_20261124.json"),
        "frozen_from_sha256": sha256_file(OUT / "C_N3保护回执_20261124.json"),
        "labels_read_before_freeze": False,
        "scope": "localisation diagnostic on the protectable subset; "
                 "no additional training or fine-tuning",
    }
    (OUT / "C_N3规则冻结_20261124.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"versions": lock["versions"], "hashes": frozen["hashes"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
