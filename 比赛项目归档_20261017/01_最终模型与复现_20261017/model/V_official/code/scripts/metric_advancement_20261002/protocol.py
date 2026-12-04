"""协议、退出码、哈希与状态写入。

职责（交接版第4节）：
- 严格协议 schema、草稿构建、冻结与依赖身份。
- 退出码合同与 status.json 状态机（COMPLETE/REUSED/ENGINEERING_STOP/PENDING_AUTHORIZATION）。
- 受保护路径检查；所有哈希使用 SHA256。
本文件不得在 import 时执行任何训练、下载或重 IO。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[1]

# ---------------------------------------------------------------------------
# 退出码合同（交接版第4节）
# ---------------------------------------------------------------------------


class ExitCode:
    OK = 0                      # 完成或哈希有效复用
    PROTOCOL = 20               # 协议/哈希/成员错误
    ENVIRONMENT = 21            # 环境或CUDA验收失败
    NON_FINITE = 22             # 非有限数
    OOM = 23                    # 显存不足
    STAGE_DEPENDENCY = 24       # 阶段依赖未完成
    ACCEPTANCE = 25             # 独立核验或数值一致性失败
    NON_CONVERGENCE = 26        # 分类器不收敛
    PAID_AUTHORIZATION = 27     # 缺少当前付费阶段授权


class ProtocolError(RuntimeError):
    exit_code = ExitCode.PROTOCOL


class EnvironmentError_(RuntimeError):
    exit_code = ExitCode.ENVIRONMENT


class NonFiniteError(RuntimeError):
    exit_code = ExitCode.NON_FINITE


class OomError(RuntimeError):
    exit_code = ExitCode.OOM


class StageDependencyError(RuntimeError):
    exit_code = ExitCode.STAGE_DEPENDENCY


class AcceptanceError(RuntimeError):
    exit_code = ExitCode.ACCEPTANCE


class NonConvergenceError(RuntimeError):
    exit_code = ExitCode.NON_CONVERGENCE


class PaidAuthorizationError(RuntimeError):
    exit_code = ExitCode.PAID_AUTHORIZATION


# ---------------------------------------------------------------------------
# 受保护路径：不读取、不遍历、不写入
# ---------------------------------------------------------------------------

PROTECTED_DIR_NAMES = {"blind", "lockbox", "private", ".git"}
PROTECTED_DIR_NAMES_LOWER = {n.lower() for n in PROTECTED_DIR_NAMES}


def assert_path_allowed(path: str | Path) -> None:
    """路径任一父目录命中受保护名即拒绝。"""
    p = Path(path)
    for part in p.parts:
        if part.lower() in PROTECTED_DIR_NAMES_LOWER:
            raise ProtocolError(f"受保护路径被引用: {p}")


# ---------------------------------------------------------------------------
# 哈希与 JSON
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_module_source(path: str | Path) -> str:
    return sha256_file(path)


def module_source_hashes() -> dict[str, str]:
    """本模块全部 .py 源码哈希，冻结门与验收使用。"""
    out = {}
    for p in sorted(MODULE_DIR.glob("*.py")):
        out[p.name] = sha256_file(p)
    return out


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_strict(path: str | Path):
    """拒绝重复键的 JSON 加载（逐对象检查），返回完整文档。"""
    from json import JSONDecoder

    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ProtocolError(f"JSON 存在重复键: {path}")
        return dict(pairs)

    with open(path, "r", encoding="utf-8") as f:
        return JSONDecoder(object_pairs_hook=hook).decode(f.read())


def dump_json(obj, path: str | Path, *, indent: int = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# status.json 状态机
# ---------------------------------------------------------------------------

STATUS_COMPLETE = "COMPLETE"
STATUS_REUSED = "REUSED"
STATUS_ENGINEERING_STOP = "ENGINEERING_STOP"
STATUS_PENDING_AUTHORIZATION = "PENDING_AUTHORIZATION"


def write_status(run_root: str | Path, stage: str, status: str, payload: dict | None = None) -> None:
    assert status in {
        STATUS_COMPLETE,
        STATUS_REUSED,
        STATUS_ENGINEERING_STOP,
        STATUS_PENDING_AUTHORIZATION,
    }, f"未知阶段状态: {status}"
    body = {"stage": stage, "status": status}
    if payload:
        body.update(payload)
    dump_json(body, Path(run_root) / "status" / f"{stage}.json")


def read_status(run_root: str | Path, stage: str) -> dict | None:
    p = Path(run_root) / "status" / f"{stage}.json"
    if not p.exists():
        return None
    return load_json(p)


def require_stage(run_root: str | Path, stage: str, expected_status: set[str] | None = None) -> dict:
    st = read_status(run_root, stage)
    if st is None:
        raise StageDependencyError(f"阶段 {stage} 未完成（无 status 记录）")
    if st.get("status") != STATUS_COMPLETE and st.get("status") != STATUS_REUSED:
        raise StageDependencyError(f"阶段 {stage} 状态为 {st.get('status')}，不可作为依赖")
    if expected_status and st.get("status") not in expected_status:
        raise StageDependencyError(f"阶段 {stage} 状态 {st.get('status')} 不在 {sorted(expected_status)}")
    return st


# ---------------------------------------------------------------------------
# 运行目录布局（交接版第4节）
# ---------------------------------------------------------------------------

RUN_SUBDIRS = [
    "input",
    "protocol",
    "environment",
    "semantic",
    "tasks",
    "heads",
    "selection",
    "evaluation",
    "acceptance",
    "failed_attempts",
    "logs",
    "status",
    # final/ 仅晋级后创建（第12节），这里不预建
]


def ensure_run_root(run_root: str | Path) -> Path:
    root = Path(run_root)
    if root.exists():
        raise ProtocolError(f"运行目标已存在，按合同停止: {root}")
    root.mkdir(parents=True)
    for sub in RUN_SUBDIRS:
        (root / sub).mkdir()
    return root


def require_run_root(run_root: str | Path) -> Path:
    root = Path(run_root)
    if not (root / "protocol").is_dir():
        raise StageDependencyError(f"运行目录不存在或缺少 protocol/: {root}")
    return root


# ---------------------------------------------------------------------------
# 冻结协议常量（交接版第3、6、7、8、9节）
# ---------------------------------------------------------------------------

SIGLIP_MODEL_ID = "google/siglip2-base-patch16-384"
SIGLIP_REVISION = "f775b65a79762255128c981547af89addcfe0f88"

YOLO_ASSETS_RELEASE = "v8.3.0"
YOLO_ASSETS = {
    "yolo11n.pt": {"asset_id": 196201276, "size_bytes": 5613764},
    "yolo11s.pt": {"asset_id": 196201263, "size_bytes": 19313732},
}

SEEDS = [20260721, 20260722, 20260723]
BRANCHES = ["S8", "S16", "YN", "YS"]
BRANCH_PRIORITY = ["YN", "YS", "S8", "S16"]  # 平局优先序

PROMPTS = [
    "a photo of visible flames from a fire.",
    "a photo of a small distant fire with visible flames.",
    "a photo of smoke or steam without visible flames.",
    "a photo of lamps or vehicle lights without visible flames.",
    "a photo of sunlight, glare, or overexposure without visible flames.",
    "a photo of red or orange objects without visible flames.",
    "a photo of clouds or fog without visible flames.",
    "a photo of warm-colored reflections without visible flames.",
]

PREPROCESSING = {
    "exif_transpose_first": True,
    "convert": "RGB",
    "views": {
        "V0": "full",
        "V1": "top-left",
        "V2": "top-right",
        "V3": "bottom-left",
        "V4": "bottom-right",
    },
    "corner_fraction": 0.6,
    "corner_rounding": "ceil",
    "scale_target": 384,
    "scale_resample": "PIL.Image.BILINEAR",
    "scale_size_rounding": "floor(w*r+0.5), floor(h*r+0.5), clamp 1..384",
    "pad_color": [128, 128, 128],
    "pad_alignment": "center; odd remainder to right/bottom",
    "normalize": "(RGB/255 - 0.5)/0.5",
    "forbidden": ["default center crop", "second resize", "random augmentation", "repeat rescale"],
}

HEAD_CONFIG = {
    "scaler": {"name": "StandardScaler", "ddof": 0, "constant_dim_scale": 1.0, "fit_on": "train_members_only"},
    "logistic_regression": {
        "penalty": "l2",
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 5000,
        "tol": 1e-6,
        "fit_intercept": True,
        "class_weight": None,
        "dual": False,
        "classes_required": [0, 1],
        "input_dtype": "float64",
    },
    "convergence": "ConvergenceWarning 视为失败（退出码26）",
}

DETECTOR_OVERRIDES = {
    "imgsz": 640,
    "epochs": 50,
    "batch": 16,
    "nbs": 64,
    "optimizer": "AdamW",
    "lr0": 0.002,
    "momentum": 0.9,          # AdamW beta1；beta2 由库固定 0.999（非可传参数，见 detector_expanded 说明）
    "weight_decay": 0.0005,
    "cos_lr": False,
    "lrf": 0.01,
    "warmup_epochs": 3.0,
    "warmup_bias_lr": 0.0,
    "warmup_momentum": 0.8,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "degrees": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "bgr": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 10,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "cls_pw": 0.0,
    "amp": False,
    "rect": False,
    "multi_scale": False,
    "cache": False,
    "workers": 4,
    "compile": False,
    "patience": 0,
    "deterministic": True,
    "val": False,
    "plots": False,
    "save_period": -1,
    "single_cls": False,
    "fraction": 1.0,
    "resume": False,
    "device": 0,
}

DETECTOR_INFERENCE = {
    "imgsz": 640,
    "half": False,
    "dtype": "float32",
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300,
    "augment": False,
    "rect": False,
    "batch": 16,
    "score_rule": "每图取 fire=0 框最大 confidence；无框为 0",
    "seed_aggregation": "三 seed float64 算术平均",
}

# 固定训练侧（M01=D01）冒烟：字典序前32张
SMOKE_TASK_ID = "D01"
SMOKE_IMAGE_COUNT = 32
SMOKE_SEED = SEEDS[0]

THRESHOLD_RULE = {
    "decision_rule": "score >= threshold",
    "enumeration": "按池内精确去重分数枚举全部不同二值决策集合，无 epsilon 合并",
    "representative": {
        "all_positive": "u_min/2；u_min=0 则阈值 0；区间[0,u_min]宽度 u_min",
        "middle": "相邻分数 (uL,uR] 代表 (uL+uR)/2；中点浮点舍入到 uL 时用 uR；宽度 uR-uL",
        "all_negative": "u_max<1 用 (u_max+1)/2；u_max=1 用 np.nextafter(1.0,+inf)；宽度 1-u_max（u_max=1 时记 0）",
    },
    "compare": ["F1 整数分子分母交叉相乘", "平局比较 Recall", "再比较平台宽度", "再选较低代表阈值"],
    "forbidden": ["np.isclose 合并近分数", "四舍五入选阈值", "recall_floor", "历史阈值0.11 tie-break", "每来源自选阈值"],
}

GATE = {
    "f1_min": 0.894130,
    "exact_check": "2TP*1000000 >= 894130*(2TP+FP+FN)",
    "recall_note": "Recall 为 F1 平局比较项与披露项，不设独立下限",
    "scope": "内层选择流程的1100张外层预测",
}

N3_ANCHOR = {
    "baseline_json": "configs/frozen_candidates/20260830_n3_submission_baseline.json",
    "authoritative_oof": "F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv",
    "authoritative_oof_sha256": "dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0",
    "threshold": 0.03267567345,
    "expected": {"tp": 818, "fp": 158, "fn": 46, "tn": 78, "f1": 0.889130, "recall": 0.946759},
    "protocol_note": "N3 为历史 pooled 全局阈值；本轮为嵌套内层选择，协议不同，不作同协议排行榜",
}

SOURCE_CSV = "data/n3_20260820/official1100_grouped_folds.csv"
SOURCE_CSV_SHA256 = "30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d"
LABELS_JSON = "train/train_image.json"
COCO_JSON = "train/train_coco.json"
IMAGES_DIR = "train/images"

# ---------------------------------------------------------------------------
# 2026-10-02 复审修订（R1/R2/R4/R6）共享合同
# ---------------------------------------------------------------------------

# R1：唯一 save_dir 合同。ultralytics save_dir = project/name；本协议固定
# project=tasks/<task_id>、name=train，权重位于 save_dir/weights/。
# 训练/评分/manifest/completion/导出/predict全部只经这些函数取路径。
def task_dir(run_root: str | Path, task_id: str) -> Path:
    return Path(run_root) / "tasks" / task_id


def task_save_dir(run_root: str | Path, task_id: str) -> Path:
    return task_dir(run_root, task_id) / "train"


def task_last_pt(run_root: str | Path, task_id: str) -> Path:
    return task_save_dir(run_root, task_id) / "weights" / "last.pt"


# R2：余弦数值合同。唯一量化点=写入 view_cosines.npy 时 cast FP32；
# heads/export/predict/acceptance 只消费该 FP32 值（可升 F64 做算术）。
COSINE_NUMERIC_CONTRACT = {
    "compute": "image_f32(L2归一)与text_f32(L2归一)均升float64后einsum",
    "quantize_to": "float32",
    "authoritative": "semantic/view_cosines.npy 的FP32值（唯一量化点）",
    "downstream": "所有下游将该FP32值升F64计算；禁止以未量化的F64重建值替代",
    "rebuild_check": "独立重建=(同输入F64 einsum)→cast FP32→与保存值逐位相等",
}

# R6：YOLO派生标签越界框政策（2026-10-02勘误，见
# docs/coordination/reports/metric_advancement/派生标签越界框政策勘误_20261002.md）
BOX_DERIVATION_POLICY = {
    "frame": "EXIF纠正后画面（与COCO width/height、bbox坐标帧一致）",
    "policy": "矩形与画面求交(intersection)；x1=max(0,x), y1=max(0,y), x2=min(cw,x+w), y2=min(ch,y+h)",
    "normalized": "cx=(x1+x2)/2/cw, cy=(y1+y2)/2/ch, nw=(x2-x1)/cw, nh=(y2-y1)/ch，9位小数写入",
    "degenerate": "交叠后面积≤0的框丢弃并逐条披露（本池0例）",
    "epsilon_class": "越界∈(0,1e-9]px 记为浮点末位类，单独披露，不计作真实越界",
    "real_class": "越界>1e-9px 记为真实越界，逐条披露ann_id与前后值",
    "official_untouched": "官方COCO原件不修改；派生仅在新运行空间生成",
}

EXPECTED_FOLD_TABLE = [
    {"fold": 0, "source_family": "0ceaac62c19eb77b75d3d34475d3615e", "pos": 0, "neg": 8, "total": 8},
    {"fold": 1, "source_family": "20250526_firesmoke", "pos": 57, "neg": 25, "total": 82},
    {"fold": 2, "source_family": "20260116_fs_sjt", "pos": 339, "neg": 147, "total": 486},
    {"fold": 3, "source_family": "20260320_sjt_fs", "pos": 178, "neg": 9, "total": 187},
    {"fold": 4, "source_family": "raw_fire_relabel_dp", "pos": 290, "neg": 47, "total": 337},
]

# 有序 (i,j) i<j 的双排除训练图数
EXPECTED_DIJ_TRAIN_COUNTS = {"01": 1010, "02": 606, "03": 905, "04": 755, "12": 532, "13": 831, "14": 681, "23": 427, "24": 277, "34": 576}
EXPECTED_EO_TRAIN_COUNTS = {"0": 1092, "1": 1018, "2": 614, "3": 913, "4": 763}

DISPUTED_SAMPLES_SOURCE = "configs/image_classifier_20261001/protocol.json"
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261002

# 语义分支特征定义
SEMANTIC_FEATURES = {
    "S8": "X[:, V0, :]（整图8维cosine）",
    "S16": "concat(X[:, V0, :], max(X[:, V1:V5, :], axis=view))；局部最大仅含四角视图，不含V0",
}


def build_draft_protocol() -> dict:
    """构建草稿协议（不含执行期才可核实的机械字段）。"""
    return {
        "schema_version": 1,
        "plan": "docs/coordination/项目审视与指标提升推进计划_执行交接版_20261002.md",
        "created": "2026-10-02",
        "claim": "来源隔离内部验证；非独立盲测、非官方测试成绩",
        "branches": {
            "S8": {"kind": "semantic", "feature": SEMANTIC_FEATURES["S8"], "score": "P(y=1)"},
            "S16": {"kind": "semantic", "feature": SEMANTIC_FEATURES["S16"], "score": "P(y=1)"},
            "YN": {"kind": "detector", "arch": "yolo11n", "score": "三seed最大fire框分数均值"},
            "YS": {"kind": "detector", "arch": "yolo11s", "score": "三seed最大fire框分数均值"},
        },
        "branch_priority": BRANCH_PRIORITY,
        "seeds": SEEDS,
        "model": {
            "siglip_model_id": SIGLIP_MODEL_ID,
            "siglip_revision": SIGLIP_REVISION,
            "yolo_assets_release": YOLO_ASSETS_RELEASE,
            "yolo_assets": YOLO_ASSETS,
        },
        "prompts": PROMPTS,
        "tokenizer": {"lowercase": True, "padding": "max_length", "max_length": 64, "truncation": True},
        "preprocessing": PREPROCESSING,
        "cosine_numeric_contract": COSINE_NUMERIC_CONTRACT,
        "box_derivation_policy": BOX_DERIVATION_POLICY,
        "task_layout": "tasks/<task_id>/train 为ultralytics save_dir；权重在 train/weights/last.pt（唯一路径合同）",
        "head": HEAD_CONFIG,
        "detector_overrides": DETECTOR_OVERRIDES,
        "detector_inference": DETECTOR_INFERENCE,
        "threshold_rule": THRESHOLD_RULE,
        "gate": GATE,
        "n3_anchor": N3_ANCHOR,
        "inputs": {
            "images_dir": IMAGES_DIR,
            "labels_json": LABELS_JSON,
            "coco_json": COCO_JSON,
            "source_csv": SOURCE_CSV,
            "source_csv_sha256": SOURCE_CSV_SHA256,
        },
        "expected_fold_table": EXPECTED_FOLD_TABLE,
        "expected_dij_train_counts": EXPECTED_DIJ_TRAIN_COUNTS,
        "expected_eo_train_counts": EXPECTED_EO_TRAIN_COUNTS,
        "disputed_samples_source": DISPUTED_SAMPLES_SOURCE,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "smoke": {"task_id": SMOKE_TASK_ID, "image_count": SMOKE_IMAGE_COUNT, "seed": SMOKE_SEED},
        "counts": {
            "semantic_head_fits": 50,   # 2分支 × (20内层 + 5外层)
            "detector_trainings": 90,   # 2架构 × (10 Dij + 5 Eo) × 3 seed
            "dij_tasks": 10,
            "eo_tasks": 5,
        },
        "naming": {
            "task_examples": ["YS_D24_seed20260722", "YN_E2_seed20260721", "S8_inner_o0_i1", "S16_outer_o4"],
            "dij_reuse": "每个Dij三seed模型服务有向(o=i,inner=j)与(o=j,inner=i)两角色；训练一致才可复用",
        },
        "isolation_contract": {
            "inner_head_oi": "标签仅允许来自除o/i外三来源",
            "inner_threshold_and_branch": "仅除o外四来源的内层OOF",
            "outer_model": "除o外四来源",
            "outer_metric": "模型/阈值/分支封存后才读取Fo标签",
            "final": "仅全部官方1100训练侧",
        },
        "stop_conditions": [
            "哈希/成员错配", "非有限数", "损坏缓存", "类/框映射错误", "版本/精度/batch漂移",
            "真实标签一致性失败", "未经确认的收费条件",
        ],
    }
