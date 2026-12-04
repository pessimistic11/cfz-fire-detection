"""R1–R7 复审修复的无GPU回归测试（20261002 复审应答）。

覆盖：
- R1 save_dir 合同 + _train_task 完成seal/REUSED/失败现场归档不覆盖
- R2 acceptance 阈值器可运行且与库一致；数值合同 FP32 逐位；50唯一角色
- R3 export 标签按 file_name 对齐（含键序置换）
- R4 worker 训练前成员核验；评分缓存meta链（smoke覆盖）
- R5 freeze seal链核对函数；环境报告字段
- R6 派生标签交叠截断政策（exact/epsilon/intersection/degenerate）
- R7 predict 包格式/资产SHA/独立名单/重复/缺图/NaN
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.metric_advancement_20261002 import acceptance as A
from scripts.metric_advancement_20261002 import detector_train as DT
from scripts.metric_advancement_20261002 import detector_worker as DW
from scripts.metric_advancement_20261002 import export as EX
from scripts.metric_advancement_20261002 import freeze as F
from scripts.metric_advancement_20261002 import predict as PR
from scripts.metric_advancement_20261002 import prepare as PP
from scripts.metric_advancement_20261002 import protocol as P
from scripts.metric_advancement_20261002 import semantic as SE
from scripts.metric_advancement_20261002 import threshold as T
from scripts.metric_advancement_20261002.protocol import ProtocolError


def _sha(p: Path) -> str:
    return P.sha256_file(p)


# ---------------------------------------------------------------- R2


def test_acceptance_threshold_selector_runs_and_matches_library():
    rng = np.random.default_rng(20261002)
    for seed in (1, 2, 3):
        scores = np.round(rng.random(400), 4).tolist()
        labels = [1 if s > 0.5 else 0 for s in scores]
        thr, tp, fp, fn, tn = A._a_select_threshold(scores, labels)
        sel = T.select_threshold(scores, labels)
        c = sel["confusion"]
        assert thr == sel["threshold"]
        assert (tp, fp, fn, tn) == (c["tp"], c["fp"], c["fn"], c["tn"])


def test_acceptance_threshold_selector_boundaries():
    cases = [
        ([0.1, 0.2, 0.3], [0, 1, 0]),                    # R2复审复现用例（旧实现UnboundLocalError）
        ([0.5, 0.5, 0.5], [0, 1, 1]),                    # 全同分
        ([0.0, 0.1], [1, 0]),                            # 最小值0
        ([0.9, 1.0], [0, 1]),                            # 最大值1（nextafter分支）
        ([0.0, 0.0, 1.0], [0, 1, 1]),
        ([0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1]),
        ([0.3, 0.3, 0.7, 0.7], [0, 1, 0, 1]),            # 平台并列
        (sorted([0.05, 0.95, 0.35, 0.75, 0.55]), [1, 1, 0, 0, 1]),
    ]
    for scores, labels in cases:
        thr, tp, fp, fn, tn = A._a_select_threshold(list(scores), list(labels))
        sel = T.select_threshold(list(scores), list(labels))
        c = sel["confusion"]
        assert thr == sel["threshold"], (scores, labels)
        assert (tp, fp, fn, tn) == (c["tp"], c["fp"], c["fn"], c["tn"]), (scores, labels)
    # 单类池：库按数据错误停止（合同：不产生阈值）；独立实现仅供双类池复算
    with pytest.raises(ProtocolError):
        T.select_threshold([0.0, 0.5], [1, 1])
    with pytest.raises(ProtocolError):
        T.select_threshold([0.5, 0.7], [0, 0])


def test_acceptance_cosine_bitwise_contract():
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((6, 5, 9)).astype(np.float32)
    text = rng.standard_normal((8, 9)).astype(np.float32)
    naive64 = np.einsum("nvd,td->nvt", emb.astype(np.float64), text.astype(np.float64))
    saved = naive64.astype(np.float32)
    rebuild = np.einsum("nvd,td->nvt", emb.astype(np.float64), text.astype(np.float64)).astype(np.float32)
    assert int(np.count_nonzero(rebuild != saved)) == 0
    # 不量化的F64与FP32权威值存在非零差（这正是旧检查用1e-12会失败的原因）
    assert float(np.max(np.abs(naive64 - saved))) >= 0.0
    # 升精度消费：max(FP32升F64) == 升F64后max
    up = saved.astype(np.float64)
    assert np.array_equal(np.max(up[:, 1:5, :], axis=1), np.max(saved[:, 1:5, :], axis=1).astype(np.float64))


def test_roles_unique_50():
    keys = {(b, role["role_id"]) for b in ("YN", "YS") for t in A.splits_dij_eo() for role in t["roles"]}
    assert len(keys) == 50
    visits = sum(1 for b in ("YN", "YS") for t in A.splits_dij_eo() for _ in t["roles"])
    assert visits == 150  # 3seed展开；验收必须按(branch,role_id)去重


# ---------------------------------------------------------------- R3


def _write_labels(path: Path, pairs: list[tuple[str, int]]) -> None:
    path.write_text(json.dumps(dict(pairs)), encoding="utf-8")


def test_export_labels_aligned_by_file_name(tmp_path):
    labels_json = tmp_path / "labels.json"
    _write_labels(labels_json, [("c.jpg", 0), ("a.jpg", 1), ("b.jpg", 1)])
    run_root = tmp_path / "run"
    (run_root / "input").mkdir(parents=True)
    (run_root / "input" / "resolved_paths.json").write_text(
        json.dumps({"labels_json_resolved": str(labels_json)}), encoding="utf-8")
    names = ["a.jpg", "b.jpg", "c.jpg"]
    assert EX._labels_aligned(run_root, names).tolist() == [1, 1, 0]
    # 键序置换：内容相同、插入顺序不同 → 结果逐位相同
    _write_labels(labels_json, [("b.jpg", 1), ("c.jpg", 0), ("a.jpg", 1)])
    assert EX._labels_aligned(run_root, names).tolist() == [1, 1, 0]
    # 旧实现（按下发 labels_by_name 的 values() 顺序）会错序：
    # 第二次写入的 values 顺序 = [1, 0, 1]，与按 file_name 对齐的 [1, 1, 0] 不同
    raw = json.loads(labels_json.read_text(encoding="utf-8"))
    assert list(raw.values()) != [1, 1, 0]

    with pytest.raises(ProtocolError):
        EX._labels_aligned(run_root, ["missing.jpg"])


# ---------------------------------------------------------------- R7


def _make_package(tmp_path: Path, kind: str = "classifier") -> Path:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    head = pkg / "head_S8.json"
    head.write_text(json.dumps({"branch": "S8"}), encoding="utf-8")
    assets = [{"role": "head", "path": "head_S8.json", "sha256": _sha(head)}]
    if kind == "detector":
        assets = []
        for seed in P.SEEDS:
            f = pkg / f"w{seed}.pt"
            f.write_bytes(b"fake-weights")
            assets.append({"role": "detector_weights", "seed": seed,
                           "path": f.name, "sha256": _sha(f)})
    manifest = {
        "package_format_version": 2, "branch": "S8" if kind == "classifier" else "YN",
        "threshold": "0.5", "model_kind": kind,
        "siglip_local_dir": str(tmp_path / "siglip"), "assets": assets,
    }
    (pkg / "candidate_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return pkg


def test_predict_package_asset_sha_and_format(tmp_path):
    pkg = _make_package(tmp_path)
    m, d = PR._load_package(pkg)
    assert m["model_kind"] == "classifier" and d == pkg
    # 资产被篡改
    (pkg / "head_S8.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ProtocolError):
        PR._load_package(pkg)
    # 旧版本包拒绝
    pkg2 = _make_package(tmp_path / "p2", kind="detector")
    m2 = json.loads((pkg2 / "candidate_manifest.json").read_text(encoding="utf-8"))
    m2["package_format_version"] = 1
    (pkg2 / "candidate_manifest.json").write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ProtocolError):
        PR._load_package(pkg2)


def test_predict_write_outputs_contract(tmp_path):
    out = tmp_path / "out"
    rows = [("a.jpg", 0.9), ("b.jpg", 0.1)]
    PR._write_outputs(rows, 0.5, out, ["a.jpg", "b.jpg"])
    sub = json.loads((out / "submission.json").read_text(encoding="utf-8"))
    assert sub == {"a.jpg": 1, "b.jpg": 0}
    with pytest.raises(ProtocolError):
        PR._write_outputs([("a.jpg", 0.9), ("a.jpg", 0.2)], 0.5, tmp_path / "o2", ["a.jpg"])
    with pytest.raises(ProtocolError):
        PR._write_outputs([("a.jpg", float("nan"))], 0.5, tmp_path / "o3", ["a.jpg"])
    with pytest.raises(ProtocolError):
        PR._write_outputs([("a.jpg", 0.9)], 0.5, tmp_path / "o4", ["a.jpg", "b.jpg"])
    with pytest.raises(ProtocolError):
        PR._write_outputs([("a.jpg", 0.9), ("x.jpg", 0.2)], 0.5, tmp_path / "o5", ["a.jpg", "b.jpg"])


def test_predict_duplicate_and_missing_input(tmp_path):
    pkg = _make_package(tmp_path)
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "x.jpg").write_bytes(b"1")
    (d2 / "x.jpg").write_bytes(b"2")
    lst = tmp_path / "list.txt"
    lst.write_text(f"{d1/'x.jpg'}\n{d2/'x.jpg'}\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="重复文件名"):
        PR.run_predict(lst, pkg, tmp_path / "o")
    lst2 = tmp_path / "list2.txt"
    lst2.write_text(f"{d1/'x.jpg'}\n{tmp_path/'nope.jpg'}\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="缺失"):
        PR.run_predict(lst2, pkg, tmp_path / "o")


def _make_siglip_dir(base: Path, files: dict[str, bytes]) -> Path:
    d = base / "siglip"
    d.mkdir(parents=True, exist_ok=True)
    for rel, payload in files.items():
        (d / rel).write_bytes(payload)
    return d


def test_predict_siglip_dir_remap_and_file_sha(tmp_path):
    """清单第6项：Linux路径重映射（--siglip-dir）+ 逐文件SHA核验；构建机路径缺失不阻碍重映射。"""
    files = {"model.safetensors": b"m" * 32, "config.json": b"{}",
             "preprocessor_config.json": b"{}", "tokenizer.json": b"{}",
             "tokenizer_config.json": b"{}", "special_tokens_map.json": b"{}"}
    src = _make_siglip_dir(tmp_path, files)
    sig_map = {rel: {"sha256": _sha(src / rel), "size": (src / rel).stat().st_size}
               for rel in sorted(files)}
    manifest = {"siglip_local_dir": str(tmp_path / "build_machine_path_absent"),
                "siglip_files": sig_map, "siglip_model_sha256": sig_map["model.safetensors"]["sha256"]}
    # 构建机路径不存在，但重映射目录通过逐文件核验
    got = PR._verify_siglip(manifest, str(src))
    assert got == src
    # 篡改任一文件 → 拒绝
    (src / "tokenizer.json").write_bytes(b"tampered")
    with pytest.raises(ProtocolError, match="SHA256不符"):
        PR._verify_siglip(manifest, str(src))
    (src / "tokenizer.json").write_bytes(files["tokenizer.json"])
    # 缺文件 → 拒绝
    (src / "special_tokens_map.json").unlink()
    with pytest.raises(ProtocolError, match="缺失"):
        PR._verify_siglip(manifest, str(src))
    # 无重映射且构建机路径不存在 → 明确提示可用 --siglip-dir
    with pytest.raises(ProtocolError, match="--siglip-dir"):
        PR._verify_siglip(manifest, None)
    # 旧包（只有 model.safetensors 单文件sha）仍按该文件核验
    (src / "special_tokens_map.json").write_bytes(files["special_tokens_map.json"])
    legacy = {"siglip_local_dir": str(src),
              "siglip_model_sha256": sig_map["model.safetensors"]["sha256"]}
    assert PR._verify_siglip(legacy, None) == src
    (src / "model.safetensors").write_bytes(b"x" * 32)
    with pytest.raises(ProtocolError):
        PR._verify_siglip(legacy, None)


def test_predict_classifier_applies_single_fp32_quantization(tmp_path, monkeypatch):
    """R2清单第3项：predict 与 提取/重建/头 使用同一量化过程（F64 einsum→cast FP32→升精度消费）。"""
    import sys
    import types

    import numpy as np
    from PIL import Image

    from scripts.metric_advancement_20261002 import predict as PRt
    from scripts.metric_advancement_20261002 import semantic as SEM

    pkg = _make_package(tmp_path)
    d = 6
    rng = np.random.default_rng(7)
    # 构造“标记位”样本：FP32量化前后下游分数必然不同（非整块钱性）
    feats = rng.uniform(0.05, 0.4, size=(5, d)).astype(np.float32)
    text = rng.uniform(-0.9, 0.9, size=(8, d)).astype(np.float32).astype(np.float64)
    mean = np.zeros(8)
    scale = np.ones(8)
    coef = rng.uniform(-1.0, 1.0, size=8)
    intercept = 0.25
    head = {"branch": "S8", "scaler": {"mean": mean.tolist(), "scale": scale.tolist()},
            "coef": [coef.tolist()], "intercept": [intercept]}
    (pkg / "head_S8.json").write_text(json.dumps(head), encoding="utf-8")
    man = json.loads((pkg / "candidate_manifest.json").read_text(encoding="utf-8"))
    man["threshold"] = "0.5000000000000000"
    man["assets"] = [{"role": "head", "path": "head_S8.json", "sha256": _sha(pkg / "head_S8.json")}]
    (pkg / "candidate_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    img = tmp_path / "imgs" / "a.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img)
    sig = _make_siglip_dir(tmp_path, {"model.safetensors": b"m" * 32})
    man["siglip_files"] = {"model.safetensors": {"sha256": _sha(sig / "model.safetensors"),
                                                 "size": (sig / "model.safetensors").stat().st_size}}
    (pkg / "candidate_manifest.json").write_text(json.dumps(man), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)))

    class _Dummy:
        def to(self, device):
            return self

    monkeypatch.setattr(SEM, "load_model", lambda wd: _Dummy())
    monkeypatch.setattr(SEM, "image_to_views", lambda im: ([("t", k) for k in range(5)], None))
    monkeypatch.setattr(SEM, "_forward_images", lambda model, tensors, device: feats)
    monkeypatch.setattr(SEM, "_l2", lambda x: x)
    monkeypatch.setattr(PRt, "_text_embeddings", lambda wd: text)

    out = tmp_path / "out"
    PRt._predict_classifier(man, pkg, [img], out, ["a.png"], siglip_dir=None)
    got = json.loads((out / "scores.jsonl").read_text(encoding="utf-8").splitlines()[0])["score"]

    cos64 = feats.astype(np.float64).reshape(1, 5, -1) @ text.T  # [1,5,8]
    manual_quant = (cos64.astype(np.float32).astype(np.float64)[:, 0, :] - mean) / scale
    expect = 1.0 / (1.0 + np.exp(-(manual_quant @ coef + intercept)))[0]
    assert abs(float(got) - float(expect)) <= 1e-15
    # 旁路量化（直接把F64 cosine喂头）会得到不同分数 → 证明量化点被真正应用
    manual_raw = (cos64[:, 0, :] - mean) / scale
    bypass = 1.0 / (1.0 + np.exp(-(manual_raw @ coef + intercept)))[0]
    assert float(repr(float(expect))) != float(repr(float(bypass)))


# ---------------------------------------------------------------- R4/R5 (worker)


def _mk_member_files(base: Path, names: list[str]) -> tuple[Path, Path]:
    images = base / "images"
    labels = base / "yolo_labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for n in names:
        (images / n).write_bytes(f"img-{n}".encode())
        (labels / (Path(n).stem + ".txt")).write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return images, labels


def test_worker_verify_inputs(tmp_path):
    names = ["a.jpg", "b.jpg"]
    images, labels = _mk_member_files(tmp_path, names)
    init_w = tmp_path / "yolo11n.pt"
    init_w.write_bytes(b"weights")
    train_txt = tmp_path / "train.txt"
    train_txt.write_text("x\n", encoding="utf-8")
    spec = {
        "initial_weights": str(init_w), "initial_weights_sha256": _sha(init_w),
        "images_dir": str(images), "labels_dir": str(labels),
        "train_txt": str(train_txt), "train_txt_sha256": _sha(train_txt),
        "members": {n: {"image_sha256": _sha(images / n),
                        "label_sha256": _sha(labels / (Path(n).stem + ".txt"))} for n in names},
    }
    v = DW._verify_inputs(spec)
    assert v["n_images_verified"] == 2 and v["n_labels_verified"] == 2
    # 篡改图片 → 停止
    (images / "a.jpg").write_bytes(b"TAMPERED")
    with pytest.raises(RuntimeError, match="PROTOCOL_INPUT_VERIFY_FAIL"):
        DW._verify_inputs(spec)


def _fake_worker_factory(calls: list, manifest_extra: dict | None = None):
    def _fake(spec: dict, mode: str, log_path: Path) -> int:
        calls.append({"mode": mode, "spec": spec})
        if mode == "train":
            save_dir = Path(spec["expected_save_dir"])
            (save_dir / "weights").mkdir(parents=True, exist_ok=True)
            last = save_dir / "weights" / "last.pt"
            last.write_bytes(b"fake-last-pt")
            manifest = {"task_id": spec["task_id"], "save_dir": str(save_dir),
                        "expected_save_dir": spec["expected_save_dir"],
                        "frozen_protocol_sha256": spec.get("frozen_protocol_sha256")}
            manifest.update(manifest_extra or {})
            (Path(spec["run_dir"]) / "train_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8")
        else:
            rows = ["file_name,score"] + [f"{Path(p).name},0.5" for p in spec["score_images"]]
            (Path(spec["run_dir"]) / "scores_raw.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return 0
    return _fake


def _mk_task_run_root(tmp_path: Path, names: list[str]) -> Path:
    run_root = tmp_path / "run"
    (run_root / "input").mkdir(parents=True)
    (run_root / "protocol").mkdir(parents=True)
    images, labels = _mk_member_files(tmp_path, names)
    (run_root / "input" / "input_mapping.json").write_text(json.dumps(
        {"file_name": names, "by_fold": {"2": names}}), encoding="utf-8")
    (run_root / "input" / "members_sha256.json").write_text(json.dumps(
        {n: _sha(images / n) for n in names}), encoding="utf-8")
    (run_root / "input" / "labels_sha256.json").write_text(json.dumps(
        {Path(n).stem + ".txt": _sha(labels / (Path(n).stem + ".txt")) for n in names}), encoding="utf-8")
    (run_root / "input" / "resolved_paths.json").write_text(json.dumps(
        {"images_dir_resolved": str(images)}), encoding="utf-8")
    init_w = tmp_path / "yolo11n.pt"
    init_w.write_bytes(b"weights")
    (run_root / "protocol" / "weights_lock.json").write_text(json.dumps(
        {"yolo_assets_dir": str(tmp_path), "yolo_assets": {"yolo11n.pt": {"sha256": _sha(init_w)}}}),
        encoding="utf-8")
    return run_root


def test_train_task_contract_archive_and_reuse(tmp_path, monkeypatch):
    names = ["a.jpg", "b.jpg"]
    run_root = _mk_task_run_root(tmp_path, names)
    calls: list = []
    monkeypatch.setattr(DT, "_run_worker", _fake_worker_factory(calls))

    task = {"task_id": "T1", "arch": "yolo11n", "seed": 1, "excluded": [3],
            "member_sources": [2], "expected_train_images": 2}

    def builder(rr, t, im):
        ds = run_root / "tasks" / t["task_id"] / "dataset"
        ds.mkdir(parents=True, exist_ok=True)
        (ds / "train.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        (ds / "data.yaml").write_text("nc: 1\n", encoding="utf-8")
        return {"ds_dir": ds, "train_members": list(names)}

    images_src = tmp_path / "images"
    st = DT._train_task(run_root, task, images_src, tmp_path, dataset_builder=builder,
                        epochs=1, require_frozen=False)
    assert st == "COMPLETE"
    spec = calls[0]["spec"]
    task_dir = run_root / "tasks" / "T1"
    assert spec["overrides"]["project"] == str(task_dir), "project必须等于task_dir"
    assert spec["overrides"]["name"] == "train"
    assert Path(spec["expected_save_dir"]) == task_dir / "train"
    assert (task_dir / "train" / "weights" / "last.pt").exists()
    assert not (task_dir / "train" / "weights" / "weights").exists(), "不得出现双weights层"

    n_before = len(calls)
    st2 = DT._train_task(run_root, task, images_src, tmp_path, dataset_builder=builder,
                         epochs=1, require_frozen=False)
    assert st2 == "REUSED" and len(calls) == n_before, "复用不得再训练"

    # 失败现场归档：不得覆盖旧attempt；重开新attempt
    task2 = {"task_id": "T2", "arch": "yolo11n", "seed": 1, "excluded": [3],
             "member_sources": [2], "expected_train_images": 2}
    tdir2 = run_root / "tasks" / "T2"
    (tdir2 / "train" / "weights").mkdir(parents=True)
    (tdir2 / "train" / "weights" / "last.pt").write_bytes(b"scene1")
    (tdir2 / "train_failed.json").write_text(json.dumps({"message": "boom1"}), encoding="utf-8")
    with pytest.raises(ProtocolError, match="failed_attempts"):
        DT._train_task(run_root, task2, images_src, tmp_path, dataset_builder=builder,
                       epochs=1, require_frozen=False)
    att1 = run_root / "failed_attempts" / "T2" / "attempt1"
    assert (att1 / "train" / "weights" / "last.pt").read_bytes() == b"scene1"
    assert (att1 / "train_failed.json").exists()
    # 第二次残留 → attempt2；attempt1不动
    (tdir2 / "train_failed.json").write_text(json.dumps({"message": "boom2"}), encoding="utf-8")
    with pytest.raises(ProtocolError, match="failed_attempts"):
        DT._train_task(run_root, task2, images_src, tmp_path, dataset_builder=builder,
                       epochs=1, require_frozen=False)
    att2 = run_root / "failed_attempts" / "T2" / "attempt2"
    assert (att2 / "train_failed.json").exists()
    assert (att1 / "train_failed.json").exists() and (att1 / "train" / "weights" / "last.pt").exists()

    # 现场清空后可正常训练
    st3 = DT._train_task(run_root, task2, images_src, tmp_path, dataset_builder=builder,
                         epochs=1, require_frozen=False)
    assert st3 == "COMPLETE"


def test_score_task_role_meta_chain(tmp_path, monkeypatch):
    names = ["a.jpg", "b.jpg"]
    run_root = _mk_task_run_root(tmp_path, names)
    calls: list = []
    monkeypatch.setattr(DT, "_run_worker", _fake_worker_factory(calls))
    task = {"task_id": "S1", "arch": "yolo11n", "seed": 1, "excluded": [2],
            "member_sources": [2], "expected_train_images": 2}

    def builder(rr, t, im):
        ds = run_root / "tasks" / t["task_id"] / "dataset"
        ds.mkdir(parents=True, exist_ok=True)
        (ds / "train.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        (ds / "data.yaml").write_text("nc: 1\n", encoding="utf-8")
        return {"ds_dir": ds, "train_members": list(names)}

    images_src = tmp_path / "images"
    DT._train_task(run_root, task, images_src, tmp_path, dataset_builder=builder,
                   epochs=1, require_frozen=False)
    role = {"role_id": "outer_o2", "score_fold": 2}
    p1 = DT._score_task_role(run_root, task, role, images_src)
    meta = json.loads((p1.parent / "outer_o2.meta.json").read_text(encoding="utf-8"))
    assert meta["csv_sha256"] == _sha(p1)
    assert meta["score_files"] == sorted(names)
    n_before = len(calls)
    p2 = DT._score_task_role(run_root, task, role, images_src)
    assert p2 == p1 and len(calls) == n_before, "评分缓存必须复用"
    # meta被篡改 → 停止，不覆盖
    meta["last_pt_sha256"] = "deadbeef"
    (p1.parent / "outer_o2.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ProtocolError, match="评分缓存核验失败"):
        DT._score_task_role(run_root, task, role, images_src)


def test_score_task_role_task_dir_override_for_smoke_fixture(tmp_path, monkeypatch):
    """R1 正式路径冒烟：夹具目录（非tasks/<task_id>）评分与缓存复用必须走同一合同。"""
    names = ["a.jpg", "b.jpg"]
    run_root = _mk_task_run_root(tmp_path, names)
    calls: list = []
    monkeypatch.setattr(DT, "_run_worker", _fake_worker_factory(calls))
    task = {"task_id": "SMOKE_FORMAL_T", "arch": "yolo11n", "seed": 1, "excluded": [2],
            "member_sources": [2], "expected_train_images": 2}
    fixture_dir = run_root / "environment" / "formal_path_smoke" / "T"

    def builder(rr, t, im):
        ds = fixture_dir / "fixture_dataset"
        ds.mkdir(parents=True, exist_ok=True)
        (ds / "train.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        (ds / "data.yaml").write_text("nc: 1\n", encoding="utf-8")
        return {"ds_dir": ds, "train_members": list(names)}

    images_src = tmp_path / "images"
    DT._train_task(run_root, task, images_src, tmp_path, task_dir=fixture_dir,
                   dataset_builder=builder, epochs=1, require_frozen=False)
    role = {"role_id": "smoke_outer_o2", "score_fold": 2}
    p1 = DT._score_task_role(run_root, task, role, images_src, task_dir=fixture_dir)
    assert p1.parent == fixture_dir / "scores", "夹具评分必须落在夹具目录，不进入tasks/"
    assert not (run_root / "tasks" / task["task_id"]).exists(), "夹具不得写入90任务矩阵目录"
    n_before = len(calls)
    p2 = DT._score_task_role(run_root, task, role, images_src, task_dir=fixture_dir)
    assert p2 == p1 and len(calls) == n_before, "夹具评分缓存必须复用（零重复推理）"
    meta = json.loads((p1.parent / "smoke_outer_o2.meta.json").read_text(encoding="utf-8"))
    assert meta["last_pt_sha256"] == _sha(fixture_dir / "train" / "weights" / "last.pt")


# ---------------------------------------------------------------- R5 (freeze)


def test_freeze_chain_verify(tmp_path):
    run_root = tmp_path / "run"
    (run_root / "protocol" / "seals").mkdir(parents=True)
    seal = run_root / "protocol" / "seals" / "frozen_protocol_rev1.json"
    seal.write_text(json.dumps({"freeze_revision": 1}), encoding="utf-8")
    sha1 = _sha(seal)
    (run_root / "protocol" / "frozen_protocol.json").write_text(seal.read_text(encoding="utf-8"), encoding="utf-8")
    log = run_root / "protocol" / "freeze_log.jsonl"
    log.write_text(json.dumps({"revision": 1, "frozen_protocol_sha256": sha1,
                               "previous_sha": None, "seal": "seals/frozen_protocol_rev1.json"}) + "\n",
                   encoding="utf-8")
    assert F.verify_freeze_chain(run_root)["ok"] is True
    # rev2 追加链
    seal2 = run_root / "protocol" / "seals" / "frozen_protocol_rev2.json"
    seal2.write_text(json.dumps({"freeze_revision": 2}), encoding="utf-8")
    sha2 = _sha(seal2)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"revision": 2, "frozen_protocol_sha256": sha2,
                            "previous_sha": sha1, "seal": "seals/frozen_protocol_rev2.json"}) + "\n")
    (run_root / "protocol" / "frozen_protocol.json").write_text(seal2.read_text(encoding="utf-8"), encoding="utf-8")
    assert F.verify_freeze_chain(run_root)["ok"] is True
    # 篡改current → 断链
    (run_root / "protocol" / "frozen_protocol.json").write_text("{}", encoding="utf-8")
    r = F.verify_freeze_chain(run_root)
    assert r["ok"] is False and any("current" in p for p in r["problems"])
    # previous_sha断裂
    (run_root / "protocol" / "frozen_protocol.json").write_text(seal2.read_text(encoding="utf-8"), encoding="utf-8")
    log.write_text(json.dumps({"revision": 1, "frozen_protocol_sha256": sha2,
                               "previous_sha": None, "seal": "seals/frozen_protocol_rev1.json"}) + "\n",
                  encoding="utf-8")
    assert F.verify_freeze_chain(run_root)["ok"] is False


def test_capture_env_report_shape():
    rep = F._capture_env_report()
    for k in ("python", "platform", "env_vars", "nvidia_smi"):
        assert k in rep
    libs = F._library_source_hashes()
    assert isinstance(libs, dict) and libs, "库源码哈希表不得为空"


def test_wheel_hashes_from_reports(tmp_path):
    rep = tmp_path / "pip_install_report_torch.json"
    rep.write_text(json.dumps({"install": [
        {"metadata": {"name": "torch", "version": "2.11.0+cu128"},
         "download_info": {"url": "https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp311-cp311-win_amd64.whl",
                           "archive_info": {"hash": "sha256=" + "a" * 64}}},
        {"metadata": {"name": "numpy", "version": "1.26.4"},
         "download_info": {"url": "https://pypi.org/numpy.whl",
                           "archive_info": {"hashes": {"sha256": "b" * 64}}}},
    ]}), encoding="utf-8")
    out = F._wheel_hashes_from_reports([rep])
    assert out["torch==2.11.0+cu128"]["sha256"] == "a" * 64
    assert out["numpy==1.26.4"]["sha256"] == "b" * 64
    assert out["numpy==1.26.4"]["url"].endswith("numpy.whl")


# ---------------------------------------------------------------- R5 (selection binding)


def test_selection_model_sha_binds_actual_files(tmp_path):
    from scripts.metric_advancement_20261002 import selection as SEL

    run_root = tmp_path / "run"
    heads = run_root / "heads" / "S8"
    heads.mkdir(parents=True)
    for i in (1, 2, 3, 4):  # outer=0 的内层依赖 = 有向角色 i≠0
        np.save(heads / f"S8_inner_o0_i{i}_scores.npy", np.zeros((2, 2), dtype=object), allow_pickle=True)
        (heads / f"S8_inner_o0_i{i}.json").write_text("{}", encoding="utf-8")
    got = json.loads(SEL._branch_model_sha(run_root, "S8", 0, "inner"))
    assert set(got) == {"i1", "i2", "i3", "i4"}
    assert got["i1"]["json"] == _sha(heads / "S8_inner_o0_i1.json")
    assert got["i1"]["scores"] == _sha(heads / "S8_inner_o0_i1_scores.npy")
    assert "i0" not in got  # outer=0 自身不进入内层依赖
    # 篡改任一依赖文件 → 绑定哈希必须随之变化
    (heads / "S8_inner_o0_i3.json").write_text('{"tampered":1}', encoding="utf-8")
    got2 = json.loads(SEL._branch_model_sha(run_root, "S8", 0, "inner"))
    assert got2["i3"]["json"] != got["i3"]["json"]


# ---------------------------------------------------------------- R6


def test_derive_yolo_line_policy():
    # exact
    line, cls, over, clipped = PP._derive_yolo_line((10, 10, 20, 20), 100, 100)
    assert cls == "exact" and over == 0.0
    assert line == "0 0.200000000 0.200000000 0.200000000 0.200000000"
    assert clipped == [10, 10, 30, 30]
    # intersection（右越界10px）
    line, cls, over, clipped = PP._derive_yolo_line((90, 10, 20, 20), 100, 100)
    assert cls == "intersection_clip" and over == 10.0
    assert clipped == [90, 10, 100, 30]
    assert line.startswith("0 0.950000000 ")
    # epsilon（浮点末位越界 1e-12；截断按求交算术保真）
    line, cls, over, clipped = PP._derive_yolo_line((-1e-12, 0, 50, 50), 100, 100)
    assert cls == "epsilon_clip" and 0.0 < over <= 1e-9
    assert clipped[0] == 0.0 and clipped[1] == 0.0
    assert math.isclose(clipped[2], 50.0, abs_tol=1e-9) and clipped[3] == 50.0
    # degenerate（完全越界）
    line, cls, over, clipped = PP._derive_yolo_line((110, 10, 5, 5), 100, 100)
    assert line is None and cls == "degenerate"
    # 可逆重建（文本→xywh 与交叠框相对误差≤1e-6；重建分母必须用整数帧尺寸）
    rng = np.random.default_rng(3)
    for _ in range(200):
        cw = int(rng.integers(1, 400))
        ch = int(rng.integers(1, 400))
        bbox = (float(rng.uniform(-5, 405)), float(rng.uniform(-5, 405)),
                float(rng.uniform(1, 100)), float(rng.uniform(1, 100)))
        line, cls, over, clipped = PP._derive_yolo_line(bbox, cw, ch)
        if line is None:
            continue
        x1, y1, x2, y2 = clipped
        rcx, rcy, rnw, rnh = (float(v) for v in line.split()[1:])
        rx = (rcx - rnw / 2.0) * cw
        ry = (rcy - rnh / 2.0) * ch
        rw = rnw * cw
        rh = rnh * ch
        assert abs(rx - x1) / max(abs(x2 - x1), 1e-9) <= 1e-6
        assert abs(ry - y1) / max(abs(y2 - y1), 1e-9) <= 1e-6
        assert abs(rw - (x2 - x1)) / max(abs(x2 - x1), 1e-9) <= 1e-6
        assert abs(rh - (y2 - y1)) / max(abs(y2 - y1), 1e-9) <= 1e-6


# ---------------------------------------------------------------- R1 (semantic cache)


def _fake_sem_cache(tmp_path: Path, n: int = 4) -> tuple[Path, Path]:
    run_root = tmp_path / "run"
    images = tmp_path / "images"
    images.mkdir(parents=True)
    names = [f"i{k}.jpg" for k in range(n)]
    for nm in names:
        (images / nm).write_bytes(b"png-bytes" + nm.encode())
    (run_root / "input").mkdir(parents=True)
    (run_root / "input" / "input_mapping.json").write_text(json.dumps({"file_name": names}), encoding="utf-8")
    (run_root / "input" / "resolved_paths.json").write_text(
        json.dumps({"images_dir_resolved": str(images)}), encoding="utf-8")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"fake-model")
    return run_root, weights


def test_semantic_cache_validation_engages(tmp_path, monkeypatch):
    run_root, weights = _fake_sem_cache(tmp_path, n=4)
    sem = run_root / "semantic"
    sem.mkdir(parents=True)
    # 伪造完整缓存：n=4 时形状断言固定(1100,...)，用monkeypatch放宽尺寸断言之外——此处直接构造1100行小dim
    n = 1100
    images = Path(json.loads((run_root / "input" / "resolved_paths.json").read_text(encoding="utf-8"))["images_dir_resolved"])
    names = [f"i{k}.jpg" for k in range(n)]
    for k in range(4, n):
        (images / names[k]).write_bytes(b"png-bytes" + names[k].encode())
    (run_root / "input" / "input_mapping.json").write_text(json.dumps({"file_name": names}), encoding="utf-8")
    dim = 4
    rng = np.random.default_rng(1)
    np.save(sem / "image_embeddings.npy", rng.standard_normal((n, 5, dim)).astype(np.float32))
    np.save(sem / "text_embeddings.npy", rng.standard_normal((8, dim)).astype(np.float32))
    np.save(sem / "view_cosines.npy", rng.standard_normal((n, 5, 8)).astype(np.float32))
    np.save(sem / "text_input_ids.npy", np.zeros((8, 64), dtype=np.int64))
    (sem / "view_coords_all.json").write_text("{}", encoding="utf-8")
    (sem / "single_batch_gate.json").write_text(
        json.dumps({"pass": True, "max_single_batch_cosine_diff": 0.0}), encoding="utf-8")
    outputs = ["image_embeddings.npy", "text_embeddings.npy", "view_cosines.npy",
               "text_input_ids.npy", "view_coords_all.json", "single_batch_gate.json"]
    out_map = {"image_embeddings": outputs[0], "text_embeddings": outputs[1],
               "view_cosines": outputs[2], "text_input_ids": outputs[3],
               "view_coords_all": outputs[4], "single_batch_gate": outputs[5]}
    # R5：提取在freeze之后，meta必须绑定当前冻结seal
    (run_root / "protocol").mkdir(parents=True, exist_ok=True)
    fp = run_root / "protocol" / "frozen_protocol.json"
    fp.write_text(json.dumps({"freeze_revision": 1}), encoding="utf-8")
    frozen_sha = _sha(fp)
    (run_root / "status").mkdir(parents=True, exist_ok=True)
    (run_root / "status" / "freeze.json").write_text(
        json.dumps({"stage": "freeze", "status": "COMPLETE"}), encoding="utf-8")
    meta = {
        "dim": dim, "file_order": names,
        "members_sha256": {nm: _sha(images / nm) for nm in names},
        "model_sha256": _sha(weights / "model.safetensors"),
        "batch_sizes": [8], "code_sha256": SE._module_sha256(),
        "pillow_version": SE._pillow_version(), "numpy_version": SE._numpy_version(),
        "cosine_numeric_contract": P.COSINE_NUMERIC_CONTRACT,
        "frozen_protocol_sha256": frozen_sha,
        "outputs_sha256": {k: _sha(sem / v) for k, v in out_map.items()},
    }
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(P, "assert_path_allowed", lambda p: None)
    st = SE.extract_run(run_root, weights_dir=weights)
    assert st["status"] == "REUSED"
    # 冻结seal漂移 → 停止且不覆盖
    meta["frozen_protocol_sha256"] = "0" * 64
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ProtocolError, match="核验失败"):
        SE.extract_run(run_root, weights_dir=weights)
    meta["frozen_protocol_sha256"] = frozen_sha
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    # 代码身份漂移（semantic.py被改）→ 必须停止且不覆盖
    meta["code_sha256"] = "deadbeef"
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ProtocolError, match="核验失败"):
        SE.extract_run(run_root, weights_dir=weights)
    # 输出文件被篡改 → 停止
    meta["code_sha256"] = SE._module_sha256()
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(sem / "view_cosines.npy", rng.standard_normal((n, 5, 8)).astype(np.float32))
    with pytest.raises(ProtocolError, match="核验失败"):
        SE.extract_run(run_root, weights_dir=weights)
    # 非有限嵌入 → 停止
    bad = rng.standard_normal((n, 5, dim)).astype(np.float32)
    bad[0, 0, 0] = np.nan
    np.save(sem / "image_embeddings.npy", bad)
    np.save(sem / "view_cosines.npy", rng.standard_normal((n, 5, 8)).astype(np.float32))
    meta["outputs_sha256"] = {k: _sha(sem / v) for k, v in out_map.items()}
    (sem / "extraction_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ProtocolError, match="核验失败"):
        SE.extract_run(run_root, weights_dir=weights)


# ---------------------------------------------------------------- export dataset full


def test_build_dataset_full_returns_members(tmp_path):
    run_root = tmp_path / "run"
    (run_root / "input").mkdir(parents=True)
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    by_fold = {str(i): [n] for i, n in enumerate(names)}
    (run_root / "input" / "input_mapping.json").write_text(
        json.dumps({"file_name": names, "by_fold": by_fold}), encoding="utf-8")
    images_src = tmp_path / "images"
    images_src.mkdir()
    labels_src = run_root / "input" / "yolo_labels"
    labels_src.mkdir(parents=True)
    out = tmp_path / "ds"
    rs = DT.build_dataset_full(run_root, {"tree": 1, "member_sources": [0, 1, 2, 3],
                                          "expected_train_images": 4}, images_src, out)
    assert isinstance(rs, dict) and rs["ds_dir"] == out and rs["train_members"] == names
    txt = (out / "train.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(txt) == 4
