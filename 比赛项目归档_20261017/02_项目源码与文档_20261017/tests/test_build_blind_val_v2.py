"""验证 blind_val_v2 分组划分、锁箱标签隔离、YAML 路径绑定。

本测试文件遵守 R1-R6 返工要求：
- 不依赖 ``bypass_yaml_binding``；所有 ``build_dataset`` 调用通过临时 YAML 绑定。
- 不写硬编码 F:/ 路径；所有路径来自 ``tmp_path`` 内构造的临时 YAML。
"""
import csv
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, ".")

import scripts.build_blind_val_v2 as builder
from scripts.build_blind_val_v2 import assign_group_splits, build_dataset


def sample_rows():
    rows = []
    for source, family, label, category, reserved in [
        ("dev_source", "d1", "1", "clear_flame", "dev"),
        ("dev_source", "d2", "0", "clear_background", "dev"),
        ("lock_source", "l1", "1", "small_far_fire", "lockbox"),
        ("lock_source", "l2", "0", "smoke_no_flame", "lockbox"),
        ("flex_source", "f1", "1", "smoke_with_flame", ""),
        ("flex_source", "f2", "0", "reflection", ""),
    ]:
        for index in range(2):
            rows.append({
                "candidate_id": f"{family}_{index}",
                "source_id": source,
                "family": family,
                "label": label,
                "category": category,
                "reserved_split": reserved,
                "lockbox_unranked": "true" if reserved == "lockbox" else "false",
                "synthetic_aug": "false",
                "no_model_probing": "true" if reserved == "lockbox" else "false",
            })
    return rows


def _write_intake(tmp_path, rows):
    source_dir = tmp_path / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        image = source_dir / f"source_{index}.png"
        Image.new("RGB", (8, 8), (index * 20, 10, 10)).save(image)
        row.update({
            "source_path": str(image),
            "difficulty": "medium",
            "review_status": "accepted",
            "reviewer": "test",
            "leakage_status": "eligible",
            "audit_sha256": "",
        })
    intake = tmp_path / "audited.csv"
    with intake.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return intake


def _write_yaml(tmp_path, *, output_root: Path, custodian_root: Path) -> Path:
    """把 YAML 写入 tmp_path；路径严格匹配 output_root / custodian_root。"""
    yaml_path = tmp_path / "validation_sets.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        "blind_val_v2:\n"
        "  images_by_split:\n"
        f"    dev: {(output_root / 'images').as_posix()}\n"
        f"    lockbox: {(custodian_root / 'images').as_posix()}\n"
        "  labels_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'labels_image_dev.json').as_posix()}\n"
        f"    lockbox: {(custodian_root / 'labels_image_lockbox_private.json').as_posix()}\n"
        "  manifests_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'manifest_dev.csv').as_posix()}\n"
        f"    lockbox: {(custodian_root / 'manifest_lockbox_private.csv').as_posix()}\n",
        encoding="utf-8",
    )
    return yaml_path


# ---------------------------------------------------------------------------
# 1. assign_group_splits 内部行为（与 YAML 无关）
# ---------------------------------------------------------------------------


def test_assign_group_splits_is_deterministic_and_keeps_sources_together():
    first = assign_group_splits(sample_rows(), lockbox_ratio=0.4, seed=17)
    second = assign_group_splits(sample_rows(), lockbox_ratio=0.4, seed=17)
    assert [row["split"] for row in first] == [row["split"] for row in second]
    by_family = {}
    for row in first:
        by_family.setdefault((row["source_id"], row["family"]), set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_family.values())
    assert by_family[("dev_source", "d1")] == {"dev"}
    assert by_family[("lock_source", "l1")] == {"lockbox"}
    by_source = {}
    for row in first:
        by_source.setdefault(row["source_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_source.values())


# ---------------------------------------------------------------------------
# 2. build_dataset 完整行为（受 R1+R2+R3+R4 约束）
# ---------------------------------------------------------------------------


def _build_with_yaml(tmp_path, rows, *, copy_images: bool = True,
                     output_root: Path | None = None,
                     custodian_root: Path | None = None,
                     images_dir: Path | None = None,
                     images_dir_lockbox: Path | None = None):
    """封装：写临时 YAML + intake + 调 build_dataset。"""
    output_root = output_root or (tmp_path / "dataset")
    custodian_root = custodian_root or (tmp_path / "custodian")
    yaml_path = _write_yaml(tmp_path, output_root=output_root, custodian_root=custodian_root)
    intake = _write_intake(tmp_path / "intake", rows)
    return build_dataset(
        intake,
        output_root,
        custodian_root,
        copy_images=copy_images,
        minimum_images=1,
        minimum_sources=1,
        images_dir=images_dir,
        images_dir_lockbox=images_dir_lockbox,
        validation_sets_path=yaml_path,
    )


def test_build_dataset_writes_lockbox_labels_outside_main_dataset(tmp_path):
    rows = sample_rows()[:8]
    summary = _build_with_yaml(tmp_path, rows)
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"

    assert summary["n_dev"] == 4
    assert "n_lockbox" not in summary
    assert "seed" not in summary
    assert "output_dir" not in summary
    assert (output / "metadata" / "labels_image_dev.json").exists()
    assert not (output / "metadata" / "labels_image_lockbox_private.json").exists()
    assert (private / "labels_image_lockbox_private.json").exists()
    dev_labels = json.loads((output / "metadata" / "labels_image_dev.json").read_text())
    lock_labels = json.loads((private / "labels_image_lockbox_private.json").read_text())
    assert {row["file_name"] for row in dev_labels}.isdisjoint(
        {row["file_name"] for row in lock_labels}
    )
    private_report = json.loads(
        (private / "build_report_private.json").read_text(encoding="utf-8")
    )
    assert private_report["n_lockbox"] == 4
    assert private_report["source_overlap"] == 0
    assert private_report["seed"] == 20260715
    assert private_report["images_dir_lockbox"] == (private / "images").resolve().as_posix()


def test_lockbox_images_separate_from_dev(tmp_path):
    rows = sample_rows()[:8]
    # output_root 与 dev_imgs.parent 严格相等（YAML 推导）。
    output_root = tmp_path / "dataset"
    private = tmp_path / "private"
    dev_imgs = output_root / "images"
    lk_imgs = private / "custom_images"
    # YAML 的 dev images 必须等于 dev_imgs，lockbox images 必须等于 lk_imgs。
    yaml_path = tmp_path / "validation_sets.yaml"
    yaml_path.write_text(
        "blind_val_v2:\n"
        "  images_by_split:\n"
        f"    dev: {dev_imgs.as_posix()}\n"
        f"    lockbox: {lk_imgs.as_posix()}\n"
        "  labels_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'labels_image_dev.json').as_posix()}\n"
        f"    lockbox: {(private / 'labels_image_lockbox_private.json').as_posix()}\n"
        "  manifests_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'manifest_dev.csv').as_posix()}\n"
        f"    lockbox: {(private / 'manifest_lockbox_private.csv').as_posix()}\n",
        encoding="utf-8",
    )
    intake = _write_intake(tmp_path / "intake2", rows)
    summary = build_dataset(
        intake,
        output_root,
        private,
        copy_images=True,
        minimum_images=1,
        minimum_sources=1,
        images_dir=dev_imgs,
        images_dir_lockbox=lk_imgs,
        validation_sets_path=yaml_path,
    )
    assert summary["n_dev_images"] >= 1
    assert lk_imgs.exists()
    assert dev_imgs.exists()
    lk_files = {p.name for p in lk_imgs.iterdir() if p.is_file()}
    dev_files = {p.name for p in dev_imgs.iterdir() if p.is_file()}
    assert lk_files, "lockbox images 目录为空，builder 未实际写入 lockbox 图片"
    assert lk_files.isdisjoint(dev_files), "lockbox 图片泄露进 dev images 目录"

    with (output_root / "metadata" / "manifest_public.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        public = list(csv.DictReader(handle))
    assert public
    assert {row["split"] for row in public} == {"dev"}
    assert {row["image_root"] for row in public} == {str(dev_imgs.resolve())}
    assert str(lk_imgs.resolve()) not in json.dumps(summary, ensure_ascii=False)


def test_lockbox_labels_split_physically_separate(tmp_path):
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "private"
    yaml_path = _write_yaml(tmp_path, output_root=output, custodian_root=private)
    intake = _write_intake(tmp_path / "intake3", rows)
    summary = build_dataset(
        intake, output, private,
        copy_images=False, minimum_images=1, minimum_sources=1,
        validation_sets_path=yaml_path,
    )
    assert summary["n_dev"] == 4
    dev_labels_path = output / "metadata" / "labels_image_dev.json"
    assert dev_labels_path.exists()
    private_lock = private / "labels_image_lockbox_private.json"
    assert private_lock.exists()
    with (output / "metadata" / "manifest_dev.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        dev_manifest_text = handle.read()
    assert "labels_image_lockbox_private" not in dev_manifest_text
    public_manifest = (output / "metadata" / "manifest_public.csv").read_text(
        encoding="utf-8-sig"
    )
    assert "labels_image_lockbox_private" not in public_manifest


def test_public_csv_and_json_do_not_disclose_lockbox_metadata(tmp_path):
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    yaml_path = _write_yaml(tmp_path, output_root=output, custodian_root=private)
    intake = _write_intake(tmp_path / "intake4", rows)
    build_dataset(
        intake, output, private,
        copy_images=True, minimum_images=1, minimum_sources=1,
        validation_sets_path=yaml_path,
    )

    with (private / "manifest_lockbox_private.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        lockbox_rows = list(csv.DictReader(handle))
    lockbox_names = {row["file_name"] for row in lockbox_rows}
    assert lockbox_names

    public_text = "\n".join(
        path.read_text(encoding="utf-8-sig")
        for path in sorted(output.rglob("*"))
        if path.suffix.lower() in {".csv", ".json"}
    )
    # R4: 公开文件不得含 lockbox 私有文件名/hash/source_id/family。
    for file_name in lockbox_names:
        assert file_name not in public_text
    for image_hash in {row["sha256"] for row in lockbox_rows}:
        assert image_hash not in public_text
    private_root = private.resolve().as_posix()
    private_root_json = json.dumps(private_root, ensure_ascii=False)[1:-1]
    # R4: 公开文件不得出现绝对本机路径；这是私有路径，但其 as_posix 形式也不应外露。
    assert private_root not in public_text
    assert private_root_json not in public_text
    assert "lock_source" not in public_text
    assert "build_report_private" not in public_text
    assert "split_plan_private" not in public_text

    private_report = json.loads(
        (private / "build_report_private.json").read_text(encoding="utf-8")
    )
    private_text = json.dumps(private_report, ensure_ascii=False)
    assert private_report["custodian_dir"] == private_root
    assert private_root_json in private_text
    assert "lock_source" in private_text
    assert "private_file_sha256" in private_text


# ---------------------------------------------------------------------------
# 3. R1+R2: YAML 路径绑定 — 不允许任何绕过通道
# ---------------------------------------------------------------------------


def test_r1_no_bypass_kwarg_in_function_signature():
    """R1: build_dataset 函数签名不得含 bypass_yaml_binding。"""
    import inspect
    sig = inspect.signature(build_dataset)
    assert "bypass_yaml_binding" not in sig.parameters, (
        "build_dataset 不应再提供 bypass_yaml_binding 参数"
    )


def test_r1_cli_no_bypass_flag(monkeypatch):
    """R1: CLI 不得暴露 --bypass-yaml-binding。"""
    captured = {}

    def fake_build_dataset(*args, **kwargs):
        captured.update(kwargs)
        return {"n_dev": 0}

    monkeypatch.setattr(builder, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(sys, "argv", [
        "build_blind_val_v2.py",
        "--input", "x.csv",
        "--output-dir", "out",
        "--custodian-dir", "private",
        "--bypass-yaml-binding",  # noqa: argparse 必须立刻报错
    ])
    with pytest.raises(SystemExit) as exc_info:
        builder.main()
    assert exc_info.value.code != 0, "CLI 必须拒绝 --bypass-yaml-binding"
    assert "bypass_yaml_binding" not in captured, (
        "bypass_yaml_binding 不应被传递给 build_dataset"
    )
    # 验证 argparse 错误消息包含 unknown flag
    import io
    from contextlib import redirect_stderr
    buf = io.StringIO()
    with redirect_stderr(buf):
        try:
            builder.main([
                "--input", "x.csv",
                "--output-dir", "out",
                "--custodian-dir", "private",
                "--bypass-yaml-binding",
            ])
        except SystemExit:
            pass
    err_text = buf.getvalue()
    assert "unrecognized arguments" in err_text or "unknown" in err_text.lower()


def test_r2_output_dir_must_match_yaml(tmp_path):
    """R2: output_dir 与 YAML 推导的 images_by_split.dev.parent 不一致 → 抛错。"""
    rows = sample_rows()[:8]
    yaml_path = _write_yaml(tmp_path, output_root=tmp_path / "yaml_output",
                            custodian_root=tmp_path / "yaml_custodian")
    intake = _write_intake(tmp_path / "intake_r2a", rows)
    with pytest.raises(ValueError, match="output_dir 与 YAML 推导的公开输出根不一致"):
        build_dataset(
            intake, tmp_path / "wrong_output", tmp_path / "yaml_custodian",
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_r2_dev_metadata_path_must_match_yaml(tmp_path):
    """R2: dev labels/manifest 必须位于 output 根 metadata/ 下且文件名固定。"""
    yaml_path = tmp_path / "validation_sets.yaml"
    output_root = tmp_path / "out"
    custodian_root = tmp_path / "cust"
    # 故意把 labels 路径写到 metadata 之外
    yaml_path.write_text(
        "blind_val_v2:\n"
        "  images_by_split:\n"
        f"    dev: {(output_root / 'images').as_posix()}\n"
        f"    lockbox: {(custodian_root / 'images').as_posix()}\n"
        "  labels_by_split:\n"
        f"    dev: {(output_root / 'labels_image_dev.json').as_posix()}\n"  # 错位
        f"    lockbox: {(custodian_root / 'labels_image_lockbox_private.json').as_posix()}\n"
        "  manifests_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'manifest_dev.csv').as_posix()}\n"
        f"    lockbox: {(custodian_root / 'manifest_lockbox_private.csv').as_posix()}\n",
        encoding="utf-8",
    )
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_r2b", rows)
    with pytest.raises(ValueError, match="labels_by_split.dev 必须位于"):
        build_dataset(
            intake, output_root, custodian_root,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_r2_custodian_dir_must_match_yaml(tmp_path):
    """R2: custodian_dir 与 YAML 推导的 lockbox 保管根不一致 → 抛错。"""
    rows = sample_rows()[:8]
    output_root = tmp_path / "out"
    custodian_yaml = tmp_path / "yaml_custodian"
    yaml_path = _write_yaml(tmp_path, output_root=output_root,
                            custodian_root=custodian_yaml)
    intake = _write_intake(tmp_path / "intake_r2c", rows)
    with pytest.raises(ValueError, match="custodian_dir 与 YAML 推导的 lockbox 保管根"):
        build_dataset(
            intake, output_root, tmp_path / "wrong_custodian",
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_r2_lockbox_image_label_manifest_parent_must_be_consistent(tmp_path):
    """R2: YAML 中 lockbox images/labels/manifests 三者直接父目录必须相同。"""
    yaml_path = tmp_path / "validation_sets.yaml"
    output_root = tmp_path / "out"
    custodian_a = tmp_path / "cust_a"
    custodian_b = tmp_path / "cust_b"
    yaml_path.write_text(
        "blind_val_v2:\n"
        "  images_by_split:\n"
        f"    dev: {(output_root / 'images').as_posix()}\n"
        f"    lockbox: {(custodian_a / 'images').as_posix()}\n"
        "  labels_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'labels_image_dev.json').as_posix()}\n"
        f"    lockbox: {(custodian_b / 'labels_image_lockbox_private.json').as_posix()}\n"  # 不同父目录
        "  manifests_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'manifest_dev.csv').as_posix()}\n"
        f"    lockbox: {(custodian_a / 'manifest_lockbox_private.csv').as_posix()}\n",
        encoding="utf-8",
    )
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_r2d", rows)
    with pytest.raises(ValueError, match="三者直接父目录必须相同"):
        build_dataset(
            intake, output_root, custodian_a,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_r2_yaml_missing_blocks_before_any_io(tmp_path):
    """R2: YAML 缺失时必须在任何 mkdir/write 前失败。"""
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_r2e", rows)
    output_root = tmp_path / "out"
    custodian_root = tmp_path / "cust"
    with pytest.raises(ValueError):
        build_dataset(
            intake, output_root, custodian_root,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=tmp_path / "no_such_yaml.yaml",
        )
    assert not output_root.exists(), "YAML 缺失时 output_dir 不应被创建"
    assert not custodian_root.exists(), "YAML 缺失时 custodian_dir 不应被创建"


# ---------------------------------------------------------------------------
# 4. R3: 符号链接防护
# ---------------------------------------------------------------------------


def test_r3_rejects_symlink_custodian_dir(tmp_path):
    """R3: custodian_dir 自身是符号链接时必须拒绝。"""
    real_custodian = tmp_path / "real_custodian"
    real_custodian.mkdir()
    symlink_custodian = tmp_path / "symlink_custodian"
    try:
        symlink_custodian.symlink_to(real_custodian)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"无法在本平台创建符号链接：{exc}")
    rows = sample_rows()[:8]
    output_root = tmp_path / "out"
    yaml_path = _write_yaml(tmp_path, output_root=output_root,
                            custodian_root=tmp_path / "cust")
    intake = _write_intake(tmp_path / "intake_r3a", rows)
    with pytest.raises(ValueError, match="为符号链接"):
        build_dataset(
            intake, output_root, symlink_custodian,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_r3_rejects_symlink_in_parent_chain(tmp_path):
    """R3: 已存在的父组件为符号链接时必须拒绝。"""
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    symlink_parent = tmp_path / "symlink_parent"
    try:
        symlink_parent.symlink_to(real_parent)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"无法在本平台创建符号链接：{exc}")
    custodian_root = symlink_parent / "cust"  # 父组件 symlink_parent 是符号链接
    rows = sample_rows()[:8]
    output_root = tmp_path / "out"
    yaml_path = _write_yaml(tmp_path, output_root=output_root,
                            custodian_root=tmp_path / "cust")
    intake = _write_intake(tmp_path / "intake_r3b", rows)
    with pytest.raises(ValueError, match="父组件.*为符号链接"):
        build_dataset(
            intake, output_root, custodian_root,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


# ---------------------------------------------------------------------------
# 5. R4: 公开产物不再泄漏 source/family/路径
# ---------------------------------------------------------------------------


def test_r4_public_manifest_has_minimal_fields(tmp_path):
    """R4: manifest_public.csv / manifest_dev.csv 仅含 file_name/split/sha256/image_root。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)

    for manifest in ("manifest_public.csv", "manifest_dev.csv"):
        path = output / "metadata" / manifest
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = handle.readline().rstrip("\r\n").split(",")
        assert header == ["file_name", "split", "sha256", "image_root"], (
            f"{manifest} 字段集合未最小化：{header}"
        )


def test_r4_dev_labels_have_no_source_or_family(tmp_path):
    """R4: dev 标签 JSON 不得含 source/source_id/family 字段。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)

    dev_labels = json.loads(
        (output / "metadata" / "labels_image_dev.json").read_text(encoding="utf-8")
    )
    assert dev_labels, "dev 标签不应为空"
    forbidden = {"source", "source_id", "family"}
    leaked = forbidden & set(dev_labels[0])
    assert not leaked, f"dev 标签泄露字段：{leaked}"
    required = {"file_name", "label", "category", "difficulty", "review_status", "used_for_training"}
    assert required.issubset(set(dev_labels[0])), f"dev 标签缺少必需字段：{required - set(dev_labels[0])}"


def test_r4_build_report_has_no_absolute_paths(tmp_path):
    """R4: build_report.json 不得含绝对本机路径。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)

    report = json.loads(
        (output / "metadata" / "build_report.json").read_text(encoding="utf-8")
    )
    forbidden = {"seed", "lockbox_ratio", "custodian_dir", "images_dir_lockbox",
                 "n_lockbox", "n_total", "lockbox_categories",
                 "lockbox_reserved_sources", "private_file_sha256",
                 "output_dir", "images_dir", "copied_images", "input"}
    leaked = forbidden & set(report)
    assert not leaked, f"公开 build_report.json 暴露私有字段：{leaked}"

    # controlled_file_sha256 的键必须是相对路径
    for key in report["controlled_file_sha256"]:
        assert not os.path.isabs(key), f"controlled_file_sha256 含绝对路径键：{key}"


# ---------------------------------------------------------------------------
# 6. 既有拓扑保护（与 YAML 无关）
# ---------------------------------------------------------------------------
# 注：R2 YAML 绑定已经覆盖了"传入路径与 YAML 不一致"的语义；拓扑互不嵌套约束
# 通过构造 YAML 中嵌套的 images_by_split 验证即可。


def test_topology_yaml_lockbox_inside_dev_images_blocks(tmp_path):
    """R2 补充：YAML 的 lockbox images_by_split 路径若位于 dev images_by_split 内则拒绝。"""
    output_root = tmp_path / "out"
    dev_imgs = output_root / "images"
    # 故意把 lockbox 写在 dev 内
    lk_imgs = dev_imgs / "leaked"
    yaml_path = tmp_path / "validation_sets.yaml"
    yaml_path.write_text(
        "blind_val_v2:\n"
        "  images_by_split:\n"
        f"    dev: {dev_imgs.as_posix()}\n"
        f"    lockbox: {lk_imgs.as_posix()}\n"
        "  labels_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'labels_image_dev.json').as_posix()}\n"
        f"    lockbox: {(output_root / 'images' / 'leaked' / 'labels_image_lockbox_private.json').as_posix()}\n"
        "  manifests_by_split:\n"
        f"    dev: {(output_root / 'metadata' / 'manifest_dev.csv').as_posix()}\n"
        f"    lockbox: {(output_root / 'images' / 'leaked' / 'manifest_lockbox_private.csv').as_posix()}\n",
        encoding="utf-8",
    )
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_nested", rows)
    with pytest.raises(ValueError, match="三者直接父目录必须相同|lockbox 图片目录必须与 dev"):
        build_dataset(
            intake, output_root, output_root / "images" / "leaked",
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_builder_rejects_lockbox_source_mixed_with_unreserved_family(tmp_path):
    rows = sample_rows()[:8]
    rows[4]["reserved_split"] = ""
    rows[4]["lockbox_unranked"] = "false"
    rows[4]["no_model_probing"] = "false"
    intake = _write_intake(tmp_path / "intake_mix", rows)
    output = tmp_path / "out"
    custodian = tmp_path / "custodian"
    yaml_path = _write_yaml(tmp_path, output_root=output, custodian_root=custodian)
    with pytest.raises(ValueError, match="所有候选都必须预留为 lockbox"):
        build_dataset(
            intake, output, custodian,
            minimum_images=1, minimum_sources=1,
            validation_sets_path=yaml_path,
        )


def test_cli_leaves_lockbox_image_root_unset_for_custodian_derivation(monkeypatch, tmp_path):
    captured = {}

    def fake_build_dataset(*args, **kwargs):
        captured.update(kwargs)
        return {"n_dev": 1}

    monkeypatch.setattr(builder, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(sys, "argv", [
        "build_blind_val_v2.py",
        "--input", str(tmp_path / "input.csv"),
        "--output-dir", str(tmp_path / "public"),
        "--custodian-dir", str(tmp_path / "custodian"),
    ])

    assert builder.main() == 0
    assert captured["images_dir_lockbox"] is None


# ---------------------------------------------------------------------------
# 7. CLI 默认调用测试（必须验证 R1+R2）
# ---------------------------------------------------------------------------


def test_cli_default_reads_yaml_and_binds_paths(monkeypatch, tmp_path):
    """CLI 默认走 YAML 绑定；bypass_yaml_binding 不应出现在 captured kwargs。"""
    output_root = tmp_path / "output"
    custodian = tmp_path / "custodian"
    yaml_path = _write_yaml(tmp_path, output_root=output_root, custodian_root=custodian)

    captured = {}

    def fake_build_dataset(*args, **kwargs):
        captured.update(kwargs)
        return {"n_dev": 0}

    monkeypatch.setattr(builder, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(sys, "argv", [
        "build_blind_val_v2.py",
        "--input", str(tmp_path / "input.csv"),
        "--output-dir", str(output_root),
        "--custodian-dir", str(custodian),
        "--validation-sets", str(yaml_path),
    ])
    assert builder.main() == 0
    assert "bypass_yaml_binding" not in captured
    assert captured["validation_sets_path"] == yaml_path


# ---------------------------------------------------------------------------
# 7. F1 修复：dev/lockbox 图像根在 resolve 前必须做软链检查
# ---------------------------------------------------------------------------


def test_r3_rejects_symlink_lockbox_images_dir_via_param(tmp_path):
    """F1: 传入 images_dir_lockbox 为指向权威 lockbox images 根的符号链接时必须拒绝。

    验证 raw_lk_images_dir 在 resolve 之前已经被 _assert_no_symlink_escape 检测。
    Windows 上 Path.symlink_to 可能报 OSError/NotImplementedError，跳过并注明原因。
    """
    real_lk_imgs = tmp_path / "real_lk_imgs"
    real_lk_imgs.mkdir()
    symlink_lk_imgs = tmp_path / "symlink_lk_imgs"
    try:
        symlink_lk_imgs.symlink_to(real_lk_imgs)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"无法在本平台创建符号链接：{exc}")

    output_root = tmp_path / "out"
    custodian_root = tmp_path / "cust"
    # YAML 的 lockbox images 路径必须与真实目录一致；测试用 symlink 覆盖时
    # YAML 路径会被解析到真实位置，但用户传入的 symlink 路径在 resolve 前被拦截。
    yaml_path = _write_yaml(tmp_path, output_root=output_root, custodian_root=custodian_root)
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_f1_lk", rows)
    with pytest.raises(ValueError, match="为符号链接"):
        build_dataset(
            intake, output_root, custodian_root,
            copy_images=False, minimum_images=1, minimum_sources=1,
            images_dir_lockbox=symlink_lk_imgs,
            validation_sets_path=yaml_path,
        )


def test_r3_rejects_symlink_dev_images_dir_via_param(tmp_path):
    """F1: 对 dev images_dir 也必须有对称测试。"""
    real_dev_imgs = tmp_path / "real_dev_imgs"
    real_dev_imgs.mkdir()
    symlink_dev_imgs = tmp_path / "symlink_dev_imgs"
    try:
        symlink_dev_imgs.symlink_to(real_dev_imgs)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"无法在本平台创建符号链接：{exc}")

    output_root = tmp_path / "out"
    custodian_root = tmp_path / "cust"
    yaml_path = _write_yaml(tmp_path, output_root=output_root, custodian_root=custodian_root)
    rows = sample_rows()[:8]
    intake = _write_intake(tmp_path / "intake_f1_dev", rows)
    with pytest.raises(ValueError, match="为符号链接"):
        build_dataset(
            intake, output_root, custodian_root,
            copy_images=False, minimum_images=1, minimum_sources=1,
            images_dir=symlink_dev_imgs,
            validation_sets_path=yaml_path,
        )


# ---------------------------------------------------------------------------
# 8. F2 修复：dev 标签最小字段 vs lockbox 私有标签完整字段
# ---------------------------------------------------------------------------


def test_f2_dev_labels_minimal_no_source(tmp_path):
    """F2: dev 标签不得含 source/source_id/family 字段。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)
    dev_labels = json.loads(
        (output / "metadata" / "labels_image_dev.json").read_text(encoding="utf-8")
    )
    assert dev_labels
    forbidden = {"source", "source_id", "family"}
    leaked = forbidden & set(dev_labels[0])
    assert not leaked, f"dev 标签不应含来源/家族字段；实际泄露 {leaked}"
    required = {"file_name", "label", "category", "difficulty", "review_status", "used_for_training"}
    assert required.issubset(set(dev_labels[0]))


def test_f2_lockbox_private_labels_contain_source_and_family(tmp_path):
    """F2: lockbox 私有标签必须含 source/source_id/family 字段（完整字段）。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)
    lockbox_labels = json.loads(
        (private / "labels_image_lockbox_private.json").read_text(encoding="utf-8")
    )
    assert lockbox_labels, "lockbox 私有标签不应为空"
    required = {"file_name", "label", "category", "difficulty", "source", "family",
                "review_status", "used_for_training"}
    leaked_or_missing = required ^ set(lockbox_labels[0])
    assert not leaked_or_missing, (
        f"lockbox 私有标签字段集合不正确；缺失/多余: {leaked_or_missing}"
    )
    # 具体验证 source 和 family 非空（数据来自 sample_rows）
    sample = lockbox_labels[0]
    assert sample["source"] != "", "lockbox 私有标签 source 不应为空"
    assert sample["family"] != "", "lockbox 私有标签 family 不应为空"


def test_f2_lockbox_labels_never_appear_in_public_root(tmp_path):
    """F2: 私有 lockbox 标签文件不出现在公开输出根。"""
    rows = sample_rows()[:8]
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)
    # 公开 output 目录下不应出现 labels_image_lockbox_private.json
    assert not (output / "labels_image_lockbox_private.json").exists()
    assert not (output / "metadata" / "labels_image_lockbox_private.json").exists()
    # 私有 private 目录下必须存在该文件
    assert (private / "labels_image_lockbox_private.json").exists()


def test_f2_dev_labels_no_source_field_despite_sample_having_source(tmp_path):
    """F2: 即使样本含 source/source_id/family，dev 标签 JSON 也不得含这些字段。"""
    rows = sample_rows()[:8]
    # 显式给一行加 source 字段（模拟 row 内已有 source/source_id/family）
    rows[0]["source"] = "should_not_leak"
    rows[0]["family"] = "should_not_leak"
    output = tmp_path / "dataset"
    private = tmp_path / "custodian"
    _build_with_yaml(tmp_path, rows, output_root=output, custodian_root=private)
    dev_labels = json.loads(
        (output / "metadata" / "labels_image_dev.json").read_text(encoding="utf-8")
    )
    dev_text = (output / "metadata" / "labels_image_dev.json").read_text(encoding="utf-8")
    # 搜索 "should_not_leak" 字符串在 dev 标签中不应出现
    assert "should_not_leak" not in dev_text, "dev 标签意外泄露 sample-level 字段"
    # 所有 dev 标签行均不含 source/source_id/family 字段
    for entry in dev_labels:
        assert "source" not in entry
        assert "source_id" not in entry
        assert "family" not in entry