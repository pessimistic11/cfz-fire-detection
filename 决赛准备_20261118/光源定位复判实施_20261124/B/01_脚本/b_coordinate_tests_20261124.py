"""B: 坐标与逐图独立测试。不依赖标签，只用几何与像素一致性。

覆盖：视图框生成、上下文裁剪取整与截断、回映方向、像素同一性、去重条件。
"""
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_detector_20261124 as bd  # noqa: E402

PACKAGE = pathlib.Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")
sys.path.insert(0, str(PACKAGE / "01-代码"))
from visual_inference_20261118 import view_boxes  # noqa: E402


def test_view_boxes():
    """1920x1080 的 21 个视图与 21 视图缓存逐格一致。"""
    cache = pathlib.Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数/out/"
                         "A_21视图分数_20261124.jsonl")
    checked = 0
    with cache.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            expected = [list(box) for box in view_boxes(record["width"], record["height"])]
            assert expected == record["boxes"], f"视图框不一致 {record['id']}"
            checked += 1
            if checked >= 200:
                break
    return {"checked_images": checked, "views_per_image": 21, "match": True}


def test_context_arithmetic():
    """上下文裁剪：中心 1.5 倍、上左 floor、下右 ceil、再截断到原图。"""
    cases = [
        # (highest_box, w, h, expected)
        ((0, 0, 1920, 1080), 1920, 1080, [0, 0, 1920, 1080]),
        ((149, 299, 341, 491), 640, 640, [101, 251, 389, 539]),
        ((1152, 648, 1920, 1080), 1920, 1080, [960, 540, 1920, 1080]),
        ((0, 0, 576, 324), 1920, 1080, [0, 0, 720, 405]),
        ((1344, 756, 1920, 1080), 1920, 1080, [1200, 675, 1920, 1080]),
        ((896, 252, 1472, 576), 1920, 1080, [752, 171, 1616, 657]),
        # 冒烟实跑案例：960x544 的第 6 号视图
        ((224, 0, 512, 164), 960, 544, [152, 0, 584, 205]),
    ]
    rows = []
    for box, width, height, expected in cases:
        actual = bd.context_crop_of(box, width, height)
        assert actual == expected, f"上下文裁剪不符 {box}: {actual} != {expected}"
        # 属性检查：半开、在原图内、面积为中心 1.5 倍裁剪后截断
        left, top, right, bottom = actual
        assert 0 <= left < right <= width and 0 <= top < bottom <= height
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        assert left <= cx <= right and top <= cy <= bottom, "中心不在裁剪内"
        rows.append({"highest_box": list(box), "size": [width, height], "context": actual})
    return {"cases": rows, "count": len(rows)}


def test_offset_direction():
    """回映方向：框必须平移 +crop 原点，不是 -crop 原点。"""
    crop = [480, 0, 1920, 810]
    raw = [10.0, 20.0, 30.0, 40.0]
    out, _ = bd.postprocess_view([{"text_label": "window", "score": 0.9, "box": raw}],
                                 crop, 1920, 1080)
    assert out[0]["box"] == [490.0, 20.0, 510.0, 40.0], out[0]["box"]
    # 反向平移会得到负坐标，这里不可能出现
    assert all(value >= 0 for value in out[0]["box"])
    return {"crop": crop, "raw": raw, "mapped": out[0]["box"]}


def test_pixel_identity():
    """像素同一性：上下文框回映后的原图裁片，与上下文视图内同框裁片必须逐像素相等。"""
    import numpy as np
    from PIL import Image, ImageOps

    path = pathlib.Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/train/images/"
                        "20260116_fs_sjt_00000.jpg")
    with Image.open(path, formats=["JPEG"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    boxes = view_boxes(width, height)
    highest = boxes[2]
    plans, _highest, context = bd.plan_views(boxes, width, height, 2)
    assert plans[1] == (bd.VIEW_CONTEXT, context)
    sub = image.crop(tuple(context))
    # 取上下文视图内部一个已知框
    raw = [200.0, 100.0, 300.0, 200.0]
    mapped, _ = bd.postprocess_view([{"text_label": "window", "score": 0.9, "box": raw}],
                                    context, width, height)
    box = mapped[0]["box"]
    from_original = np.asarray(image.crop((int(box[0]), int(box[1]), int(box[2]), int(box[3]))))
    from_context = np.asarray(sub.crop((int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))))
    assert from_original.shape == from_context.shape == (100, 100, 3)
    assert np.array_equal(from_original, from_context), "回映后像素不相等"
    return {
        "highest_view_index": 2,
        "highest_box": [int(value) for value in highest],
        "context_crop": context,
        "raw_box_in_context": raw,
        "mapped_box_in_original": box,
        "pixel_equal": True,
        "shape": list(from_original.shape),
    }


def test_dedup_and_filters():
    """整图与上下文相同只跑一路；空框与超 30% 面积光源框被丢弃。"""
    plans, _highest, context = bd.plan_views(view_boxes(1920, 1080), 1920, 1080, 0)
    assert len(plans) == 1 and plans[0][1] == [0, 0, 1920, 1080], "整图最高分时未去重"
    assert context == [0, 0, 1920, 1080]

    huge = {"text_label": "window", "score": 0.9, "box": [0, 0, 1900, 1000]}  # 91.6%
    empty = {"text_label": "lamp", "score": 0.9, "box": [10, 10, 10, 20]}
    small = {"text_label": "lamp", "score": 0.9, "box": [10, 10, 60, 60]}
    out, diagnostics = bd.postprocess_view([huge, empty, small], [0, 0, 1920, 1080], 1920, 1080)
    assert len(out) == 1 and out[0]["box"] == [10.0, 10.0, 60.0, 60.0]
    assert diagnostics["dropped_light_area"] == 1
    assert diagnostics["dropped_empty"] == 1

    # 恰好 30% 面积应保留（包含等号）
    edge = {"text_label": "window", "score": 0.9, "box": [0, 0, 1920 * math.sqrt(0.3), 1080 * math.sqrt(0.3)]}
    out_edge, _diag = bd.postprocess_view([edge], [0, 0, 1920, 1080], 1920, 1080)
    assert len(out_edge) == 1, "恰好 30% 被误删"
    return {"dedup": True, "dropped_light_area": 1, "dropped_empty": 1, "edge_kept": True}


def test_label_normalization():
    """小写、去首尾空白与句点；角色判定与短语精确匹配。"""
    cases = {
        " Lamp. ": "lamp",
        "LIGHT BULB.": "light bulb",
        "vehicle headlight": "vehicle headlight",
        "window..": "window",
        "fire": "fire",
        "": "",
    }
    for raw, expected in cases.items():
        assert bd.normalize_label(raw) == expected, f"{raw!r} -> {bd.normalize_label(raw)!r}"
    roles = {
        "lamp": "light", "light bulb": "light", "vehicle headlight": "light",
        "headlight": "light", "window": "light", "doorway": "light",
        "flame": "flame", "fire": "other", "lamp post": "other", "": "other",
    }
    for label, expected in roles.items():
        assert bd.classify_label(label) == expected, f"{label} -> {bd.classify_label(label)}"
    return {"labels": list(cases), "roles": roles}


def main():
    report = {
        "script": pathlib.Path(__file__).name,
        "tests": {
            "view_boxes_vs_cache": test_view_boxes(),
            "context_arithmetic": test_context_arithmetic(),
            "offset_direction": test_offset_direction(),
            "pixel_identity": test_pixel_identity(),
            "dedup_and_filters": test_dedup_and_filters(),
            "label_normalization": test_label_normalization(),
        },
    }
    report["all_passed"] = True
    out = pathlib.Path(__file__).resolve().parents[1] / "02_冒烟" / "B_坐标与逐图独立测试_20261124.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
