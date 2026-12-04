"""B: 局部裁剪几何与决策的独立测试。不加载模型。"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_local_rules_20261124 as rules  # noqa: E402


def test_merge():
    assert rules.merge_boxes([[10, 20, 30, 40]]) == [10, 20, 30, 40]
    assert rules.merge_boxes([[10, 20, 30, 40], [50, 5, 60, 15]]) == [10, 5, 60, 40]
    try:
        rules.merge_boxes([])
    except ValueError:
        pass
    else:
        raise AssertionError("空输入应报错")
    return {"ok": True}


def test_workspace():
    assert rules.workspace_of([0, 0, 100, 100], [10, 20, 110, 120], 200, 200) == [10, 20, 110, 120]
    assert rules.workspace_of([0, 0, 1920, 1080], None, 1920, 1080) == [0, 0, 1920, 1080]
    return {"ok": True}


def test_four_crops():
    """矩形 [100,200,300,500]，工作区 [0,0,400,600]。"""
    kept, dropped = rules.peripheral_crops([100, 200, 300, 500], [0, 0, 400, 600], 400, 600)
    boxes = {item["side"]: item["box"] for item in kept}
    assert boxes["left"] == [0, 0, 100, 600], boxes
    assert boxes["right"] == [300, 0, 400, 600], boxes
    assert boxes["top"] == [0, 0, 400, 200], boxes
    assert boxes["bottom"] == [0, 500, 400, 600], boxes
    assert [item["side"] for item in kept] == ["left", "right", "top", "bottom"]
    return {"kept": kept}


def test_side_boundary():
    """任一边恰为 48 保留，47 丢弃。"""
    # left 宽 48 → 保留；right 宽 47 → 丢弃
    rect = [48, 100, 400 - 47, 500]
    kept, dropped = rules.peripheral_crops(rect, [0, 0, 400, 600], 400, 600)
    sides = {item["side"] for item in kept}
    assert "left" in sides, kept
    assert "right" not in sides, kept
    assert any(item["side"] == "right" and item["reason"] == "side_below_48" for item in dropped)
    return {"kept_sides": sorted(sides)}


def test_area_boundary():
    """面积恰为工作区 5% 保留，略小丢弃（宽度均 >=48，确保是面积规则在起作用）。"""
    workspace = [0, 0, 1000, 1000]  # 面积 1,000,000，5% = 50,000
    kept, dropped = rules.peripheral_crops([50, 0, 500, 1000], workspace, 1000, 1000)
    left = [item for item in kept if item["side"] == "left"]
    assert left and left[0]["box"] == [0, 0, 50, 1000], kept
    kept2, dropped2 = rules.peripheral_crops([49, 0, 500, 1000], workspace, 1000, 1000)
    assert not any(item["side"] == "left" for item in kept2), kept2
    assert any(item["side"] == "left" and item["reason"] == "area_below_5pct_workspace"
               for item in dropped2)
    return {"boundary_kept": left[0]["box"], "below_dropped": True}


def test_dedupe_and_clip():
    """矩形覆盖整幅宽度时，上/下与左/右可能退化成同一块，需去重；越界需裁回原图。"""
    kept, dropped = rules.peripheral_crops([0, 300, 1000, 400], [0, 0, 1000, 1000], 1000, 1000)
    sides = [item["side"] for item in kept]
    assert sides == ["top", "bottom"], sides
    # 工作区越界：裁剪必须裁回原图
    kept2, _dropped = rules.peripheral_crops([0, 0, 10, 10], [-50, -50, 2000, 2000], 1000, 800)
    for item in kept2:
        box = item["box"]
        assert 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 800, box
    return {"sides": sides, "clipped": [item["box"] for item in kept2]}


def test_decision():
    assert rules.decide([])[0] == 1
    assert rules.decide([])[1] == "local_insufficient"
    assert rules.decide([{"side": "left", "box": [0, 0, 1, 1], "p_local": 0.55}])[0] == 1
    assert rules.decide([{"side": "left", "box": [0, 0, 1, 1], "p_local": 0.5499}])[0] == 0
    candidate, status, _reason = rules.decide([
        {"side": "left", "box": [0, 0, 1, 1], "p_local": 0.10},
        {"side": "top", "box": [0, 0, 1, 1], "p_local": 0.80},
    ])
    assert candidate == 1 and status == "rescued_by_local"
    return {"ok": True}


def main():
    report = {
        "script": pathlib.Path(__file__).name,
        "protocol": rules.protocol_record(),
        "tests": {
            "merge": test_merge(),
            "workspace": test_workspace(),
            "four_crops": test_four_crops(),
            "side_boundary": test_side_boundary(),
            "area_boundary": test_area_boundary(),
            "dedupe_and_clip": test_dedupe_and_clip(),
            "decision": test_decision(),
        },
        "all_passed": True,
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "03_R0" / "B_局部几何测试_20261124.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
