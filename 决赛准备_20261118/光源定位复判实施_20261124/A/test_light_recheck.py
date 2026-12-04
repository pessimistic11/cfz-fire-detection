"""Synthetic geometry, validation and cache-join tests for the frozen rule."""

import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

from PIL import Image

from light_recheck import PROTOCOL_SHA256, analyze_image, context_box, decode_rgb, decide, np, probability, recheck
from run_a import code_hashes, evaluate, load_jsonl, sha_file, verify_file, write_json, write_jsonl


def canvas():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def visual(*hot, local=(0, 0, 30, 30)):
    boxes = [[0, 0, 100, 100], list(local), [60, 60, 90, 90]] + [[0, 65, 30, 95]] * 18
    logits = [-8.0] * 21
    for index, value in hot:
        logits[index] = value
    return boxes, logits


def detection(box, label="lamp", score=0.40):
    return {"text_label": label, "score": score, "box": box}


def detector_rows(*, whole=(), context=(), crop=None):
    rows = [{"status": "ok", "view": "whole", "crop": [0, 0, 100, 100], "detections": list(whole)}]
    if crop is not None:
        rows.append({"status": "ok", "view": "context", "crop": crop, "detections": list(context)})
    return rows


class Geometry(unittest.TestCase):
    def test_equal_threshold_and_stable_sigmoid(self):
        exact = math.log(0.55 / 0.45)
        self.assertEqual(probability(exact), 0.55)
        self.assertEqual(probability(-1e200), 0)
        rgb = canvas()
        visual_exact = analyze_image(rgb, *visual((0, exact)))
        self.assertEqual(visual_exact["baseline_visual"], 1)
        below = recheck(rgb, *visual((0, exact - 1e-12)))
        self.assertEqual((below["prediction"], below["detector_status"]), (0, "not_triggered"))
        self.assertEqual(below["reasons"], ["visual_below_threshold"])

    def test_tied_maximum_keeps_first_full_image(self):
        rgb = canvas()
        rgb[10:12, 10:12] = 220
        row = recheck(rgb, *visual((0, 3), (1, 3)), detector_rows(whole=[detection([9, 9, 12, 12])]))
        self.assertEqual(row["highest_view_index"], 0)
        self.assertIsNone(row["context_crop"])
        self.assertEqual(row["prediction"], 0)

    def test_context_rounds_outward_and_clips(self):
        self.assertEqual(context_box([11, 13, 32, 44], 100, 100), [5, 5, 38, 52])
        self.assertEqual(context_box([72, 73, 100, 100], 100, 100), [65, 66, 100, 100])
        self.assertEqual(context_box([2, 3, 97, 98], 100, 100), [0, 0, 100, 100])

    def test_context_and_original_coordinates(self):
        rgb = canvas()
        rgb[20:22, 24:26] = 255
        visual_inputs = visual((1, 3), local=(11, 13, 32, 44))
        correct = detector_rows(context=[detection([24, 20, 26, 22], "Window")], crop=[5, 5, 38, 52])
        row = recheck(rgb, *visual_inputs, correct)
        self.assertEqual(row["prediction"], 0)
        component = row["bright"]["components"][0]
        self.assertEqual(component["centroid"], [25.0, 21.0])
        self.assertEqual(component["rle"], [[20, 24, 26], [21, 24, 26]])
        correct[1]["detections"][0]["box"] = [19, 15, 21, 17]
        self.assertEqual(recheck(rgb, *visual_inputs, correct)["prediction"], 1)

    def test_tiny_components_and_eight_connectivity(self):
        rgb = canvas()
        for y, x in [(0, 0), (1, 1), (2, 2), (3, 3), (8, 8), (8, 9), (8, 10)]:
            rgb[y, x] = 200
        row = analyze_image(rgb, *visual((0, 2)))
        bright = row["bright"]
        self.assertEqual((bright["threshold_y"], bright["valid_component_count"]), (200, 1))
        self.assertEqual(bright["components"][0]["area"], 4)
        self.assertEqual(bright["components"][0]["weight"], 4)
        self.assertEqual(bright["components"][0]["centroid"], [2.0, 2.0])

    def test_higher_quantile_includes_equal_y(self):
        rgb = canvas()
        rgb[10:20, 30:40] = 201
        rgb[10, 30] = 254
        row = analyze_image(rgb, *visual((0, 2)))["bright"]
        self.assertEqual(row["threshold_y"], 201)
        self.assertEqual(row["components"][0]["area"], 100)
        self.assertEqual(row["components"][0]["weight"], 253)

    def test_white_image_and_no_valid_component(self):
        rgb = canvas()
        kept = recheck(rgb, *visual((0, 2)), detector_rows())
        self.assertEqual(kept["reasons"], ["no_valid_bright_component"])
        rgb[:] = 255
        kept = recheck(rgb, *visual((0, 2)), detector_rows())
        self.assertEqual(kept["reasons"], ["oversized_significant_component"])
        self.assertEqual(kept["bright"]["components"][0]["area"], 10000)

    def test_exact_component_area_limit(self):
        rgb = canvas()
        rgb[:40] = 240
        state = analyze_image(rgb, *visual((0, 2)))
        self.assertEqual(state["bright"]["insufficient_reasons"], [])
        rgb[40, 0] = 240
        state = analyze_image(rgb, *visual((0, 2)))
        self.assertEqual(state["bright"]["insufficient_reasons"], ["oversized_significant_component"])

    def test_weight_boundary_tie_order_and_max_component_count(self):
        rgb = canvas()
        rgb[21:23, 21:23] = 239
        rgb[10:12, 40:42] = 209
        rgb[10:12, 10:12] = 209
        rgb[70:72, 70:72] = 208
        bright = analyze_image(rgb, *visual((0, 2)))["bright"]
        self.assertEqual([c["weight"] for c in bright["components"]], [160, 40, 40])
        self.assertEqual([c["box"][0] for c in bright["components"]], [21, 10, 40])
        self.assertEqual(bright["insufficient_reasons"], [])
        rgb[70:72, 70:72] = 209
        bright = analyze_image(rgb, *visual((0, 2)))["bright"]
        self.assertEqual(bright["insufficient_reasons"], ["too_many_significant_components"])

    def test_coverage_exact_seventy_percent_and_half_open(self):
        rgb = canvas()
        rgb[10, 10:20] = 255
        accepted = detector_rows(whole=[detection([10.5, 10.5, 17.5, 11.5], " \u00a0. Vehicle Headlight .\u3000 ")])
        row = recheck(rgb, *visual((0, 3)), accepted)
        self.assertEqual(row["matches"][0]["light_pairs"][0]["covered_pixels"], 7)
        self.assertEqual(row["prediction"], 0)
        accepted[0]["detections"][0]["box"][0] = 10.50000000001
        row = recheck(rgb, *visual((0, 3)), accepted)
        self.assertEqual(row["matches"][0]["light_pairs"][0]["covered_pixels"], 6)
        self.assertEqual(row["prediction"], 1)

    def test_component_pixels_not_bbox_area(self):
        rgb = canvas()
        rgb[10:21, 10] = 255
        rgb[10:21, 20] = 255
        rgb[10, 10:21] = 255
        row = recheck(rgb, *visual((0, 3)), detector_rows(whole=[detection([12, 10, 19, 21])]))
        pair = row["matches"][0]["light_pairs"][0]
        self.assertTrue(pair["centroid_inside"])
        self.assertEqual((pair["covered_pixels"], row["prediction"]), (7, 1))

    def test_centroid_is_required_even_with_enough_pixels(self):
        rgb = canvas()
        # 8/11 pixels in the left column. The right tail pulls the centroid past x=12.
        rgb[10:18, 11] = 250
        rgb[10, 12:15] = 250
        row = recheck(rgb, *visual((0, 3)), detector_rows(whole=[detection([11, 10, 12, 18])]))
        pair = row["matches"][0]["light_pairs"][0]
        self.assertEqual(pair["covered_pixels"], 8)
        self.assertFalse(pair["centroid_inside"])
        self.assertEqual(row["prediction"], 1)

    def test_two_lights_both_need_evidence(self):
        rgb = canvas()
        rgb[10:13, 10:13] = 220
        rgb[70:73, 70:73] = 220
        one = detection([10, 10, 13, 13], "light bulb")
        two = detection([70, 70, 73, 73], "doorway")
        self.assertEqual(recheck(rgb, *visual((0, 3)), detector_rows(whole=[one, two]))["prediction"], 0)
        row = recheck(rgb, *visual((0, 3)), detector_rows(whole=[one]))
        self.assertEqual(row["unmatched_component_labels"], [2])
        self.assertEqual(row["prediction"], 1)

    def test_detached_view_protects_at_exact_threshold(self):
        rgb = canvas()
        rgb[10:13, 10:13] = 220
        detections = detector_rows(whole=[detection([10, 10, 13, 13])])
        row = recheck(rgb, *visual((0, 3), (2, math.log(0.55 / 0.45))), detections)
        self.assertEqual((row["prediction"], row["protected_view_indices"]), (1, [2]))
        row = recheck(rgb, *visual((0, 3), (1, 1)), detections)
        self.assertEqual((row["prediction"], row["protected_view_indices"]), (0, []))

    def test_flame_beside_window_and_grayscale_fire(self):
        rgb = canvas()
        rgb[10:13, 10:13] = 220
        light = detection([10, 10, 13, 13], "window")
        flame = detection([14, 14, 20, 20], "flame", 0.26)
        row = recheck(rgb, *visual((0, 3)), detector_rows(whole=[light, flame]), hsv_control=True)
        self.assertEqual((row["baseline_visual_hsv"], row["prediction"]), (0, 1))
        self.assertEqual(row["reasons"], ["detector_flame"])

    def test_irrelevant_phrase_light_score_area_and_clipping(self):
        rgb = canvas()
        rgb[10:13, 10:13] = 230
        rows = detector_rows(whole=[detection([0, 0, 100, 31], "lamp"),
                                    detection([9, 9, 13, 13], "lamp flame"),
                                    detection([9, 9, 13, 13], "headlight", 0.399),
                                    detection([102, 12, 106, 22], "flame"),
                                    detection([-3, 0, 105, 30], "headlight")])
        row = recheck(rgb, *visual((0, 3)), rows)
        self.assertEqual([det["kind"] for det in row["detections"]],
                         ["light_box_too_large", "unrecognized_phrase", "light_below_min_score", "empty_box", "light"])
        self.assertEqual(row["detections"][4]["box"], [0, 0, 100, 30])
        self.assertEqual(row["prediction"], 0)

    def test_full_and_context_empty_and_order_independent(self):
        rgb = canvas()
        rgb[10:13, 10:13] = 220
        rows = detector_rows(crop=[0, 0, 38, 38])
        row = recheck(rgb, *visual((1, 3)), rows)
        self.assertEqual((row["detector_status"], row["prediction"]), ("ok_no_boxes", 1))
        self.assertEqual(row, recheck(rgb, *visual((1, 3)), list(reversed(rows))))
        sentinel = [{"status": "not_triggered", "view": None, "crop": None, "detections": []}]
        row = recheck(rgb, *visual(), sentinel)
        self.assertEqual((row["detector_status"], row["prediction"]), ("not_triggered", 0))


class Validation(unittest.TestCase):
    def test_bad_image_and_exif_orientation(self):
        with self.assertRaises(OSError):
            decode_rgb(b"broken image")
        rgb = np.zeros((12, 20, 3), dtype=np.uint8)
        rgb[:6, :10] = (255, 0, 0)
        picture = Image.fromarray(rgb)
        exif = picture.getexif()
        exif[274] = 6
        stream = io.BytesIO()
        picture.save(stream, format="PNG", exif=exif)
        corrected = decode_rgb(stream.getvalue())
        self.assertEqual(corrected.shape, (20, 12, 3))
        np.testing.assert_array_equal(corrected, np.rot90(rgb, k=-1))

    def test_nan_visual_and_detector_and_huge_json_number(self):
        rgb = canvas()
        with self.assertRaisesRegex(ValueError, "Nonfinite visual"):
            analyze_image(rgb, *visual((0, float("nan"))))
        rows = detector_rows(whole=[detection([0, 0, float("inf"), 1])])
        with self.assertRaisesRegex(ValueError, "Nonfinite detector coordinate"):
            recheck(rgb, *visual((0, 3)), rows)
        rows = detector_rows(whole=[detection([0, 0, 12, 12], score=float("nan"))])
        with self.assertRaisesRegex(ValueError, "Nonfinite detector score"):
            recheck(rgb, *visual((0, 3)), rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"x":NaN}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON number"):
                list(load_jsonl(path))
            path.write_text('{"x":1,"x":2}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                list(load_jsonl(path))

    def test_model_file_missing_and_hash_mismatch_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            expected = hashlib.sha256(b"test model").hexdigest()
            with self.assertRaises(FileNotFoundError):
                verify_file(path, expected)
            path.write_bytes(b"not the pinned bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_file(path, expected)

    def test_missing_view_duplicate_view_bad_crop_and_detector_failure(self):
        row = analyze_image(canvas(), *visual((1, 3)))
        whole, context = detector_rows(crop=[0, 0, 38, 38])
        cases = [([whole], "Missing detector views"),
                 ([whole, context, whole], "duplicate detector view"),
                 ([whole, dict(context, crop=[0, 0, 37, 38])], "crop mismatch"),
                 ([whole, dict(context, status="error", error="synthetic failure")], "synthetic failure")]
        for detector_output, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                decide(row, detector_output)

    def test_batch_join_expected_missing_or_reused_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepared = directory / "prepared"
            prepared.mkdir()
            cache = prepared / "A_D284_evidence.jsonl"
            manifest = prepared / "A_D95_detector_manifest.jsonl"
            evidence = analyze_image(canvas(), *visual((0, 3)))
            images = [dict(evidence, image_id=f"s{i:03}", image_sha256=f"{i:064x}") for i in range(284)]
            write_jsonl(cache, images)
            write_jsonl(manifest, images)
            write_json(prepared / "receipt.json", {"stage": "prepare", "protocol_sha256": PROTOCOL_SHA256,
                        "a_code_sha256": code_hashes(), "artifacts": {cache.name: sha_file(cache),
                                                                      manifest.name: sha_file(manifest)}})
            rows = [dict(detector_rows()[0], image_id=item["image_id"], image_sha256=item["image_sha256"])
                    for item in images]
            scenarios = [
                ("good", list(reversed(rows)), None),
                ("duplicate", rows + [rows[-1]], "Duplicate B output row"),
                ("different_hash", [dict(rows[0], image_sha256="a"*64)] + rows[1:], "unknown ID/SHA-256 pair"),
                ("missing", rows[1:], "Missing detector views"),
            ]
            for name, items, error in scenarios:
                with self.subTest(name=name):
                    attempt = directory / name
                    attempt.mkdir()
                    detector = attempt / "B.jsonl"
                    b_receipt = attempt / "B_receipt.json"
                    b_lock = attempt / "B_lock.json"
                    write_json(b_lock, {"scope": "synthetic lock fixture"})
                    write_jsonl(detector, items)
                    write_json(b_receipt, {"protocol_sha256": PROTOCOL_SHA256, "input_manifest_sha256": sha_file(manifest),
                                           "output_sha256": sha_file(detector), "detector_lock_sha256": sha_file(b_lock)})
                    if error is not None:
                        with self.assertRaisesRegex(ValueError, error):
                            evaluate(attempt, prepared, detector, b_receipt, b_lock)
                    else:
                        report = evaluate(attempt, prepared, detector, b_receipt, b_lock)
                        self.assertEqual(report["members"], 284)
                        output = list(load_jsonl(attempt / "A_D284_recheck.jsonl"))
                        self.assertEqual([r["image_id"] for r in output], [r["image_id"] for r in images])
                        self.assertTrue(all(r["prediction"] == 1 for r in output))


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.cases = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.cases.append({"test": test.id(), "status": "pass"})

    def addFailure(self, test, error):
        super().addFailure(test, error)
        self.cases.append({"test": test.id(), "status": "failure", "traceback": self.failures[-1][1]})

    def addError(self, test, error):
        super().addError(test, error)
        self.cases.append({"test": test.id(), "status": "error", "traceback": self.errors[-1][1]})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__("__main__"))
    outcome = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult).run(suite)
    report = {"scope": "synthetic examples only", "protocol_sha256": PROTOCOL_SHA256,
              "a_code_sha256": code_hashes(), "test_code_sha256": sha_file(__file__),
              "seconds": round(time.perf_counter() - start, 3), "run": outcome.testsRun,
              "success": outcome.wasSuccessful(), "cases": outcome.cases}
    write_json(args.out / "synthetic_results.json", report)
    raise SystemExit(int(not outcome.wasSuccessful()))
