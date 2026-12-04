"""Isolation, author identity, controlled selection, and recovery regression tests."""
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from scripts.external_data_audit_20261007 import run as m


def member(name, ph="0000000000000000", digest=None, category="fire", cid=None, quarantine=""):
    return {"file_name": name, "phash64": ph, "sha256": digest or m.hashlib.sha256(name.encode()).hexdigest(),
            "category": category, "component_id": cid or name, "quarantine_reasons": quarantine}


def reviewed(row, category=None):
    return {"file_name": row["file_name"], "visual_category": category or row["category"],
            "reviewed_image_sha256": row["sha256"], "reviewer": "test", "evidence": "full image observation"}


@pytest.mark.parametrize("name", ["../train/images/a.jpg", "/train/images/a.jpg", "train/images/C:a.jpg", "private/train/images/a.jpg"])
def test_unsafe_zip_member_rejected(name):
    with pytest.raises(ValueError):
        m.train_zip_member(name)


@pytest.mark.parametrize("name", ["dataset/valid/images/a.jpg", "dataset/train/test/a.jpg", "dataset/test/images/a.jpg", "dataset/labels/a.txt", "dataset/train/images/a.md"])
def test_only_author_train_members(name):
    assert m.train_zip_member(name) is None


def test_member_mapping():
    assert str(m.train_zip_member("DFire/fold/train/images/a.jpg")) == "images/a.jpg"
    assert str(m.train_zip_member("DFire/fold/train/labels/a.txt")) == "labels/a.txt"


@pytest.mark.parametrize("label,category", [("0 .5 .5 .2 .2\n", "pure_smoke"), ("1 .5 .5 .2 .2\n", "fire"), ("", "background"), ("0 .5 .5 .2 .2\n1 .5 .5 .1 .1\n", "fire")])
def test_author_class_mapping(tmp_path, label, category):
    p = tmp_path / "a.txt"
    p.write_text(label, encoding="utf-8")
    assert m.parse_labels(p)[0] == category


@pytest.mark.parametrize("label", ["2 .5 .5 .2 .2", "True .5 .5 .2 .2", "0 nan .5 .2 .2", "1 .5 .5 -.2 .2", "1 .95 .5 .5 .2", "0 .5 .5 .2"])
def test_invalid_labels_rejected(tmp_path, label):
    p = tmp_path / "a.txt"
    p.write_text(label, encoding="utf-8")
    with pytest.raises(ValueError):
        m.parse_labels(p)


def test_full_component_official_quarantine():
    # A near B, B near C, but A is >4 away from C; only A matches official.
    rows = [member("a", "0000000000000000"), member("b", "000000000000000f"), member("c", "00000000000000ff")]
    refs = [{"kind": "official", "file_name": "official", "sha256": rows[0]["sha256"], "phash64": "0000000000000000"}]
    result, _ = m.components(rows, refs)
    assert len({r["component_id"] for r in result}) == 1
    assert all("official_overlap" in r["quarantine_reasons"] for r in result)
    assert all(r["training_allowed"] == 0 for r in result)


def test_borderline_component_not_auto_released():
    rows, pairs = m.components([member("a", "0000000000000000")], [{"kind": "official", "file_name": "o", "sha256": "f" * 64, "phash64": "000000000000001f"}])
    assert pairs[0]["distance"] == 5
    assert rows[0]["quarantine_reasons"] == "borderline_pending_review"
    ready, _, selected = m.select_reviewed(rows, [reviewed(rows[0])], {"fire": 1})
    assert not ready and selected == []


def test_stable_components_under_permutation():
    a, _ = m.components([member("a", "0000000000000000"), member("b", "0000000000000001")], [])
    b, _ = m.components([member("b", "0000000000000001"), member("a", "0000000000000000")], [])
    assert {r["file_name"]: r["component_id"] for r in a} == {r["file_name"]: r["component_id"] for r in b}


def test_component_category_conflict():
    rows, _ = m.components([member("a", category="fire"), member("b", category="background")], [])
    assert all("component_category_conflict" in r["quarantine_reasons"] for r in rows)


def test_stable_selection_one_representative_per_component():
    rows = [member("a", cid="g"), member("b", cid="g"), member("c", cid="h")]
    first = m.select_reviewed(rows, [reviewed(r) for r in rows], {"fire": 2})
    second = m.select_reviewed(rows[::-1], [reviewed(r) for r in rows[::-1]], {"fire": 2})
    assert first[0] and first[2] == second[2]
    assert len({r["component_id"] for r in first[2]}) == 2


def test_insufficient_categories_release_nothing():
    rows = [member("a")]
    ok, counts, selected = m.select_reviewed(rows, [reviewed(rows[0])])
    assert not ok and selected == [] and counts == {"fire": 1, "pure_smoke": 0, "background": 0}


def test_uncertain_member_quarantines_whole_component():
    rows = [member("a", cid="g"), member("b", cid="g")]
    ok, _, selected = m.select_reviewed(rows, [reviewed(rows[0]), reviewed(rows[1], "uncertain")], {"fire": 1})
    assert not ok and selected == []


def test_observation_cannot_relabel():
    row = member("a", category="background")
    ok, _, selected = m.select_reviewed([row], [reviewed(row, "fire")], {"fire": 1})
    assert not ok and selected == []


def test_review_bound_to_image_hash():
    row = member("a")
    obs = reviewed(row)
    obs["reviewed_image_sha256"] = "bad"
    with pytest.raises(ValueError, match="unbound"):
        m.select_reviewed([row], [obs])


def test_duplicate_review_rejected():
    row = member("a")
    with pytest.raises(ValueError, match="duplicate"):
        m.select_reviewed([row], [reviewed(row), reviewed(row)])


def test_server_whole_archive_fallback_rejected(monkeypatch):
    monkeypatch.setattr(m, "read_public", lambda *a, **k: (b"" if k.get("method") == "HEAD" else b"abc", {"Content-Length": "100"}, 200))
    archive = m.RemoteRange("https://example.invalid/public-author-link")
    with pytest.raises(ValueError, match="range request rejected"):
        archive.read(3)


def test_remote_zip_reads_no_evaluation_member_data(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("fold/train/images/a.jpg", b"TRAIN_IMAGE")
        z.writestr("fold/train/labels/a.txt", b"1 .5 .5 .2 .2")
        z.writestr("fold/test/images/secret.jpg", b"EVALUATION_IMAGE_DO_NOT_READ" * 2000)
    raw = buf.getvalue()
    touched = []
    def public(*a, **k):
        if k.get("method") == "HEAD":
            return b"", {"Content-Length": str(len(raw)), "ETag": "same"}, 200
        start, end = map(int, k["headers"]["Range"].removeprefix("bytes=").split("-"))
        touched.append((start, end))
        return raw[start:end + 1], {"Content-Range": f"bytes {start}-{end}/{len(raw)}", "ETag": "same"}, 206
    monkeypatch.setattr(m, "read_public", public)
    archive = m.RemoteRange("https://example.invalid/author.zip")
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if m.train_zip_member(entry.filename):
                z.read(entry)
        secret = z.getinfo("fold/test/images/secret.jpg")
        payload_start = secret.header_offset + 30 + len(secret.filename)
        payload_end = payload_start + secret.compress_size - 1
        assert all(end < payload_start or start > payload_end for start, end in touched)


def test_phash_matches_official_protocol(tmp_path):
    from scripts.n3_prepare_grouped_oof import phash64
    p = tmp_path / "test.png"
    image = Image.new("RGB", (43, 27))
    image.putdata([((i * 73) % 256, (i * 91) % 256, (i * 43) % 256) for i in range(43 * 27)])
    image.save(p)
    assert m.phash(p) == phash64(p)


def test_protected_path_rejected(tmp_path):
    with pytest.raises(ValueError, match="protected"):
        m.safe_path(tmp_path / "private" / "a.csv")


def test_document_outputs_do_not_overwrite(tmp_path):
    p = tmp_path / "fact.json"
    m.write_json(p, {"ok": True})
    with pytest.raises(FileExistsError):
        m.write_json(p, {"ok": False})
