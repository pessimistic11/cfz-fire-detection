"""Offline inspection gallery for the fixed selected-view red-pixel veto.

Display coordinates describe the classifier's highest-response input window.
They are not fire detection boxes, and thumbnails never enter the pixel rule.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont, ImageOps


DATE = "20261017"
TILE_SIZE = (720, 650)
GROUP_ORDER = ("new_local", "old_whole")
GROUP_LABELS = {
    "new_local": "新增局部剔除",
    "old_whole": "原有整图无红剔除",
}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    # Fixed known font paths only; do not walk system or user directories.
    for candidate in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _write_image_new(path: Path, image: Image.Image, fmt: str, **kwargs) -> None:
    with path.open("xb") as stream:
        image.save(stream, format=fmt, **kwargs)


def _write_text_new(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def _fit_panel(image: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, int, int]:
    thumb = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    return thumb, (size[0] - thumb.width) // 2, (size[1] - thumb.height) // 2


def _normalise_rows(records: dict, removed: list[dict]) -> list[dict]:
    rows, seen = [], set()
    for raw in removed:
        row = dict(raw)
        name = row["file_name"]
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError("Gallery member must be a plain file name")
        if name in seen or name not in records:
            raise ValueError("Duplicate or unknown gallery member")
        seen.add(name)
        score = float(row["old_visual_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid gallery score")
        if type(row["roi_red_pixels"]) is not int or row["roi_red_pixels"] != 0:
            raise ValueError("A removed gallery member must have zero ROI red pixels")
        box = row.get("selected_box")
        origin = row.get("origin")
        if origin in ("全图", "whole_image"):
            group = "old_whole"
            if box is not None:
                raise ValueError("Whole-image removal must not invent a selected window")
        elif origin in ("局部", "selected_view"):
            group = "new_local"
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError("Selected-view removal requires four coordinates")
            if any(type(value) is not int for value in box):
                raise ValueError("Selected-view coordinates must be integers")
            box = list(box)
        else:
            raise ValueError("Unknown gallery removal origin")
        row.update(old_visual_score=score, selected_box=box, group=group)
        rows.append(row)
    return sorted(rows, key=lambda row: (GROUP_ORDER.index(row["group"]), row["file_name"]))


def _tile(rgb: Image.Image, number: int, row: dict) -> Image.Image:
    canvas = Image.new("RGB", TILE_SIZE, "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    normal, small = _font(20), _font(17)
    group = row["group"]
    draw.text((16, 9), f"#{number:03d}  {GROUP_LABELS[group]}", fill="#172b4d", font=normal)
    name = row["file_name"]
    draw.text((16, 38), name if len(name) < 70 else name[:67] + "...", fill="#222222", font=small)
    draw.text((16, 64), f"V_official score={row['old_visual_score']:.9g}  红像素=0", fill="#333333", font=small)
    panel_x, panel_y, panel_w, panel_h = 16, 113, 688, 255
    full, ox, oy = _fit_panel(rgb, (panel_w, panel_h))
    draw.text((16, 88), "完整原图；青色线仅表示最高响应输入窗口", fill="#333333", font=small)
    canvas.paste(full, (panel_x + ox, panel_y + oy))
    box = row["selected_box"]
    if box is not None:
        left, top, right, bottom = box
        sx, sy = full.width / rgb.width, full.height / rgb.height
        draw.rectangle(
            (panel_x + ox + left * sx, panel_y + oy + top * sy,
             panel_x + ox + right * sx - 1, panel_y + oy + bottom * sy - 1),
            outline="#00cadd", width=3,
        )
        draw.text((16, 383), f"选中窗口放大 {tuple(box)}；不是火焰检测框", fill="#0b6770", font=small)
        cropped = rgb.crop(tuple(box))
        zoom, zx, zy = _fit_panel(cropped, (688, 217))
        canvas.paste(zoom, (16 + zx, 414 + zy))
    else:
        draw.text((16, 394), "整图没有符合固定 HSV 规则的红色像素。", fill="#744210", font=normal)
        draw.text((16, 429), "无需模型再次前向；没有局部窗口定位记录。", fill="#744210", font=normal)
        draw.text((16, 464), "这组沿用此前的整图无红剔除，不是新增局部剔除。", fill="#744210", font=small)
    return canvas


def export_gallery(run_root: Path, images_root: Path, records: dict, removed: list[dict]) -> dict:
    """Write new, self-contained display assets; refuse existing gallery paths.

    ``records`` maps each file name to its official SHA256 and optional ``bytes``.
    ``removed`` rows require ``file_name``, ``selected_box`` (None for whole-image
    removal), ``origin`` (whole_image/selected_view, or 全图/局部),
    ``old_visual_score`` and integer ``roi_red_pixels`` equal to zero.
    Returned paths are relative to ``run_root``. Local additions appear first;
    the two groups never share a contact sheet. All pixel checks occur upstream.
    """
    run_root, images_root = Path(run_root), Path(images_root)
    rows = _normalise_rows(records, removed)
    gallery = run_root / "gallery"
    gallery.mkdir(parents=False, exist_ok=False)
    thumbs, sheets = gallery / "thumbs", gallery / "sheets"
    thumbs.mkdir()
    sheets.mkdir()
    entries, cards, sheet_paths = [], [], []
    grouped_tiles: dict[str, list[tuple[int, Image.Image]]] = {group: [] for group in GROUP_ORDER}
    for number, row in enumerate(rows, 1):
        name = row["file_name"]
        path = images_root / name
        raw = path.read_bytes()
        record = records[name]
        if _sha(raw) != record["sha256"]:
            raise ValueError(f"Gallery source SHA mismatch: {name}")
        if "bytes" in record and len(raw) != record["bytes"]:
            raise ValueError(f"Gallery source size mismatch: {name}")
        with Image.open(io.BytesIO(raw)) as decoded:
            rgb = ImageOps.exif_transpose(decoded).convert("RGB")
        box = row["selected_box"]
        if box is not None and not (0 <= box[0] < box[2] <= rgb.width and 0 <= box[1] < box[3] <= rgb.height):
            raise ValueError(f"Gallery selected window is outside decoded image: {name}")
        tile = _tile(rgb, number, row)
        thumb = thumbs / f"removed_{number:04d}_{DATE}.jpg"
        _write_image_new(thumb, tile, "JPEG", quality=90)
        thumb_rel = thumb.relative_to(run_root).as_posix()
        grouped_tiles[row["group"]].append((number, tile))
        entry = {
            "number": number, "file_name": name, "source_sha256": record["sha256"],
            "source_bytes": len(raw), "decoded_size": list(rgb.size),
            "thumbnail": thumb_rel, "thumbnail_sha256": _sha(thumb.read_bytes()),
            "selected_box": box, "group": row["group"], "origin": row["origin"],
            "old_visual_score": row["old_visual_score"], "roi_red_pixels": 0,
            "window_is_fire_detection_box": False,
        }
        if "max_index" in row:
            entry["max_index"] = row["max_index"]
        entries.append(entry)
        original_url = path.resolve().as_uri()
        selected_note = (f"最高响应输入窗口 {tuple(box)}（不是火焰框）；窗口内红像素 0"
                         if box is not None else "整图无红，无需再次前向；未生成局部窗口")
        cards.append(
            f'<article data-group="{row["group"]}" id="image-{number:03d}">'
            f'<a href="{html.escape(original_url, quote=True)}" target="_blank" rel="noopener">'
            f'<img src="thumbs/{quote(thumb.name)}" alt="#{number:03d} {html.escape(name, quote=True)}" loading="lazy"></a>'
            f'<p>#{number:03d} · <strong>{GROUP_LABELS[row["group"]]}</strong><br>{html.escape(name)}<br>'
            f'{html.escape(selected_note)}<br>原始模型分数：{row["old_visual_score"]:.9g}</p></article>'
        )
    group_counts = {group: len(grouped_tiles[group]) for group in GROUP_ORDER}
    for group in GROUP_ORDER:
        members = grouped_tiles[group]
        for start in range(0, len(members), 12):
            sheet = Image.new("RGB", (TILE_SIZE[0] * 3, TILE_SIZE[1] * 4), "white")
            numbers = []
            for offset, (number, tile) in enumerate(members[start:start + 12]):
                sheet.paste(tile, ((offset % 3) * TILE_SIZE[0], (offset // 3) * TILE_SIZE[1]))
                numbers.append(number)
            path = sheets / f"removed_{group}_sheet_{start // 12 + 1:02d}_{DATE}.png"
            _write_image_new(path, sheet, "PNG")
            relative = path.relative_to(run_root).as_posix()
            sheet_paths.append(relative)
    entries_path = gallery / f"gallery_entries_{DATE}.json"
    _write_text_new(entries_path, json.dumps({
        "date": DATE, "count": len(entries), "groups": group_counts,
        "ordering": list(GROUP_ORDER), "window_is_fire_detection_box": False,
        "entries": entries,
    }, ensure_ascii=False, indent=2) + "\n")
    controls = ''.join(
        f'<button type="button" data-select="{group}">{GROUP_LABELS[group]}（{group_counts[group]}）</button>'
        for group in GROUP_ORDER
    )
    sheet_links = ''.join(
        f'<li><a href="{quote(str(Path(path).relative_to("gallery")).replace(chr(92), "/"))}">'
        f'{html.escape(Path(path).name)}</a></li>' for path in sheet_paths
    )
    content = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>最高响应窗口红色像素剔除图库（rev2）</title><style>'
        'body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:24px;background:#eef2f6;color:#182b49}'
        'h1{font-size:26px}p{line-height:1.65;overflow-wrap:anywhere}'
        '.toolbar{position:sticky;top:0;background:#eef2f6;padding:12px 0;z-index:1;display:flex;gap:8px;flex-wrap:wrap}'
        'button{padding:9px 14px;border:1px solid #98a8bd;border-radius:6px;background:white;cursor:pointer}'
        'button.active{background:#174c78;color:white}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:18px}'
        'article{background:white;border:1px solid #ccd5e0;border-radius:8px;padding:12px}article[hidden]{display:none}'
        'img{display:block;width:100%;height:auto}article p{margin:8px 0 0}details{margin:14px 0}</style></head><body>'
        f'<h1>红色像素规则剔除（rev2）：共 {len(rows)} 张</h1>'
        '<p>基线为 V_official T055。新增局部组检查本次 rev2 重放模型的最高响应输入窗口；青色线是裁剪窗口，'
        '<strong>不是火焰检测框</strong>。旧正式 CSV 没有保存 21 个 logit 或旧最高索引，'
        '因此这里不宣称精确恢复旧窗口。原有整图无红组无需重复前向，没有局部位置记录。'
        '固定规则：OpenCV HSV 的 H≤10 或 H≥170，S≥80 且 V≥80；被检查范围内零红像素才剔除。'
        '缩略图仅用于展示；点击图片打开未改动的原图。这里没有人工真值判断，也不承诺 F1 提升。</p>'
        '<div class="toolbar"><button class="active" type="button" data-select="all">全部</button>'
        + controls + '</div><p id="visible-count"></p><details><summary>12 格联系表（两组分别分页）</summary><ul>'
        + sheet_links + '</ul></details><main>' + ''.join(cards) + '</main>'
        '<script>const cards=[...document.querySelectorAll("article")];'
        'function choose(group){let n=0;cards.forEach(c=>{c.hidden=group!=="all"&&c.dataset.group!==group;if(!c.hidden)n++});'
        'document.querySelectorAll("button[data-select]").forEach(b=>b.classList.toggle("active",b.dataset.select===group));'
        'document.getElementById("visible-count").textContent="当前显示 "+n+" 张";}'
        'document.querySelectorAll("button[data-select]").forEach(b=>b.addEventListener("click",()=>choose(b.dataset.select)));'
        'choose("all");</script></body></html>'
    )
    html_path = gallery / f"removed_gallery_{DATE}.html"
    _write_text_new(html_path, content)
    return {
        "html": html_path.relative_to(run_root).as_posix(),
        "entries": entries_path.relative_to(run_root).as_posix(),
        "sheets": sheet_paths, "thumbnails": len(entries), "images_per_sheet": 12,
        "columns": 3, "rows": 4, "groups": group_counts,
        "window_is_fire_detection_box": False,
    }
