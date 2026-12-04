"""Build explicit review panels and append image-bound visual observations.

Panels assist review; no label is inferred automatically and source data is never
modified. Reviewers must actually inspect every panel and zoom ambiguous images.
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

SOURCE = Path('F:/AI/fire_project/datasets/dfire_local_preparation_20261007')
OUTPUT = Path('F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1')
EXPECTED = {
    'attempt3/local_train_audit_members_20261007.csv': '38589a341c3004ceb3e656a81ffda77454d300cb752a99c6ef6652e824dd38c3',
    'additional_component_holds_20261007.csv': 'a9c4c486b687210840289191ef3a1f7f88cd55e576ff2effa233900caed6847e',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def prepare():
    if OUTPUT.exists():
        raise FileExistsError('Review attempt exists; do not overwrite')
    inputs = {}
    for name, digest in EXPECTED.items():
        actual = sha(SOURCE / name)
        if actual != digest:
            raise ValueError('Input SHA mismatch: ' + name)
        inputs[name] = actual
    queue_path = SOURCE / 'attempt3/canonical_visual_review_queue_20261007.csv'
    queue = read_csv(queue_path)
    inputs[str(queue_path)] = sha(queue_path)
    holds = {r['component_id'] for r in read_csv(SOURCE / 'additional_component_holds_20261007.csv')}
    eligible = [r for r in queue if not r['quarantine_reasons'] and r['component_id'] not in holds and r['exif_orientation'] == '1']
    for r in eligible:
        r['selection_key'] = hashlib.sha256(('dfire-20261007\0' + r['component_id']).encode()).hexdigest()
    eligible.sort(key=lambda r: (r['selection_key'], r['component_id']))
    pools = {c: [r for r in eligible if r['category'] == c] for c in ('fire', 'pure_smoke', 'background')}
    assert len({r['component_id'] for r in eligible}) == len(eligible)
    limits = {'fire': 1400, 'pure_smoke': 800, 'background': 700}
    shards = {name: [] for name in ('fire_a', 'fire_b', 'smoke', 'background')}
    for category, pool in pools.items():
        for rank, r in enumerate(pool[:limits[category]], 1):
            r = dict(r, category_rank=rank, review_id=f'{category}_{rank:04d}')
            shard = ('fire_a' if rank <= 700 else 'fire_b') if category == 'fire' else ('smoke' if category == 'pure_smoke' else 'background')
            r['shard'] = shard
            shards[shard].append(r)
    OUTPUT.mkdir(parents=True)
    for shard, rows in shards.items():
        directory = OUTPUT / shard
        directory.mkdir()
        write_json(directory / 'queue_20261007.json', rows)
    write_json(OUTPUT / 'review_protocol_20261007.json', {
        'version': 1, 'scope': 'Author D-Fire train only; image and box semantic review, no official-label edits',
        'inputs': inputs, 'eligible_pool_counts': {c: len(rows) for c, rows in pools.items()},
        'shards': {s: len(rows) for s, rows in shards.items()},
        'targets': {'fire': 1000, 'pure_smoke': 500, 'background': 500},
        'selection': 'first accepted representatives by fixed component hash within category',
        'preexisting_holds': 'all remain excluded even if a visual pair is judged distinct in this round',
        'no_training_started': True, 'source_sha256': sha(Path(__file__)),
    })
    print(json.dumps({s: len(rows) for s, rows in shards.items()}))


def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/arial.ttf', size)


def fit(image, box):
    return ImageOps.contain(image, box, Image.Resampling.LANCZOS)


def boxes(row):
    result = []
    for line in Path(row['label_path']).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            cls, x, y, w, h = map(float, line.split())
            result.append((int(cls), x, y, w, h))
    return result


def panel(shard, page, page_size=16):
    directory = OUTPUT / shard
    rows = json.loads((directory / 'queue_20261007.json').read_text(encoding='utf-8'))
    selected = rows[(page - 1) * page_size:page * page_size]
    if page < 1 or not selected:
        raise ValueError('Empty page')
    image_path = directory / f'panel_{page:03d}_20261007.jpg'
    receipt_path = directory / f'panel_{page:03d}_20261007.json'
    if image_path.exists() or receipt_path.exists():
        if image_path.exists() and receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            if sha(image_path) == receipt['panel_sha256']:
                print(image_path)
                return
        raise ValueError('Incomplete or damaged existing panel')
    canvas = Image.new('RGB', (2048, math.ceil(len(selected) / 4) * 480), '#e7e7e7')
    draw = ImageDraw.Draw(canvas)
    receipts = []
    for idx, row in enumerate(selected):
        if sha(row['image_path']) != row['sha256'] or sha(row['label_path']) != row['label_sha256']:
            raise ValueError('Image or label changed: ' + row['review_id'])
        with Image.open(row['image_path']) as source:
            original = ImageOps.exif_transpose(source).convert('RGB')
        x0, y0 = idx % 4 * 512, idx // 4 * 480
        draw.text((x0 + 5, y0 + 3), f"{row['review_id']} {row['file_name']}", fill='black', font=font(19))
        rendered = fit(original, (502, 310))
        fx, fy = x0 + (512 - rendered.width) // 2, y0 + 28 + (310 - rendered.height) // 2
        canvas.paste(rendered, (fx, fy))
        annotations = boxes(row)
        for cls, cx, cy, w, h in annotations:
            if (cls == 1 and row['category'] == 'fire') or (cls == 0 and row['category'] == 'pure_smoke'):
                rect = [fx + (cx - w / 2) * rendered.width, fy + (cy - h / 2) * rendered.height,
                        fx + (cx + w / 2) * rendered.width, fy + (cy + h / 2) * rendered.height]
                draw.rectangle(rect, outline='#ff2020' if cls == 1 else '#0080ff', width=2)
        focus = [a for a in annotations if a[0] == (1 if row['category'] == 'fire' else 0)]
        if focus:
            focus = sorted(focus, key=lambda a: -a[3] * a[4])[:3]
            for j, (cls, cx, cy, w, h) in enumerate(focus):
                margin = .12
                l = max(0, int((cx - w * (.5 + margin)) * original.width))
                t = max(0, int((cy - h * (.5 + margin)) * original.height))
                r = min(original.width, math.ceil((cx + w * (.5 + margin)) * original.width))
                b = min(original.height, math.ceil((cy + h * (.5 + margin)) * original.height))
                cropped = fit(original.crop((l, t, r, b)), (158, 120))
                canvas.paste(cropped, (x0 + 10 + j * 165, y0 + 352))
        else:
            draw.text((x0 + 8, y0 + 350), 'Full image; empty original labels', fill='#555555', font=font(17))
        receipts.append({'review_id': row['review_id'], 'file_name': row['file_name'], 'image_sha256': row['sha256'],
                         'label_sha256': row['label_sha256'], 'full_image_shown': True,
                         'original_dimensions': [original.width, original.height], 'original_boxes': annotations})
    with image_path.open('xb') as handle:
        canvas.save(handle, format='JPEG', quality=95, subsampling=0)
    write_json(receipt_path, {'panel_sha256': sha(image_path), 'queue_sha256': sha(directory / 'queue_20261007.json'), 'rows': receipts})
    print(image_path)


def record(shard, page, reviewer, observations):
    directory = OUTPUT / shard
    rows = json.loads((directory / 'queue_20261007.json').read_text(encoding='utf-8'))
    by_id = {r['review_id']: r for r in rows}
    receipt_path = directory / f'panel_{page:03d}_20261007.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    image_path = directory / f'panel_{page:03d}_20261007.jpg'
    if sha(image_path) != receipt['panel_sha256']:
        raise ValueError('Panel SHA mismatch')
    allowed = {r['review_id'] for r in receipt['rows']}
    if len(observations) != len(allowed) or {r['review_id'] for r in observations} != allowed:
        raise ValueError('Must record every actual panel image exactly once')
    target = directory / f'review_{page:03d}_20261007.json'
    for obs in observations:
        row = by_id[obs['review_id']]
        if obs['decision'] not in ('accept', 'reject', 'uncertain') or not obs['evidence'].strip():
            raise ValueError('Invalid review decision')
        if obs['decision'] == 'accept' and obs.get('visual_category') != row['category']:
            raise ValueError('Cannot change original class to make a selection')
        obs.update({'file_name': row['file_name'], 'image_sha256': row['sha256'], 'label_sha256': row['label_sha256'],
                    'component_id': row['component_id'], 'reviewer': reviewer, 'panel_path': str(image_path),
                    'panel_sha256': receipt['panel_sha256'], 'reviewed_at_utc': datetime.now(timezone.utc).isoformat()})
        if 'zoom_path' in obs and obs['zoom_path']:
            obs['zoom_sha256'] = sha(obs['zoom_path'])
    write_json(target, {'panel': page, 'reviewer': reviewer, 'observations': observations, 'source_sha256': sha(Path(__file__))})
    print(json.dumps({'recorded': len(observations), 'accept': sum(r['decision'] == 'accept' for r in observations), 'path': str(target)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'panel', 'record'])
    parser.add_argument('--shard', choices=['fire_a', 'fire_b', 'smoke', 'background'])
    parser.add_argument('--page', type=int)
    parser.add_argument('--reviewer')
    parser.add_argument('--observations-json')
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare()
    elif args.phase == 'panel':
        panel(args.shard, args.page)
    else:
        record(args.shard, args.page, args.reviewer, json.loads(args.observations_json))


if __name__ == '__main__':
    main()
