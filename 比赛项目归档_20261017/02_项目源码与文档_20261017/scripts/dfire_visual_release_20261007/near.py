"""Display only explicitly queued train-to-train duplicate candidates."""
import math
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.dfire_local_preparation_20261007.crop import crop_hashes
from .review import OUTPUT, SOURCE, fit, font, read_csv, sha, write_json

ROOT = Path(__file__).resolve().parents[2]


def prepare():
    destination = OUTPUT / 'near'
    destination.mkdir(exist_ok=False)
    members = {r['file_name']: r for r in read_csv(SOURCE / 'attempt3/local_train_audit_members_20261007.csv')}
    dfs = {r['file_name']: r for r in read_csv(ROOT / 'data/dfs_reliability_20260829/manifests/dfs_negative_train_allowlist.csv')}
    indoor = {r['file_name']: r for r in read_csv(Path('F:/AI/fire_project/datasets/indoor_v2_20260810/train/manifest.csv'))}
    official = {r['file_name']: r for r in read_csv(ROOT / 'data/n3_20260820/official1100_grouped_folds.csv')}
    cases = []
    for category, name in [('whole', 'whole_phash_borderline_review_20261007.csv'), ('crop', 'crop_near_duplicate_review_20261007.csv')]:
        for idx, pair in enumerate(read_csv(SOURCE / 'attempt3' / name), 1):
            member = members[pair['file_name']]
            kind, ref_name = pair['reference_kind'], pair['reference_file_name']
            if kind == 'official':
                reference = official[ref_name]
                ref_path = ROOT / 'train/images' / ref_name
            elif kind == 'dfs_prior_train':
                reference = dfs[ref_name]
                ref_path = Path(reference['image_path'])
                assert reference['split'] == 'train'
            elif kind == 'indoor_v2_prior_train':
                reference = indoor[ref_name]
                ref_path = Path('F:/AI/fire_project/datasets/indoor_v2_20260810/train') / ref_name
                assert reference['split'] == 'train'
            else:
                raise ValueError(kind)
            assert sha(member['image_path']) == pair['image_sha256'] == member['sha256']
            assert sha(ref_path) == pair['reference_sha256'] == reference['sha256']
            case = dict(pair, case_id=f'{category}_{idx:03d}', query_path=member['image_path'], reference_path=str(ref_path),
                        query_view=pair.get('query_view', 'full'), reference_view=pair.get('reference_view', 'full'))
            cases.append(case)
    write_json(destination / 'cases_20261007.json', cases)
    render(destination, cases)
    print('explicit duplicate cases:', len(cases))


def cropped(image, view):
    if view == 'full':
        return image
    matches = [r for r in crop_hashes(image) if r['view'] == view]
    assert len(matches) == 1
    return image.crop(matches[0]['box'])


def render(destination, cases):
    for page in range(math.ceil(len(cases) / 4)):
        chosen = cases[page * 4:(page + 1) * 4]
        canvas = Image.new('RGB', (2048, len(chosen) * 520), '#e7e7e7')
        draw = ImageDraw.Draw(canvas)
        for idx, pair in enumerate(chosen):
            y0 = idx * 520
            title = f"{pair['case_id']} d={pair['distance']} | {pair['file_name']} vs {pair['reference_file_name']}"
            draw.text((5, y0 + 3), title, font=font(22), fill='black')
            for col, (path, view) in enumerate([(pair['query_path'], pair['query_view']), (pair['reference_path'], pair['reference_view'])]):
                with Image.open(path) as source:
                    original = source.convert('RGB')
                full = fit(original, (1010, 330))
                canvas.paste(full, (col * 1024 + (1024 - full.width) // 2, y0 + 32 + (330 - full.height) // 2))
                match = fit(cropped(original, view), (960, 135))
                canvas.paste(match, (col * 1024 + (1024 - match.width) // 2, y0 + 383))
                draw.text((col * 1024 + 5, y0 + 362), 'MATCH VIEW: ' + view, font=font(16), fill='#555555')
        output = destination / f'pairs_{page + 1:03d}_20261007.jpg'
        with output.open('xb') as handle:
            canvas.save(handle, format='JPEG', quality=95, subsampling=0)
        write_json(destination / f'pairs_{page + 1:03d}_20261007.json', {'panel_sha256': sha(output), 'case_ids': [c['case_id'] for c in chosen]})


if __name__ == '__main__':
    prepare()
