"""Copy frozen T055/red-veto results into three disjoint image folders, preserving sources."""
import csv
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path('F:/AI/fire_project/runs/visual_threshold_candidates_20261016/attempt1_20261016/submission_ready_20261016/V_official_T055_20261016.json')
FILTERED = Path('F:/AI/fire_project/runs/red_pixel_veto_20261017/attempt1_20261017/candidate/V_official_T055_RED_VETO_20261017.json')
MANIFEST = Path('F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json')
SOURCE = Path('F:/AI/火灾/数据集/算法1  测试集及结果提交说明/火情测试集图像')
OUT = Path('F:/AI/fire_project/outputs/T055分类图片_20261017/attempt1_20261017')
FOLDERS = ('01_有火_1093张', '02_无火_4114张', '03_红色像素排除_106张')


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def pairs(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError('Duplicate name: ' + name)
        result[name] = value
    return result


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Input hash mismatch: ' + str(path))
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=pairs)


def write(path, obj):
    with path.open('x', encoding='utf-8') as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)
        file.write('\n')


def main():
    baseline = read(BASE, 'e8d8ceadac0ad71b0a563ce599ada409c5e53ba5c3fcf5f614ecde4a550a8970')
    filtered = read(FILTERED, 'e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee')
    manifest = read(MANIFEST, '733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7')
    records = {item['file_name']: item for item in manifest['records']}
    if len(records) != 5313 or len(manifest['records']) != 5313 or set(records) != set(baseline) or set(records) != set(filtered):
        raise ValueError('Expected exact5313 members')
    if any(type(v) is not int or v not in (0, 1) for obj in (baseline, filtered) for v in obj.values()):
        raise ValueError('Labels must be strict integer0/1')
    jobs, counts = [], dict.fromkeys(FOLDERS, 0)
    for name, item in records.items():
        if not name or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Unsafe member name')
        if filtered[name] > baseline[name]:
            raise ValueError('Unexpected new positive')
        group = FOLDERS[1] if baseline[name] == 0 else (FOLDERS[0] if filtered[name] == 1 else FOLDERS[2])
        counts[group] += 1
        jobs.append((name, item, group))
    if list(counts.values()) != [1093, 4114, 106]:
        raise ValueError('Expected category counts changed: ' + str(counts))
    total_bytes = sum(rec['bytes'] for rec in records.values())
    if shutil.disk_usage(OUT.parent.parent).free < total_bytes + (1 << 30):
        raise ValueError('Insufficient free space for independent copies')
    if OUT.exists():
        raise FileExistsError('Preserve existing output: ' + str(OUT))
    OUT.mkdir(parents=True)
    for folder in FOLDERS:
        (OUT / folder).mkdir()
    write(OUT / 'copy_started_20261017.json', {
        'status': 'COPYING', 'source': str(SOURCE), 'categories': counts,
        'image_bytes': total_bytes, 'source_script_sha256': sha(Path(__file__)),
        'baseline_sha256': sha(BASE), 'filtered_sha256': sha(FILTERED), 'manifest_sha256': sha(MANIFEST),
        'copy_mode': 'independent_byte_copy_no_hardlinks_or_symlinks',
    })
    start = time.monotonic()
    copied = []

    def copy_one(job):
        name, rec, group = job
        source = SOURCE / name
        target = OUT / group / name
        raw = source.read_bytes()
        if len(raw) != rec['bytes'] or hashlib.sha256(raw).hexdigest() != rec['sha256']:
            raise ValueError('Source changed: ' + name)
        with target.open('xb') as file:
            file.write(raw)
        if target.stat().st_size != rec['bytes'] or sha(target) != rec['sha256']:
            raise ValueError('Target copy failed: ' + name)
        if target.is_symlink() or target.stat().st_nlink != 1:
            raise ValueError('Target must be an independent copy: ' + name)
        return {'file_name': name, 'folder': group, 'source_path': str(source), 'target_path': str(target),
                'bytes': rec['bytes'], 'sha256': rec['sha256'], 'T055_label': baseline[name],
                'red_filtered_label': filtered[name]}

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(copy_one, job) for job in jobs]
            for future in as_completed(futures):
                copied.append(future.result())
                if len(copied) % 500 == 0:
                    print('Copied and verified %d/5313' % len(copied), flush=True)
        copied.sort(key=lambda row: row['file_name'])
        with (OUT / '分类清单_20261017.csv').open('x', encoding='utf-8-sig', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(copied[0]))
            writer.writeheader()
            writer.writerows(copied)
        receipt = {'scope': 'T055_three_disjoint_picture_folders_20261017', 'status': 'COPIED_AND_HASH_VERIFIED',
                   'pass': True, 'counts': counts, 'total_images': len(copied), 'total_bytes': total_bytes,
                   'elapsed_seconds': time.monotonic() - start, 'image_SHA_checks': len(copied),
                   'source_and_target_byte_identical': True, 'originals_modified': False,
                   'independent_copies_not_links': True, 'classification_is_not_ground_truth': True,
                   'csv_sha256': sha(OUT / '分类清单_20261017.csv')}
        write(OUT / 'copy_receipt_20261017.json', receipt)
        note = '''# T055图片分类副本

日期：2026-10-17。原图片与模型预测不修改。这里是按模型结果分组，不能当作人工真值标签。

- 01_有火_1093张：T055原判有火且通过红色过滤。
- 02_无火_4114张：T055原判无火。
- 03_红色像素排除_106张：T055原判有火，但被固定红色规则否决。

三个文件夹互不重复，合计5313张，文件名与原件保持一致，全部为真实独立副本而非链接。
T055原始1199张有火 = 第1夹1093张 + 第3夹106张。
红色过滤后4220张无火 = 第2夹4114张 + 第3夹106张。

分类清单CSV记录源路径、目标路径、SHA256、字节大小和两版标签。
复制回执记录全部文件哈希核验。原图未搬移、删除、覆盖；没有重新推理、训练或上传平台。
'''
        with (OUT / '说明_20261017.md').open('x', encoding='utf-8') as file:
            file.write(note)
        print(json.dumps({'pass': True, 'root': str(OUT), 'counts': counts, 'bytes': total_bytes}, ensure_ascii=False))
    except Exception as exc:
        write(OUT / 'copy_failure_20261017.json', {'pass': False, 'error': str(exc), 'completed': len(copied), 'site_preserved': True})
        raise


if __name__ == '__main__':
    main()
