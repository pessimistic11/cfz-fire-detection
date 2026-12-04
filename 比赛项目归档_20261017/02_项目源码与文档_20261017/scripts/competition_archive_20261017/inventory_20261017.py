"""Safe metadata-only project inventory; never follow links or inspect protected areas."""
import collections
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ASSETS = Path('F:/AI/fire_project')
WORK = ASSETS / 'archives/competition_closed_20261017/attempt2_20261017'
PROTECTED = {'.git', 'blind', 'lockbox', 'private', '.secrets', '.ssh', '.credentials', '.codex', '.config',
             '.agent_tmp', '.agents', '.claude', '.firecrawl', '.ultralytics', '.vscode',
             '.zcode', '__pycache__', '.pytest_cache', '.ruff_cache', 'node_modules',
             '.venv', 'venv', 'site-packages', 'envs'}


def protected(name):
    value = name.casefold()
    return value in PROTECTED or value.startswith(('.env', 'blind', 'lockbox')) or any(p in value for p in ('credential', 'secret', 'private')) or Path(value).suffix in {'.pem', '.key', '.pfx', '.p12'}


def main():
    WORK.mkdir(parents=True, exist_ok=False)
    totals, extensions = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    large, skipped, total_count, total_bytes = [], [], 0, 0
    with (WORK / 'inventory_metadata_20261017.jsonl').open('x', encoding='utf-8') as output:
        for namespace, root in [('project', PROJECT), ('assets', ASSETS)]:
            stack = [root]
            while stack:
                directory = stack.pop()
                try:
                    entries = sorted(os.scandir(directory), key=lambda e: e.name)
                except OSError:
                    skipped.append({'namespace': namespace, 'path': directory.relative_to(root).as_posix(), 'reason': 'unreadable_directory'})
                    continue
                for entry in entries:
                    path = Path(entry.path)
                    relative = path.relative_to(root).as_posix()
                    if path == WORK or (namespace == 'assets' and relative == 'archives/competition_closed_20261017'):
                        continue
                    if protected(entry.name):
                        skipped.append({'namespace': namespace, 'path': relative, 'reason': 'protected_or_tool_runtime_not_read'})
                        continue
                    if namespace == 'assets' and relative in {'cloud_ops_20261007', 'massgen_temp', 'massgen_snapshots'}:
                        skipped.append({'namespace': namespace, 'path': relative, 'reason': 'private_tool_operating_context_not_enumerated'})
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if entry.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                        skipped.append({'namespace': namespace, 'path': relative, 'reason': 'junction_or_symlink_not_followed'})
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        row = {'namespace': namespace, 'relative': relative, 'path': str(path),
                               'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns, 'suffix': path.suffix.lower()}
                        output.write(json.dumps(row, ensure_ascii=False) + '\n')
                        parts = Path(relative).parts
                        bucket = namespace + '/' + '/'.join(parts[:2])
                        totals[bucket][0] += 1
                        totals[bucket][1] += info.st_size
                        extensions[row['suffix']][0] += 1
                        extensions[row['suffix']][1] += info.st_size
                        total_count += 1
                        total_bytes += info.st_size
                        if info.st_size >= 500 * 1024**2:
                            large.append({k: row[k] for k in ('namespace', 'relative', 'bytes')})
                        if total_count % 20000 == 0:
                            print('metadata', total_count, 'GiB', round(total_bytes/1024**3, 1), flush=True)
    report = {'metadata_only': True, 'files': total_count, 'bytes': total_bytes,
              'buckets': dict(sorted(totals.items(), key=lambda pair: -pair[1][1])),
              'extensions': dict(sorted(extensions.items(), key=lambda pair: -pair[1][1])),
              'large_files': sorted(large, key=lambda row: -row['bytes']), 'skipped': skipped}
    with (WORK / 'inventory_summary_20261017.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({'files': total_count, 'GiB': round(total_bytes/1024**3, 2),
                      'top_buckets': [(k, v[0], round(v[1]/1024**3, 2)) for k,v in list(report['buckets'].items())[:25]],
                      'top_extensions': [(k,v[0],round(v[1]/1024**3,2)) for k,v in list(report['extensions'].items())[:12]],
                      'large_files_count':len(large), 'skipped_entries':len(skipped)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
