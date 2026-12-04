"""Preserve the failed attempt and frozen sources before a serialization-only repair."""
from pathlib import Path
import json,hashlib,shutil
root=Path(__file__).resolve().parents[1]
run=Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt1')
snap=run/'failure_sources';snap.mkdir(exist_ok=False)
saved={}
for p in (root/'scripts/s16_prior_correction_20261006').glob('*.py'):
    q=snap/p.name;shutil.copyfile(p,q);assert p.read_bytes()==q.read_bytes();saved[p.name]=hashlib.sha256(q.read_bytes()).hexdigest()
with (run/'failure_record.json').open('x',encoding='utf-8') as f:json.dump({'failure':'numpy int32 confusion counts not JSON serializable; candidate report incomplete','repair':'cast confusion sum to Python int; fresh attempt2 only; no scoring/selection changes','original_sources':saved},f,indent=2)
print('Failure preserved; attempt1 unchanged outputs retained')
