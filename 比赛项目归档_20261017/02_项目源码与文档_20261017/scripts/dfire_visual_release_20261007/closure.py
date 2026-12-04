"""Add immutable, image-bound visual decisions to duplicate review evidence."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .review import OUTPUT, sha, write_json


def record_near(page, observations):
    directory = OUTPUT / 'near'
    receipt = json.loads((directory / f'pairs_{page:03d}_20261007.json').read_text(encoding='utf8'))
    panel = directory / f'pairs_{page:03d}_20261007.jpg'
    if sha(panel) != receipt['panel_sha256']:
        raise ValueError('Damaged pair panel')
    cases = {r['case_id']: r for r in json.loads((directory / 'cases_20261007.json').read_text(encoding='utf8'))}
    if len(observations) != len(receipt['case_ids']) or {o['case_id'] for o in observations} != set(receipt['case_ids']):
        raise ValueError('All displayed cases must have exactly one decision')
    result = []
    for obs in observations:
        case = cases[obs['case_id']]
        if obs['decision'] not in ('distinct', 'near', 'uncertain') or not obs['evidence'].strip():
            raise ValueError('Invalid pair observation')
        if sha(case['query_path']) != case['image_sha256'] or sha(case['reference_path']) != case['reference_sha256']:
            raise ValueError('Pair source changed')
        result.append(dict(case, decision=obs['decision'], evidence=obs['evidence'],
                           original_audit_decision=case.get('decision'), reviewer='codex_root_visual',
                           panel_sha256=receipt['panel_sha256'], reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
                           action='retain_preexisting_component_hold'))
    write_json(directory / f'closure_{page:03d}_r2_20261007.json', {'observations': result, 'source_sha256': sha(Path(__file__))})
