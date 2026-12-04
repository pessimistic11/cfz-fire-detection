"""Human-readable compact status, no writes and no training."""
import json
from .common import read

def summary(run_root):
    report = read(run_root/'evaluation/report.json')
    result = {'overall': report['overall'], 'scope': report['scope']}
    verdict = run_root/'evaluation/verdict.json'
    result['verdict'] = read(verdict)['verdict'] if verdict.exists() else 'PENDING_INDEPENDENT_ACCEPTANCE'
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
