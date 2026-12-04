"""Record completed local work and evidence; no cloud or matrix dispatch."""
from pathlib import Path
import json
from scripts.local_visual_adaptation_20261006.data import sha,write
ROOT=Path(__file__).resolve().parents[1];OUT=Path('F:/AI/fire_project/audits/local_research_closeout_20261007')
def main():
    paths=[ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'CLAUDE.md']+list((ROOT/'docs/coordination').glob('*_20261007.md'))
    paths+=[ROOT/'docs/coordination/reports/metric_advancement/S16校正与视觉微调本地准备事实报告_20261007.md',ROOT/'docs/coordination/guides/局部视觉微调云端阶段交接_20261007.md']
    paths+=list((ROOT/'scripts/local_visual_adaptation_20261006').glob('*.py'))
    expected=Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt1/frozen.json');d=json.loads(expected.read_text(encoding='utf-8'))
    original=ROOT/'docs/coordination/S16训练先验校正冻结协议_20261006.md';assert sha(original)==d['dependencies'][str(original)]
    paths.append(original)
    evidence=[Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt2/acceptance.json'),Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt2/result/report.json'),Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2/engineering_attempt1/receipt_20261007.json'),Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2/optimizer_benchmark_20261007.json'),Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2/prefix_probe_20261007.json'),Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/package_manifest_修订2_20261007.json'),Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/roundtrip_verification_20261007.json'),OUT/'protected_assets_20261007.json']
    tests=[ROOT/'tests/test_s16_prior_correction_20261006.py']+list((ROOT/'tests').glob('test_local_visual*_20261007.py'))
    write(OUT/'pytest_receipt_20261007.json',{'captured_from':'completed exec_command pytest -q output','passed':12,'elapsed_seconds':5.16,'exit_code':0,'files_sha256':{str(p):sha(p) for p in tests}})
    write(OUT/'preparation_failures_20261007.json',{'failures':[{'stage':'first prepare','error':'ValueError: Box out of bounds','outcome':'no data_manifest or optimizer updates; known official four-box intersection policy added in dated revision'},{'stage':'premature smoke','error':'FileNotFoundError: data_manifest.json','outcome':'no CUDA model update; sequencing corrected'}],'scope':'Recorded from actual command outputs; initial data.py was not independently snapshotted, no byte-exact failure-source claim'})
    write(OUT/'complete_20261007.json',{'status':'LOCAL_COMPLETE_CLOUD_REQUIRED','default':'N3','s16_verdict':'KEEP_N3','formal_visual_fits':0,'cloud_connected':False,'new_paid_authorization_created':False,'entry_source_sha256':{str(p):sha(p) for p in paths},'evidence_sha256':{str(p):sha(p) for p in evidence},'pytest_passed':12,'official_asset_checks':2234,'upload_roundtrip_members':1126,'limitation':'2-image CUDA probes and basic formal interface only; full training, cloud environment/throughput, complete independent formal acceptance and final production freeze remain future work'})
    print('LOCAL_COMPLETE_CLOUD_REQUIRED')
if __name__=='__main__':main()
