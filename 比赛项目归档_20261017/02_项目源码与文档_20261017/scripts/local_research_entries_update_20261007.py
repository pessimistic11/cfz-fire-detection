"""Update snapshotted fixed entry links without changing historical documents."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
SNAP=Path('F:/AI/fire_project/audits/local_research_closeout_20261007/entry_snapshot_manifest_20261007.json')
from scripts.local_visual_adaptation_20261006.data import sha,write
manifest=json.loads(SNAP.read_text(encoding='utf-8'));assert manifest['verified']
for r in manifest['files']:
    assert sha(Path(r['snapshot']))==r['sha256'] and sha(Path(r['path']))==r['sha256']
newdocnames=['项目规范','项目当前状态','文档索引','项目目录与资产索引'];changed=[]
for rel in ['README.md','AGENTS.md','CLAUDE.md','docs/PROJECT_STRUCTURE.md','docs/coordination/项目当前状态.md','docs/coordination/文档索引.md']:
    p=ROOT/rel;text=p.read_text(encoding='utf-8');text=text.replace('更新：2026-10-06','更新：2026-10-07')
    for name in newdocnames:text=text.replace(name+'_20261006.md',name+'_20261007.md')
    text+='\n\n20261007本地推进：S16训练先验校正F1 0.877778、Recall 0.914352，KEEP_N3；32张新错误观察已补齐，标签未改。官方框监督局部视觉微调的本地准备/真实工程/上传包通过，正式0/30，现需要云端工程与吞吐核定。用户授权仅推进至此时提醒，未连接/重启主机或沿用旧30元范围。最新事实与云端交接见20261007状态和索引；上述旧“本轮收尾/未执行”按原记录日期解释。\n'
    p.write_text(text,encoding='utf-8');changed.append({'path':str(p),'sha256':sha(p)})
policy=ROOT/'configs/project_maintenance/naming_policy_20261002.json';d=json.loads(policy.read_text(encoding='utf-8'))
added=[p.relative_to(ROOT).as_posix() for p in (ROOT/'docs/coordination').glob('*_20261007.md')]
added+=['docs/coordination/reports/metric_advancement/S16校正与视觉微调本地准备事实报告_20261007.md','docs/coordination/guides/局部视觉微调云端阶段交接_20261007.md','docs/coordination/S16训练先验校正冻结协议_20261006.md','docs/coordination/S16训练先验校正冻结协议_工程修订1_20261006.md','docs/coordination/官方框监督局部视觉微调协议_20261006.md']
for p in added:
    if p not in d['active_documents']:d['active_documents'].append(p)
policy.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');changed.append({'path':str(policy),'sha256':sha(policy)})
write(SNAP.parent/'entry_updates_20261007.json',{'files':changed,'history_whitelist_modified':False,'migration_count':0})
print('ENTRY_LINKS_UPDATED7')
