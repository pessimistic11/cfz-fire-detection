"""Close competition entry points with verified snapshots; preserve all running paths."""
import hashlib
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[2]
WORK = Path('F:/AI/fire_project/archives/competition_closed_20261017/attempt2_20261017')
READY = WORK / 'upload_ready_20261017'
FINAL = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt2_train_repro_20261017/fire_recognition_final_delivery_rev2_20261017.zip')
FINAL_SHA = '4eff93eda3e1962ec513e0a50da352d7e9320660318c6e59cfadafc163ee12b5'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    READY.mkdir(exist_ok=False)
    snapshot = WORK / 'workspace_before_organization_20261017'
    snapshot.mkdir()
    history = PROJECT / 'docs/coordination/archive/status/赛后整理前入口_20261017'
    history.mkdir(parents=True, exist_ok=False)
    names = ['README.md', 'AGENTS.md', 'CLAUDE.md', 'docs/coordination/项目规范_20261007.md',
             'docs/coordination/项目当前状态_20261007.md', 'docs/coordination/文档索引_20261007.md',
             'docs/coordination/项目目录与资产索引_20261007.md']
    copies = []
    for name in names:
        source = PROJECT / name
        raw = source.read_bytes()
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle: handle.write(raw)
        original_copy = history / Path(name).name
        with original_copy.open('xb') as handle: handle.write(raw)
        assert sha(source) == sha(target) == sha(original_copy)
        copies.append({'original': name, 'snapshot': str(target), 'sha256': sha(source), 'action': 'copy_original_before_entry_update'})
    write(snapshot / 'snapshot_manifest_20261017.json', copies)
    write(history / '归档原文说明_20261017.md', '''# 赛后整理前入口原文

日期：2026-10-17。本目录是七份启动/状态/索引文件整理前的逐字节副本，没有移动原运行资产或修改历史实验事实。
原状态及索引的相对链接以原docs/coordination目录为基准；阅读历史报告请优先使用现在的文档索引，或者恢复至原路径后阅读。原文件路径和SHA见F盘归档工作目录的snapshot_manifest。历史“待开机/继续训练”不是现在的执行授权。
''')
    assert sha(FINAL) == FINAL_SHA
    protected = {'final_release': {'path': str(FINAL), 'sha256': FINAL_SHA}}
    for path in sorted((PROJECT / 'models/n3_final').glob('*.pt')):
        protected[path.name] = {'path': str(path), 'sha256': sha(path)}
    for name in ('configs/frozen_candidates/20260830_n3_submission_baseline.json',
                 'configs/n3_yolo_final_20260820.json', 'data/n3_20260820/official1100_grouped_folds.csv',
                 'train/train_image.json', 'train/train_coco.json',
                 'docs/coordination/达标候选交付与F1继续提升执行计划_20261007.md'):
        protected[name] = {'path': str(PROJECT / name), 'sha256': sha(PROJECT / name)}
    write(WORK / 'protected_assets_before_20261017.json', protected)
    result = subprocess.run(['git', 'status', '--porcelain=v1', '-z'], cwd=PROJECT, capture_output=True, check=True)
    with (WORK / 'git_status_before_20261017.bin').open('xb') as handle: handle.write(result.stdout)
    write(WORK / 'git_metadata_20261017.json', {
        'head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip(),
        'branch': subprocess.check_output(['git','branch','--show-current'],cwd=PROJECT,text=True).strip(),
        'working_tree_preserved': True, 'no_reset_stash_clean_stage_commit_branch_creation': True})
    path_audit = json.loads((WORK / 'git_history_path_audit_20261017.json').read_text(encoding='utf-8'))
    if path_audit['bundle_allowed']:
        with (WORK / 'git_bundle_creation_20261017.log').open('xb') as log:
            subprocess.run(['git','bundle','create',str(WORK/'git_history_20261017.bundle'),'--all'],cwd=PROJECT,stdout=log,stderr=log,check=True)
            subprocess.run(['git','bundle','verify',str(WORK/'git_history_20261017.bundle')],cwd=PROJECT,stdout=log,stderr=log,check=True)
    closeout = '''# 比赛项目归档与恢复导航

更新：2026-10-17。用户确认比赛结束，本项目进入归档模式，不再自动训练、租用/启动GPU、试阈值或提交结果。

## 最终事实

- 平台最高显示F1 **0.6711**，对应V_official原权重＋0.55阈值＋整图零红像素否决；5313图，1093有火/4220无火。
- 最终JSON SHA：`e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee`。
- 组委会复现材料以最终rev2 ZIP为准，SHA：`4eff93eda3e1962ec513e0a50da352d7e9320660318c6e59cfadafc163ee12b5`。含独立训练入口，完整20轮及全5313新GPU前向未在交付复审重跑，不保证跨硬件相同权重/成绩。
- N3历史默认入口及权重不改；其内部F1 0.889130与官方0.6711不是同一个分数口径。历史0.9745失效。
- 模型邮件材料截止通知为10月20日24时；本地准备不等于已发邮件。用户自行上传网盘。

## 分层保管

| 层 | 内容 | 阅读方式 |
|---|---|---|
| 最终交付 | rev2 ZIP、最终JSON、九次平台显示成绩 | 最终交付复现审核报告 |
| 当前源码/文档 | 完整未提交工作区的安全可归档文件、原官方文件、测试、Git bundle与状态 | 源码快照及本索引 |
| 研究证据 | 所有允许归档的历史模型、数据、日志、报告、失败现场与上传包 | F盘文件索引，按原路径恢复 |
| 可再生缓存 | 允许归档的已有特征/图集等也保留，相同文件在归档副本内部复用存储 | 不因整理删除原件 |
| 受保护/私密 | .git原目录、凭据、blind/lockbox/private、工具私密现场与未知联接 | 不读取、不递归盘点、不纳入上传；保留原位 |

旧计划、旧运行册和旧交接均是历史证据。原Python模块、数据路径和被代码引用的旧说明不批量移动，以免破坏冻结SHA与历史恢复。七份杂乱长入口原文已逐字节另存至archive/status/赛后整理前入口_20261017，当前状态/索引已重写为赛后入口。

## 上传归档与恢复

归档目录：F:/AI/fire_project/archives/competition_closed_20261017/attempt2_20261017/upload_ready_20261017。

它是个人全项目备份，和仅供组委会的1.38GiB模型包用途不同。用户最新要求为普通文件夹，不新建ZIP/TAR或分卷；最终模型解包目录可直接使用。相同文件只在新副本之间使用硬链接，与原件不共享；既有ZIP/TAR作为历史产物保留。网盘上传可能按逻辑文件大小计费。

以归档目录内的归档总览、校验清单与验收回执判断实际构建/核验完成状态；本页不提前代替归档验收。恢复只写到全新目录，不覆盖现有项目；环境和凭据需自行重建。历史文件的原F盘绝对路径是证据，迁移机器时以根路径映射说明为准。
'''
    write(PROJECT / 'docs/coordination/比赛项目归档与恢复导航_20261017.md', closeout)
    (PROJECT/'README.md').write_text('''# 火情识别比赛项目（赛后归档）

更新：2026-10-17。比赛已结束，当前只做保全、复现与归档；不自动重新训练、开机或提交。

1. [归档与恢复导航](docs/coordination/比赛项目归档与恢复导航_20261017.md)：最终版本、资产分层、网盘备份与恢复。
2. [当前状态](docs/coordination/项目当前状态_20261007.md)：最终事实及真正待办。
3. [文档索引](docs/coordination/文档索引_20261007.md)：按最终交付和研究阶段阅读。
4. [项目规范](docs/coordination/项目规范_20261007.md)：日期命名、受保护区域、原件保全。

平台最高显示F1 **0.6711**：V_official＋0.55阈值＋整图零红像素否决，5313图（1093有火/4220无火）。最终复现包是rev2，见[独立训练与推理复现审核](docs/coordination/reports/competition_day/最终交付包独立训练与推理复现审核及修订2_20261017.md)。不将内部OOF分数冒充官方成绩。

旧N3默认入口、三权重及阈值0.03267567345保持不变；演示阈值0.283属于演示配置。最终参赛模型有独立入口，不修改历史基线。官方1100训练图、标签、来源与旧封印不改。

原运行路径与历史文件保留。旧长入口原文见docs/coordination/archive/status/赛后整理前入口_20261017；原源码和未提交改动已纳入归档范围，不清理、回滚或stash。任何以后新增研究须有新的用户任务，旧交接不构成授权。
''',encoding='utf-8',newline='\n')
    (PROJECT/'docs/coordination/项目当前状态_20261007.md').write_text('''# 项目当前状态

更新：2026-10-17。**比赛结束，归档模式。**

## 最终结果

- 平台截图最高F1 **0.6711**，2026-10-17 15:59:53提交成功；未取得官方逐图真值/Recall/最终名次。
- 最终方法：V_official原权重＋0.55全局阈值＋整图零红像素否决；5313图、1093正/4220负。
- 最终JSON SHA `e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee`。
- 最终复现材料使用rev2 ZIP（SHA `4eff93eda3e1962ec513e0a50da352d7e9320660318c6e59cfadafc163ee12b5`），见[复现审核](reports/competition_day/最终交付包独立训练与推理复现审核及修订2_20261017.md)。

## 保全和剩余事项

旧N3/官方数据/标签/冻结计划/历史失败现场不改；没有新的训练或GPU使用授权，不自行重启云主机。所有预算、旧未完成指令、早期交接按其当时语境保留，不再作为当前待执行任务。

用户已要求先生成本地完整归档，随后自行上传网盘。[归档与恢复导航](比赛项目归档与恢复导航_20261017.md)为本阶段唯一入口；实际完成状态以F盘upload_ready中的验收回执为准。是否已上传网盘、是否已发模型邮件未核实，不能写成已完成。

完整训练/预测命令已交付，有限GPU工程验收通过；没有在交付复审重跑完整20epochs或5313GPU，不承诺跨硬件相同权重/F1。

整理前完整状态原文在archive/status/赛后整理前入口_20261017；所有阶段事实报告保留原文，旧长状态不再直接作为启动指令。
''',encoding='utf-8',newline='\n')
    (PROJECT/'docs/coordination/文档索引_20261007.md').write_text('''# 协作文档索引（赛后）

更新：2026-10-17。比赛已结束，先读[归档与恢复导航](比赛项目归档与恢复导航_20261017.md)。以下按用途阅读，不按旧交接重复开跑。

## 最终交付与复现

- [独立训练与推理复现审核及修订2](reports/competition_day/最终交付包独立训练与推理复现审核及修订2_20261017.md)：当前唯一推荐模型材料包，完整训练/预测命令与实测边界。
- [最终比赛材料整理与0.6711登记](reports/competition_day/最终比赛模型材料整理与0.6711成绩登记_20261017.md)：最高结果、九次平台显示成绩、邮件/网盘操作；包以修订2为准。
- [原整图颜色过滤复核](reports/competition_day/第一次整图颜色过滤复核与最后一次提交建议_20261017.md)：最终规则和事前风险判断。

## 正式推理与候选工程

- [正式五候选与交付包R2白名单](reports/competition_day/正式五候选与最终交付包验收及R2白名单_20261014.md)。
- [F_official提交交付裁决](reports/metric_advancement/F_official_G1独立复审与提交交付裁决_20261016.md)。
- [局部全量诊断与保守过滤](reports/competition_day/局部全量诊断独立复审与保守过滤交付_20261017.md)：工程证据，非最终提交规则。

## 历史训练与裁决

- [官方数据生产交付登记](reports/metric_advancement/达标候选B阶段生产交付与V_official后验登记_20261008.md)。
- [外部v2收尾](reports/metric_advancement/外部v2收尾执行报告_20261011.md)。
- [D-Fire语义白名单发布](reports/metric_advancement/D-Fire近重复闭环与2000语义白名单发布事实报告_20261009.md)。
- [C2五先导独立复核与停止](reports/metric_advancement/C2五先导独立复核与停止裁决_20261011.md)。
- [P3收尾与交接](reports/metric_advancement/P3收尾验收与交接_20261006.md)。

完整历史报告仍在reports各日期/阶段目录；完整旧索引原文在archive/status/赛后整理前入口_20261017。它们是证据，不是继续训练的授权。所有实验限制和阴性结论保持当时语境，不追改旧封印。

## 规范与恢复

- [项目规范](项目规范_20261007.md)。
- [当前状态](项目当前状态_20261007.md)。
- [历史资产索引](项目目录与资产索引_20261007.md)：原路径保留，旧“下一步”均属于历史。
''',encoding='utf-8',newline='\n')
    for name in ('AGENTS.md','CLAUDE.md'):
        path = PROJECT/name
        raw = path.read_text(encoding='utf-8')
        at = raw.find('\n')+1
        note = '\n更新：2026-10-17。**最新：比赛结束，归档模式。**先读docs/coordination/比赛项目归档与恢复导航_20261017.md、当前状态和索引。旧训练计划/交接/付费范围均非新执行授权；不自动开机、训练或提交。保留未提交改动、官方数据/N3/冻结计划/失败现场；原模块与被引用资产不迁移。私密/受保护区域不读取或上传，新文档仍带日期。下文为历史启动演进记录，以本条赛后状态及用户最新任务为准。\n\n'
        path.write_text(raw[:at]+note+raw[at:],encoding='utf-8',newline='\n')
    norm = PROJECT/'docs/coordination/项目规范_20261007.md'
    raw = norm.read_text(encoding='utf-8');at=raw.find('\n')+1
    norm.write_text(raw[:at]+'\n2026-10-17赛后补充：比赛已结束，当前任务仅归档与恢复。以下命名、保全、私密区域和冻结资产规则继续适用；旧研究/预算/开机待办均为历史，不自动授权执行。入口见[归档与恢复导航](比赛项目归档与恢复导航_20261017.md)。\n\n'+raw[at:],encoding='utf-8',newline='\n')
    for item in protected.values():
        assert sha(item['path']) == item['sha256']
    write(WORK/'organization_receipt_20261017.json',{'pass':True,'snapshot_files':len(copies),'protected_assets_unchanged':len(protected),
          'original_source_modules_not_moved':True,'root_bridge_readmes_kept_because_code_references':True,
          'historical_entry_copies':str(history),'no_deletion_reset_stash_commit':True,'git_bundle':(WORK/'git_history_20261017.bundle').exists()})
    print('ORGANIZED_ENTRIES_AND_SNAPSHOTS_VERIFIED',flush=True)


if __name__=='__main__':main()
