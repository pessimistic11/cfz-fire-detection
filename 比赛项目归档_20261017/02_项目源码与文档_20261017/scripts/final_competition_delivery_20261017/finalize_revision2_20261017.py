"""Publish the audited revision2; old release and source assets remain unchanged."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from email.message import EmailMessage

WORK = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt2_train_repro_20261017')
ROOT = WORK / 'fire_recognition_final_delivery_rev2_20261017'
LOCAL = Path('C:/Users/34756/Desktop/比赛最终提交材料_20261017')
FINAL_SHA = 'e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as incoming, destination.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, 4*1024*1024)
    if sha(source) != sha(destination):
        raise ValueError('Copy mismatch')


def main():
    summary_path = WORK / '复现审核汇总_20261017.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    assert summary['pass'] and summary['two_runs_all_parameter_tensors_exact']
    assert summary['all_project_imports_resolve_inside_delivered_package']
    audit = ROOT / 'logs/reproduction_audit'
    copy(summary_path, audit / summary_path.name)
    copy(WORK / 'audit_cpu_preflight_20261017/preflight_receipt_20261017.json', audit / 'preflight_receipt_20261017.json')
    copy(WORK / 'audit_prefix16_20261017/manifest_20261017.json', audit / 'engineering_prefix16_manifest_20261017.json')
    for branch in ('a', 'b'):
        for name in ('training_reproduction_receipt_20261017.json', 'optimizer_steps.csv'):
            copy(WORK / f'audit_train2_{branch}_20261017' / name, audit / f'train2_{branch}' / name)
    for folder in ('audit_gpu_predict3_20261017', 'audit_gpu_single_0_20261017',
                   'audit_gpu_single_1_20261017', 'audit_gpu_single_2_20261017'):
        for relative in ('run_receipt_20261017.json', 'detailed_predictions_20261017.csv',
                         'visual_forward_20261017/run_receipt.json', 'visual_forward_20261017/detailed_scores.csv'):
            copy(WORK / folder / relative, audit / folder / relative)
    introduction = ROOT / '开始阅读_20261017.md'
    text = introduction.read_text(encoding='utf-8')
    text = text.replace('日期：2026-10-17。本包', '日期：2026-10-17，**修订2：新增独立训练复现与真实GPU工程验证。**本包')
    text = text.replace('不包含官方测试图片、人工测试真值、账号凭据或邮件身份资料。原始训练/推理回执保留当时路径、阈值和阶段状态；本说明给出最终映射，不追改历史。包内未附缓存体，训练日志和配方可核查，不能宣称这是已验证的一键从零重训包。',
        '''不包含官方测试图片、人工测试真值、账号凭据或邮件身份资料。原始训练/推理回执保留当时路径、阈值和阶段状态；本说明给出最终映射，不追改历史。

## 完整训练复现（修订2新增）

请阅读 `docs/审核者完整复现手册_20261017.md`。`reproduce_training_20261017.py` 提供 preflight → cache → train：直接从原官方数据重建记录、从原预训练视觉塔重建约41GB选路缓存、从新头开始执行原20epochs/2760更新生产配方。`predict_retrained_20261017.py` 提供完整重训后预测，明确拒绝工程短训练。无需原云端、内部预算/审批/受理件、旧缓存体或开发者盘符。

实测：1100记录重新推导精确一致；GPU重建16图缓存；两次各2步真实参数更新与重载一致；缓存/RGB选路对照通过；现成最终模型GPU3图及3次单张重载评分精确一致。**本轮未重跑全量20epoch、全部5313新GPU前向或干净新环境安装，不承诺重新训练的权重SHA/官方F1与原模型相同。**此前完整5313 CPU后处理原字节复现继续有效；缓存模式与真实前向模式清楚分开。

技术包可用于独立执行完整训练/预测流程；工程抽样证据不冒充全量端到端重训验收，详见 `logs/reproduction_audit/复现审核汇总_20261017.json`。''')
    introduction.write_text(text, encoding='utf-8', newline='\n')
    env_doc = ROOT / 'docs/复现与环境说明_20261017.md'
    text = env_doc.read_text(encoding='utf-8').replace(
        '日期：2026-10-17。此整合入口复用原模型字节与原前向实现；本轮验证完整5313缓存分数+真实图片颜色重算，不重新运行GPU。',
        '日期：2026-10-17，修订2。整合入口复用原模型字节与原前向实现；初版完整5313 CPU缓存分数+真实图片颜色重算已通过，本修订另实跑GPU3图及3次单张重载和有限训练工程。完整训练/缓存重建步骤及本轮未全量重训的边界，请先读同目录《审核者完整复现手册_20261017.md》。')
    env_doc.write_text(text, encoding='utf-8', newline='\n')
    audit_description = '''# 复现可用性审核结论

日期：2026-10-17。修订2补齐初版实际缺失的训练缓存重建/独立训练入口及步骤说明，原最高分权重、0.55与整图颜色规则、原5313结果不变。

| 事项 | 本轮实际证据 | 完整重跑状态 |
|---|---|---|
| 数据记录 | 从1100原图/标签/COCO/来源重新推导，精确一致 | 完成 |
| 原提交后处理 | 原5313分数+1199真实图颜色，JSON逐字节同原件 | 初版完整复算复用 |
| 最终模型GPU推理 | 3图真实前向，另逐张3次重载，分数/标签同原记录 | 全5313 GPU未再次执行 |
| 从零缓存 | 16图真实GPU生成prefix，初始化/成员/文件SHA核验 | 1100缓存未再次执行，有完整入口 |
| 从头训练 | 两次各2更新/16图次，全部参数、loss/梯度/lr精确一致；头更新、冻结prefix不变、保存/重载一致 | 全20epochs未再次执行，有完整入口 |
| 选路数值 | 更新后缓存prefix路径与原RGB路径两图21logit/argmax对照 | 具体最大差见JSON |
| 失败防护 | 8类坏缓存拒绝；工程权重被完整训练预测入口拒绝 | 完成 |
| 运行依赖 | 从仓库外执行，所有项目模块解析到随包代码 | 完成；新虚拟环境联网安装未实跑 |

审核者可按手册自行从原始预训练塔训练最终固定配方，并使用已交付模型或自己的完整重训模型对主办方测试图片预测。完整流程可执行不等于本轮已重复跑完全程；同硬件工程复现不能扩成跨硬件同权重SHA或同官方F1保证。已交付最高模型官方显示0.6711；新重训模型没有官方成绩。
'''
    write(ROOT / 'docs/复现可用性审核结论_20261017.md', audit_description)
    assert sha(ROOT / 'results/FINAL_T055_WHOLE_RED_20261017.json') == FINAL_SHA
    # Recheck all frozen model members. The added reviewer tools sit outside the old pack.
    manifest = json.loads((ROOT / 'model/V_official/pack_manifest_20261007.json').read_text(encoding='utf-8'))
    for name, item in manifest['members'].items():
        assert sha(ROOT / 'model/V_official' / name) == item['sha256']
    members = sorted(path for path in ROOT.rglob('*') if path.is_file())
    assert not any('__pycache__' in path.parts for path in members)
    for path in members:
        if path.suffix == '.py':
            compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
        if path.suffix.lower() in {'.json', '.csv', '.md', '.txt', '.log', '.py'}:
            content = path.read_text(encoding='utf-8-sig')
            assert '19517927131' not in content and '陈乐观' not in content and 'root@connect.' not in content
    write(ROOT / 'SHA256SUMS_20261017.txt', ''.join(sha(p) + '  ' + p.relative_to(ROOT).as_posix() + '\n' for p in members))
    members = sorted(path for path in ROOT.rglob('*') if path.is_file())
    archive = WORK / 'fire_recognition_final_delivery_rev2_20261017.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as output:
        for path in members:
            output.write(path, path.relative_to(WORK).as_posix())
    print('REV2_ZIP_BUILT', len(members), flush=True)
    expected = {path.relative_to(WORK).as_posix(): sha(path) for path in members}
    with zipfile.ZipFile(archive) as incoming:
        assert len(incoming.infolist()) == len(expected) and set(incoming.namelist()) == set(expected)
        for item in incoming.infolist():
            with incoming.open(item) as handle:
                assert hashlib.file_digest(handle, 'sha256').hexdigest() == expected[item.filename]
    digest = sha(archive)
    receipt = {'pass': True, 'archive': str(archive), 'archive_bytes': archive.stat().st_size,
               'archive_sha256': digest, 'members': len(members), 'all_zip_members_rehashed': True,
               'original_25_model_members_unchanged': True, 'original_result_sha256': FINAL_SHA,
               'new_full_training_not_executed': True, 'audit_summary_sha256': sha(summary_path)}
    write(WORK / 'archive_acceptance_rev2_20261017.json', receipt)
    write(WORK / 'SHA256_归档_修订2_20261017.txt', digest + '  ' + archive.name + '\n')
    # Keep original desktop drafts and their hashes before adding the new recommended files.
    snapshot = WORK / 'desktop_before_revision2_20261017'
    snapshot.mkdir()
    for name in ('提交操作清单_20261017.md', '邮件正文_填写网盘链接后发送_20261017.txt', '模型包位置与哈希_20261017.txt'):
        copy(LOCAL / name, snapshot / name)
    old_mail = (LOCAL / '邮件正文_填写网盘链接后发送_20261017.txt').read_text(encoding='utf-8')
    new_mail = old_mail.replace('fire_recognition_final_delivery_20261017.zip', archive.name)
    new_mail = new_mail.replace('1,479,594,751', f'{archive.stat().st_size:,}')
    new_mail = new_mail.replace('ef1620fafcc6072269c016acd9ce88124167d6a26e155c0ec340c8394b8546b8', digest)
    new_mail = new_mail.replace('完整文件校验清单。', '完整文件校验清单；另补充无需原云端或内部审批文件的训练缓存重建、从原预训练塔执行20轮训练及重训后预测入口。')
    write(LOCAL / '邮件正文_修订2_填写网盘链接后发送_20261017.txt', new_mail)
    message = EmailMessage()
    message['To'] = 'rgznjs@hdu.edu.cn'
    message['Subject'] = '【算法挑战赛赛题1】模型材料提交—杭州电子科技大学—CFZ—陈乐观'
    message['X-Unsent'] = '1'
    message.set_content(new_mail.split('\n\n', 1)[1])
    with (LOCAL / '待发送邮件_修订2_20261017.eml').open('xb') as handle:
        handle.write(message.as_bytes())
    checklist = f'''# 最新提交入口（修订2）

更新：2026-10-17。**请上传修订2 ZIP，初版保留历史。**最高分权重和结果仍为原0.6711，没有重新训练或修改提交。

- 完整包：`{archive}`，约{archive.stat().st_size/1024**3:.2f}GiB。
- SHA256：`{digest}`。
- 当前邮件：`邮件正文_修订2_填写网盘链接后发送_20261017.txt`。
- 审核者手册在ZIP的 `docs/审核者完整复现手册_20261017.md`。

本修订补齐审核者独立缓存重建、最终模型20轮训练和重训后预测所需入口；原1100数据/模型/日志齐全，内部审批/旧缓存/开发者电脑均非运行前置。CPU1100记录复原、GPU16图缓存、两次各2步训练、GPU3图及3次单张预测已实测通过。完整20轮和5313GPU未在此轮重跑，跨硬件同SHA/同F1不保证。

把上述ZIP上传网盘，确认分享可下载，填写链接与提取码、核对联系方式，于**10月20日24时前**发至 **rgznjs@hdu.edu.cn**。若已上传初版，应补传修订2，并明确以新文件为复现材料，不用重复上传平台结果JSON。本轮尚未上传或发邮件。
'''
    write(LOCAL / '提交操作清单_修订2_20261017.md', checklist)
    write(LOCAL / '最新提交入口_20261017.md', checklist)
    old_checklist = LOCAL / '提交操作清单_20261017.md'
    old_checklist.write_text('> **最新材料已更新为修订2，请优先查看同目录《最新提交入口_20261017.md》并上传rev2 ZIP。以下为初版历史。**\n\n' + old_checklist.read_text(encoding='utf-8'), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
