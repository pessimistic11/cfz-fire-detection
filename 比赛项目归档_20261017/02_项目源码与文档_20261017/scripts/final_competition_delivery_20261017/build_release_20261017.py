"""Assemble an explicit, immutable final competition delivery; no training or sending."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
WORK = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt1_20261017')
PACKAGE = WORK / 'fire_recognition_final_delivery_20261017'
LOCAL = Path('C:/Users/34756/Desktop/比赛最终提交材料_20261017')
PRODUCTION = Path('F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007')
BASE = PRODUCTION / 'accept/packs/V_official'
B = Path('F:/AI/fire_project/runs/competition_day_20261014/B_inference/formal_attempt1_20261014')
COLOR = Path('F:/AI/fire_project/runs/red_pixel_veto_20261017/attempt1_20261017')
EXTERNAL = Path('F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1/revision1_20261008/release2000')
PREVIOUS_RELEASE = Path('F:/AI/fire_project/runs/competition_day_20261014/C_delivery/attempt9_20261014/final_package_20261014')
FINAL = Path('F:/AI/fire_project/outputs/last_submission_recommendation_20261017/attempt1_20261017/FINAL_T055_WHOLE_RED_20261017.json')
FINAL_SHA = 'e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee'
TEMP = Path('C:/Users/34756/AppData/Local/Temp')
COPIES = []


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def copy(source, relative, expected=None):
    source = Path(source)
    if {'private', 'blind', 'lockbox', '.git', '.ssh'}.intersection(p.casefold() for p in source.parts):
        raise ValueError('Protected input')
    target = PACKAGE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    digest = sha(source)
    if expected is not None and digest != expected:
        raise ValueError('Source hash mismatch: ' + str(source))
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
    if sha(target) != digest:
        raise ValueError('Copy hash mismatch')
    COPIES.append({'source': str(source), 'destination': relative, 'bytes': target.stat().st_size, 'sha256': digest})
    return target


def copy_small_directory(source, prefix):
    # Only an explicitly approved, already audited release directory is traversed.
    source = Path(source)
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected release symlink')
        if path.is_file():
            copy(path, str(Path(prefix) / path.relative_to(source)))


def check_external_tar(path, allowlist):
    expected = {}
    for row in allowlist['rows']:
        for kind in ('image', 'label'):
            expected[row['relative_' + kind + '_path']] = row[kind + '_sha256']
    found = set()
    with tarfile.open(path, 'r:') as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or member.name.startswith('/') or '..' in Path(member.name).parts:
                raise ValueError('Unsafe external archive')
            name = member.name.removeprefix('./')
            candidates = [key for key in expected if name == key or name.endswith('/' + key)]
            if candidates:
                if len(candidates) != 1 or candidates[0] in found:
                    raise ValueError('Duplicate external member')
                key = candidates[0]
                with archive.extractfile(member) as handle:
                    actual = hashlib.file_digest(handle, 'sha256').hexdigest()
                if actual != expected[key]:
                    raise ValueError('External member hash mismatch')
                found.add(key)
    if set(expected) != found:
        raise ValueError('External data incomplete')
    return {'pass': True, 'images': 2000, 'labels': 2000, 'verified_data_members': len(found), 'tar_sha256': sha(path)}


def documents():
    write(PACKAGE / '开始阅读_20261017.md', '''# 火情识别最终提交材料

日期：2026-10-17。本包对应平台截图中2026-10-17 15:59:53提交成功、显示F1 **0.6711** 的 `FINAL_T055_WHOLE_RED_20261017.json`。这是平台显示成绩，未取得官方逐图真值，不能据此提供Precision/Recall或混淆矩阵。

最终算法：原V_official模型固定21视图取最大logit并计算sigmoid；以未舍入概率 `score >= 0.55` 初判；仅对初判有火图，EXIF转正、原尺寸完整RGB图转OpenCV HSV，若整图没有 `(H<=10 或 H>=170) 且 S>=80 且 V>=80` 的像素则改为0。至少一个像素即保留；原0保持0。没有局部窗口过滤、T070叠加、额外模型融合或逐图人工例外。

5313图的最终文件：`results/FINAL_T055_WHOLE_RED_20261017.json`，1093有火、4220无火；SHA256 `e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee`。

## 内容

- `model/V_official/`：原冻结权重、离线视觉塔、配置、原代码；字节未改。包内原阈值0.014730332884937525是历史属性，**本最终算法由外层入口明确采用0.55**，不得直接拿原包阈值替代。
- `predict_final_20261017.py`、`code/`：整合入口及原阈值/颜色实现副本。
- `logs/training/`：真实2760步优化器日志、成员、训练/验收/状态回执、原环境快照。
- `logs/inference/`：原5313分数、11分片V_official分数与回执、原运行日志及颜色计数。
- `data/official1100/`：官方1100张原图、原图像级标签、COCO框标注与来源划分，逐图SHA保全。
- `data/external_research/`：历史外部分支使用的D-Fire 2000原数据包、白名单及作者资料；**不参与本最终模型训练/推理**，作为外部数据使用披露补充。
- `docs/`：环境与复现、训练和数据说明、平台成绩记录、官方新通知摘要。
- `licenses_20261014/`：保全的第三方许可及来源原文。
- `SHA256SUMS_20261017.txt`：全部文件校验表（自身摘要在包外记录，避免递归）。

## 使用

先运行 `python -B verify_package_20261017.py`，成功后按 `docs/复现与环境说明_20261017.md` 安装环境并推理。默认入口需要CUDA/BF16；只复核已有5313分数与颜色规则时可以纯CPU运行。

不包含官方测试图片、人工测试真值、账号凭据或邮件身份资料。原始训练/推理回执保留当时路径、阈值和阶段状态；本说明给出最终映射，不追改历史。包内未附缓存体，训练日志和配方可核查，不能宣称这是已验证的一键从零重训包。
''')
    write(PACKAGE / 'docs/复现与环境说明_20261017.md', '''# 复现与环境说明

日期：2026-10-17。此整合入口复用原模型字节与原前向实现；本轮验证完整5313缓存分数+真实图片颜色重算，不重新运行GPU。

推荐复现环境：Python3.11，torch2.11.0+cu128、torchvision0.26.0+cu128、transformers4.57.6、numpy2.4.4、Pillow12.2.0、opencv-python4.13.0.92、safetensors0.8.0、huggingface_hub0.36.2。原环境还安装ultralytics8.4.78与ultralytics-thop2.0.20；冻结代码保留其导入依赖，按requirements安装。

```bash
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements_20261017.txt
python -m pip check
python -B verify_package_20261017.py
```

以上命令安装依赖时需网络；权重已经随包，推理本身离线加载，无需下载模型。未提供离线wheelhouse，不把原pip freeze当作最小跨平台安装锁。

在包根，对自备图片目录运行（输出位置必须在包外且不存在）：

```bash
python -B predict_final_20261017.py --images /path/to/images --out /path/to/new_result
```

`--images`亦可接收绝对图片路径的JSON数组；名字必须唯一。默认CUDA入口逐图21视图，按8+8+5分块、384输入、BF16、eager attention；没有改变前向精度、TF32设置或添加TTA。输出最终整数JSON、分数和颜色计数CSV、运行回执。模型失败则非零退出并保留现场；不自动降batch或修改参数。

对原5313分数进行CPU重现（官方测试图片需另由主办方提供，本包不重复分发）：

```bash
python -B predict_final_20261017.py --images /path/to/official_test_images --scores logs/inference/predictions_20261014.csv --score-column old_visual_score --manifest logs/inference/test_manifest_20261014.json --out /path/to/new_cpu_replay
```

此模式**仅重算已有分数的阈值与颜色后处理，不调用模型，不冒称新的GPU推理验收**。本次5313实际重算结果与已上传JSON逐字节比较，结论见随包CPU复现回执。

原生产训练为Linux/Python3.11.17/RTX4090D；正式5313评分为Windows/Python3.11.0/RTX4060 Laptop 8GB，完整环境见原日志。不同平台、GPU、库版本存在数值差异，曾发现少量跨运行分数差异；本包不承诺任意硬件逐位一致。V_official原入口未显式记录模型前向TF32实测状态，不把环境默认值当作模型逐步实测。必要时以原平台、冻结库版本及本包原始分数日志核对。

内置两个原模型权重文件分别用于离线视觉塔构建和完整微调参数加载，均需保留。当前算法是图像分类，21视图响应不是目标检测框，不输出火焰边界。
''')
    write(PACKAGE / 'requirements_20261017.txt', '''transformers==4.57.6
numpy==2.4.4
Pillow==12.2.0
opencv-python==4.13.0.92
safetensors==0.8.0
huggingface_hub==0.36.2
ultralytics==8.4.78
ultralytics-thop==2.0.20
# Install torch==2.11.0+cu128 and torchvision==0.26.0+cu128 using the cu128 index first.
''')
    write(PACKAGE / 'docs/训练日志与算法说明_20261017.md', '''# 训练日志与算法说明

日期：2026-10-17。

## 最终模型与真实训练

视觉模型来自google/siglip2-base-patch16-384，固定revision `f775b65a79762255128c981547af89addcfe0f88`。官方1100图，864有火/236无火，1445个官方火焰框；没有外部初始化。训练最后两个视觉block和分类头，前十层冻结。固定20epochs、seed20261006、有效每更新8图、head_lr1e-3、backbone_lr1e-5、AdamW、weight_decay0.01、warmup0.05、梯度裁剪1.0、正ROI辅助损失0.25、BF16、训练双TF32关闭，最后checkpoint。

实际FINAL_VISUAL生产fit为VERIFIED：2760更新、22000图次，训练回执seconds=2364.687815822661。`logs/training/optimizer_steps.csv`为真实逐步epoch/step/images/positives/lr/loss/grad_norm/seconds记录，不是补造曲线；`train_manifest.json`记录全部1100训练成员，无留出来源，故此生产fit自评不是泛化成绩。`training_receipt.json`、`acceptance_attempt1.json`和`state.json`保留原样。

视觉权重 `model/V_official/models/FINAL_VISUAL/last.pt` SHA256 `ccfb5614a3b3629065370706f868bbc0632fdaa62f851c1a63e7561e7bb97b54`；预训练视觉塔SHA256 `fcd690bc85ff3e26308b41467de7871b8a22dc5e28ca64f67cde13bee8dea215`。

## 输入和最终决策

每图EXIF转正RGB；21视图=整图1+60%尺度2×2+30%尺度4×4。各视图等比例缩放后居中补边至384，RGB128补边，归一化(x/255-0.5)/0.5。21logit取第一最大值，以sigmoid得到图像概率。原包历史阈值为0.014730332884937525；本次最终方法显式采用0.55及整图HSV红色否决，详见开始阅读文件与源代码。

阈值和颜色后处理是在已有榜单反馈后进行的有限探索，属于后验选择；不能称为正式测试前已经冻结的最优方案。统一规则应用于所有图片，没有按文件名、单图视觉判断或测试真值回改答案。原始标签文件未改。

## 评分口径

V_official来源隔离内部验证F1约0.923257，官方最终平台显示F1为0.6711，两者数据和校准口径不同。训练数据被反复研究，内部结果不是独立盲测。没有正式测试真值，因此不填造Recall、Precision、TP/FP/FN/TN或成绩区间。

`logs/inference/predictions_20261014.csv`为原正式5313评分，其中old_visual_score列为本模型原分数；原CSV其他分支列仅是当时C1共同推理的历史字段，最终算法不使用它们。每片V_official CSV与回执保留，颜色日志只读取1199张T055正预测，最终统一否决106张得到1093正/4220负。106不是106个已知误报。
''')
    write(PACKAGE / 'docs/训练数据与外部数据使用及来源说明_20261017.md', '''# 训练数据与外部数据使用及来源说明

日期：2026-10-17。本文件明确区分最终模型输入与此前研究使用，原作者/官方标签未被AI观察替换。

| 数据/模型 | 用途 | 本最终0.6711算法是否使用 |
|---|---|---|
| 比赛官方训练1100图，864正/236负，1445框 | V_official监督训练与来源隔离内部验证；最终1100全量拟合 | 是 |
| google/siglip2-base-patch16-384预训练视觉塔，固定revision | 通用预训练初始化，不是本队另收集训练图片 | 是 |
| D-Fire作者train中2000图，1000火焰/500纯烟/500背景 | 历史V_external初始化，以及曾提交的V_external/C1/AND等候选 | **否；历史使用如实披露** |
| D-Fire作者test的300图补充确认 | 历史外部分支补充验证，不用于梯度训练或最终阈值 | 否 |
| 官方测试5313图 | 只用于自动推理/统一后处理及平台打榜，没有梯度训练或官方人工真值 | 推理输入，原图片不随包重复分发 |

## 官方训练数据

由比赛主办方提供。`data/official1100/images/`为显式冻结清单对应的1100张原图，复制时每张SHA匹配历史prepared；`train_image.json`、`train_coco.json`为原图像级/框标签，`official1100_grouped_folds.csv`为来源划分，均原字节保留。`image_sha256_20261017.json`为本次原件与副本校验索引。官方图片仅提供组委会比赛复核，不作重新授权公开分发。

## D-Fire外部研究披露

数据源：作者D-FireDataset仓库，https://github.com/gaia-solutions-on-demand/DFireDataset 。本地目录由用户确认来自作者原始下载、划分与标签未改。实际训练白名单只选作者train，每重复组件一代表，经过跨官方/既有外部SHA与pHash近重复疑点隔离及语义审核。2000成员与原标签封存；不能因此声称已穷尽全部近重复。

权威类映射0=smoke、1=fire；有class1才为图像有火。847张选中火焰图同时有烟框，原烟框仍保留，class0不作正ROI。500纯烟与500背景均作图像负类。白名单SHA256 `3190f0c89f4e1722fda716d1bff08673a6612cc197b3d202e4e3385497740249`；原数据包SHA256 `b6a1fa2b8c30a0811ce5ec7d5c6924e482008d49187daecee461b9f279fffb3a`。

`data/external_research/external2000_data_20261007.tar`及白名单、发布回执、作者资料为历史外部训练使用补充。该包内4000个图/标签成员本轮逐件对照白名单SHA核验，不需要联网重新下载。最终V_official初始权重和训练成员不引用此包；不要把外部分支的4673f828…权重误作最终ccfb5614…权重。

作者仓库提供CC0文本，但作者声明不拥有所收集图片的版权；本队不据此宣称所有图片权利完全解决。保留作者README、LICENSE和来源记录，遵循比赛复核用途。

引用：Pedro Vinícius Almeida Borges de Venâncio, Adriano Chaves Lisboa, Adriano Vilela Barbosa, “An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices.” Neural Computing and Applications, 2022. DOI:10.1007/s00521-022-07467-z。

预训练模型出处：https://huggingface.co/google/siglip2-base-patch16-384 ，模型卡Apache-2.0，固定revision见模型说明，许可原文随包。SigLIP2论文Tschannen等，arXiv:2502.14786；SigLIP论文Zhai等，arXiv:2303.15343。更多第三方许可见licenses_20261014目录。
''')
    write(PACKAGE / 'docs/平台成绩与最终文件对应_20261017.md', '''# 平台成绩与最终文件对应

日期：2026-10-17。依据用户提供的九条成功提交记录截图；保留四位显示值，不声称取得官方真值或独立后台核验。

| 时间 | 提交文件 | 平台显示F1 |
|---|---|---:|
| 10-15 00:28:15 | 01_C1_20261014.json | 0.5239 |
| 10-15 11:21:34 | 03_V_official_20261014.json | 0.5816 |
| 10-15 21:21:11 | 02_V_external_20261014.json | 0.5204 |
| 10-16 10:27:22 | 07_V_AND_20261014.json | 0.5973 |
| 10-16 13:44:03 | n3_threshold_0.36_20261016.json | 0.4326 |
| 10-16 18:45:52 | F_official_20261016.json | 0.6345 |
| 10-17 00:08:11 | V_official_T040_20261016.json | 0.6376 |
| 10-17 00:16:35 | V_official_T055_20261016.json | 0.6455 |
| 10-17 15:59:53 | FINAL_T055_WHOLE_RED_20261017.json（截图名截断，以本地已交文件对应） | **0.6711** |

最终最高较原T055提高0.0256，即2.56个百分点。最终映射是V_official权重+0.55+原整图零红否决，不是C1/V_external/F_official或后来的局部窗口方案。最终JSON共5313整数0/1，1093正/4220负，SHA256见开始阅读文件。截图未显示Recall/Precision/最终名次，不编造这些指标。

原先的0.6733是条件假设计算而非官方成绩，最终应使用实际显示0.6711。
''')
    write(PACKAGE / 'docs/组委会最新材料通知摘要_20261017.md', '''# 组委会最新材料通知摘要

日期：2026-10-17。来源：用户本轮提供的群公告截图；此前细则与平台说明中收件邮箱为rgznjs@hdu.edu.cn。

1. 模型网盘链接提交截止：10月20日24点。
2. 内容包括模型权重、训练日志、推理日志、训练数据集以及外部数据使用情况及来源说明等。
3. 邮件需包含参赛赛题、参赛学校、队伍名称、队长姓名和队长联系方式。
4. 打榜结束后组委会组织专家复测；收到复测电话的同学需配合算法复现。

本包提供所需技术材料与最高结果对应关系；身份与联系方式放在用户本地邮件草稿，未写入技术包。本轮没有发送邮件、创建网盘分享或操作比赛平台。用户上传网盘后须补真实链接和提取码，并保留邮件已发送及网盘可访问记录。
''')


def main():
    if WORK.exists() or LOCAL.exists():
        raise FileExistsError('Preserve existing release/local folder; use a new reviewed attempt')
    PACKAGE.mkdir(parents=True)
    LOCAL.mkdir()
    if sha(FINAL) != FINAL_SHA:
        raise ValueError('Wrong winning result')
    labels = read(FINAL)
    if len(labels) != 5313 or sum(labels.values()) != 1093 or any(type(v) is not int or v not in (0, 1) for v in labels.values()):
        raise ValueError('Wrong result structure')
    model_manifest = read(BASE / 'pack_manifest_20261007.json')
    for relative, item in model_manifest['members'].items():
        copy(BASE / relative, 'model/V_official/' + relative, item['sha256'])
    copy(BASE / 'pack_manifest_20261007.json', 'model/V_official/pack_manifest_20261007.json')
    print('MODEL_25_MEMBERS_VERIFIED', flush=True)
    for name in ('predict_final_20261017.py', 'verify_package_20261017.py'):
        copy(Path(__file__).parent / name, name)
    copy(PROJECT / 'scripts/visual_threshold_inference_20261016/predict_20261016.py', 'code/visual_threshold_inference_20261016/predict_20261016.py')
    for name in ('__init__.py', '__main__.py', 'run.py', 'test_rule.py'):
        copy(PROJECT / 'scripts/red_pixel_veto_20261017' / name, 'code/red_pixel_veto_20261017/' + name)
    for relative in ('configs/red_pixel_veto_20261017/protocol_20261017.json',
                     'configs/visual_threshold_candidates_20261016/protocol_20261016.json',
                     'configs/f1_candidate_delivery_20261007/protocol.json',
                     'configs/local_visual_adaptation_20261006/protocol.json'):
        copy(PROJECT / relative, relative)
    copy(FINAL, 'results/FINAL_T055_WHOLE_RED_20261017.json', FINAL_SHA)
    copy(PROJECT / 'train/train_image.json', 'data/official1100/train_image.json')
    copy(PROJECT / 'train/train_coco.json', 'data/official1100/train_coco.json')
    copy(PROJECT / 'data/n3_20260820/official1100_grouped_folds.csv', 'data/official1100/official1100_grouped_folds.csv')
    prepared = read(PRODUCTION / 'attempt1/prepared/data_manifest.json')
    if len(prepared['records']) != 1100 or sum(r['label'] for r in prepared['records']) != 864:
        raise ValueError('Official training membership changed')
    image_index = []
    for row in prepared['records']:
        target = copy(PROJECT / 'train/images' / row['file_name'], 'data/official1100/images/' + row['file_name'], row['sha256'])
        image_index.append({'file_name': row['file_name'], 'bytes': target.stat().st_size,
                            'sha256': row['sha256'], 'label': row['label'], 'source_family': row['source_family']})
    write(PACKAGE / 'data/official1100/image_sha256_20261017.json', {'count': 1100, 'records': image_index})
    print('OFFICIAL_1100_COPIED_AND_HASH_VERIFIED', flush=True)
    allowlist = read(EXTERNAL / 'training_allowlist_20261007.json')
    external_closure = check_external_tar(EXTERNAL / 'external2000_data_20261007.tar', allowlist)
    write(WORK / 'external_tar_closure_20261017.json', external_closure)
    for name in ('external2000_data_20261007.tar', 'training_allowlist_20261007.json',
                 'training_allowlist_20261007.csv', 'release_receipt_20261007.json'):
        receipt = read(EXTERNAL / 'release_receipt_20261007.json')
        copy(EXTERNAL / name, 'data/external_research/' + name, receipt['artifacts'].get(name))
    for name in ('author_source_receipt_20261007.json', 'README_source_20261007.md', 'LICENSE_source_20261007.txt'):
        copy(EXTERNAL / 'sources' / name, 'data/external_research/sources/' + name)
    print('EXTERNAL_4000_DATA_MEMBERS_VERIFIED', flush=True)
    for name in ('optimizer_steps.csv', 'training_receipt.json', 'train_manifest.json', 'state.json',
                 'acceptance_attempt1.json', 'audit_scores.json', 'cache_reuse_receipt_20261007.json'):
        copy(PRODUCTION / 'fits/FINAL_VISUAL' / name, 'logs/training/' + name)
    for name in ('pip_freeze_20261007.txt', 'detection_env_check_20261007.json'):
        copy(PRODUCTION / 'env_check' / name, 'logs/training/environment/' + name)
    for name in ('fits_runner_20261007_r4.log', 'accept_run_r5.log'):
        copy(PRODUCTION / name, 'logs/training/' + name)
    copy(PRODUCTION / 'attempt1/prepared/data_manifest.json', 'logs/training/data_manifest.json')
    copy(PRODUCTION / 'attempt1/calibration/calibration_20261007.json', 'logs/training/original_calibration_20261007.json')
    for name in ('predictions_20261014.csv', 'merged_run_receipt_20261014.json'):
        copy(B / 'final' / name, 'logs/inference/' + name)
    copy(Path('F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json'), 'logs/inference/test_manifest_20261014.json',
         '733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7')
    for name in ('run11_console_20261014.log', 'run11_resume1_console_20261014.log'):
        copy(B / name, 'logs/inference/' + name)
    for name in ('environment_20261014.json', 'run_manifest_20261014.json', 'progress_20261014.jsonl'):
        copy(B / 'run11_resume1' / name, 'logs/inference/original_run/' + name)
    for number in range(11):
        folder = B / 'run11_resume1/chunks' / f'shard_{number:02d}'
        for name in ('chunk_state.json', 'shard_receipt_20261014.json', 'c1_run.log'):
            copy(folder / name, f'logs/inference/shard_{number:02d}/' + name)
        for name in ('detailed_scores.csv', 'members_receipt.json', 'run_receipt.json', 'submission.json'):
            copy(folder / 'c1/branch_V_official' / name, f'logs/inference/shard_{number:02d}/V_official/' + name)
    for name in ('positive_pixels_20261017.csv', 'removed_images_20261017.csv', 'removed_images_20261017.json', 'execution_receipt_20261017.json'):
        copy(COLOR / name, 'logs/inference/whole_red/' + name)
    copy_small_directory(PREVIOUS_RELEASE / 'licenses_20261014', 'licenses_20261014')
    documents()
    print('LOGS_DOCS_AND_LICENSES_READY', flush=True)
    # Preserve supplied notices and identity outside the anonymous technical archive.
    for original, output in (
        ('codex-clipboard-dd91fe54-35bd-4ec4-8d7a-74a0398d1d82.png', '最终平台成绩截图_20261017.png'),
        ('codex-clipboard-83f3f2d4-ea29-48d8-b812-4bb0b25ab524.png', '组委会材料通知_20261017.png')):
        with (TEMP / original).open('rb') as incoming, (LOCAL / output).open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing)
    write(WORK / 'copy_manifest_20261017.json', {'files': COPIES, 'original_assets_modified': False})
    write(WORK / 'build_checkpoint_20261017.json', {'status': 'STAGED_AWAITING_CPU_REPLAY_AND_ARCHIVE', 'package': str(PACKAGE),
                                                  'created_at_utc': datetime.now(timezone.utc).isoformat()})
    print(str(PACKAGE), flush=True)


if __name__ == '__main__':
    main()
