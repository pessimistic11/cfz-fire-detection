"""Read sealed F0 outputs; write isolated, diagnostic-only threshold transfer evidence.

No training, model loading, input edits, or production threshold export.
"""
import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


SOURCE = Path('F:/AI/fire_project/runs/fixed_fusion_20261007/attempt1')
PROJECT = Path(__file__).resolve().parents[2]
CODE_PACKAGE = Path('F:/AI/fire_project/dist/local_visual_adaptation_rev2_20261007_r2/code_20261007.tar')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('fold', 'true_label', 'pred', 'outer', 'inner', 'n3_pred'):
            if key in row:
                row[key] = int(row[key])
        for key in ('score', 'yn_score', 's16_score', 'threshold'):
            if key in row:
                row[key] = float(row[key])
                assert math.isfinite(row[key])
        assert row['true_label'] in (0, 1)
        assert row['score'] == (row['yn_score'] + row['s16_score']) / 2
    return rows


def metrics(rows, threshold=None):
    labels = np.array([row['true_label'] for row in rows])
    scores = np.array([row['score'] for row in rows])
    predictions = np.array([row['pred'] for row in rows]) if threshold is None else scores >= threshold
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    two_classes = len(set(labels.tolist())) == 2
    return dict(n=len(rows), positives=int(labels.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                f1=2 * tp / (2 * tp + fp + fn) if labels.sum() else None,
                recall=tp / (tp + fn) if tp + fn else None,
                specificity=tn / (tn + fp) if tn + fp else None,
                roc_auc=float(roc_auc_score(labels, scores)) if two_classes else None,
                pr_auc=float(average_precision_score(labels, scores)) if two_classes else None,
                positive_fraction=float(labels.mean()), predicted_positive_fraction=float(predictions.mean()))


def scan(rows):
    """Independent brute-force scan: score >= t, exact rational ties and plateau widths."""
    values = sorted({row['score'] for row in rows})
    assert values and all(0 <= value <= 1 for value in values)
    choices = [(values[0] / 2, values[0])]
    for low, high in zip(values, values[1:]):
        threshold = (low + high) / 2
        choices.append((high if threshold <= low else threshold, high - low))
    last = (values[-1] + 1) / 2
    choices.append((math.nextafter(values[-1], math.inf) if last <= values[-1] else last, 1 - values[-1]))
    positives = sum(row['true_label'] for row in rows)
    scores = np.array([row['score'] for row in rows], dtype=np.float64)
    labels = np.array([row['true_label'] for row in rows], dtype=np.int64)
    best = None
    for threshold, width in choices:
        predicted = scores >= threshold
        tp = int(np.count_nonzero((labels == 1) & predicted))
        fp = int(np.count_nonzero((labels == 0) & predicted))
        fn = positives - tp
        key = (Fraction(2 * tp, max(1, 2 * tp + fp + fn)), Fraction(tp, max(1, positives)), width, -threshold)
        if best is None or key > best[0]:
            best = key, threshold, width
    return dict(diagnostic_only=True, threshold=best[1], plateau_width=best[2], metrics=metrics(rows, best[1]))


def score_summary(rows):
    result = {}
    for label in (0, 1):
        values = np.array([row['score'] for row in rows if row['true_label'] == label])
        result[str(label)] = None if len(values) == 0 else dict(
            n=len(values), mean=float(values.mean()),
            quantiles=[float(value) for value in np.quantile(values, [0, .1, .25, .5, .75, .9, 1])])
    return result


def moves(rows, threshold):
    result = dict(fp_fixed=0, fp_added=0, fn_fixed=0, fn_added=0)
    for row in rows:
        new = int(row['score'] >= threshold)
        if new == row['pred']:
            continue
        if row['true_label'] == 0:
            result['fp_fixed' if new == 0 else 'fp_added'] += 1
        else:
            result['fn_fixed' if new == 1 else 'fn_added'] += 1
    return result


def write_json(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def run(out, report_path):
    out, report_path = Path(out), Path(report_path)
    if out.exists() or report_path.exists():
        raise FileExistsError('Preserve earlier diagnostic attempts and reports')
    out.mkdir(parents=True)
    manifest = json.loads((SOURCE / 'evaluation/manifest.json').read_text(encoding='utf-8'))
    paths = [SOURCE / name for name in manifest] + [SOURCE / 'acceptance.json', SOURCE / 'evaluation/verdict.json',
            CODE_PACKAGE, PROJECT / 'scripts/local_visual_adaptation_20261006/data.py',
            PROJECT / 'scripts/local_visual_adaptation_rev2_20261007/engineering.py',
            PROJECT / 'scripts/local_visual_adaptation_rev2_20261007/evaluate.py',
            PROJECT / 'scripts/local_visual_adaptation_rev2_20261007/acceptance.py']
    initial = {str(path): sha(path) for path in paths}
    for name, expected in manifest.items():
        assert initial[str(SOURCE / name)] == expected, 'Input does not match the sealed evaluation manifest'
    acceptance = json.loads((SOURCE / 'acceptance.json').read_text(encoding='utf-8'))
    assert acceptance['pass'] is True
    official = json.loads((SOURCE / 'evaluation/report.json').read_text(encoding='utf-8'))
    outer = load_rows(SOURCE / 'evaluation/outer_predictions.csv')
    inner = load_rows(SOURCE / 'evaluation/inner_scores.csv')
    migration = load_rows(SOURCE / 'evaluation/error_migration.csv')
    assert len(outer) == 1100 and len({row['file_name'] for row in outer}) == 1100
    assert len(inner) == 4400
    assert all(row['pred'] == int(row['score'] >= row['threshold']) for row in outer)
    overall = metrics(outer)
    for key in ('tp', 'fp', 'fn', 'tn', 'f1', 'recall', 'roc_auc', 'pr_auc'):
        assert abs(overall[key] - official['overall'][key]) <= 1e-12
    pooled = scan(outer)
    assert abs(pooled['metrics']['f1'] - .9085841694537347) <= 1e-12
    sources = []
    for fold in range(5):
        test = [row for row in outer if row['fold'] == fold]
        train_oof = [row for row in inner if row['outer'] == fold]
        assert len(train_oof) == 1100 - len(test)
        assert len({row['file_name'] for row in train_oof}) == len(train_oof)
        assert all(row['fold'] != fold and row['inner'] == row['fold'] for row in train_oof)
        selection = scan(train_oof)
        stored = json.loads((SOURCE / f'selection/outer{fold}.json').read_text(encoding='utf-8'))['arms']['F0']
        assert selection['threshold'] == stored['threshold']
        assert all(row['threshold'] == stored['threshold'] for row in test)
        row = dict(fold=fold, family=test[0]['source_family'], formal=metrics(test),
                   inner_pool=selection, inner_scores=score_summary(train_oof), outer_scores=score_summary(test),
                   pooled_oracle_applied=metrics(test, pooled['threshold']),
                   pooled_oracle_moves=moves(test, pooled['threshold']),
                   source_oracle=scan(test) if fold != 0 else None,
                   all_positive_diagnostic=metrics(test, 0))
        for key in ('tp', 'fp', 'fn', 'tn'):
            assert row['formal'][key] == official['per_source'][str(fold)][key]
        row['migration_vs_n3'] = {kind: sum(item['migration_vs_n3'] == kind for item in migration if item['fold'] == fold)
                                  for kind in ('FP_to_TN', 'TN_to_FP', 'FN_to_TP', 'TP_to_FN', 'unchanged')}
        row['rank_comparison'] = {'F0': row['formal']['roc_auc'],
                                  'YN': official['controls']['YN']['per_source'][str(fold)]['roc_auc'],
                                  'S16': official['controls']['S16']['per_source'][str(fold)]['roc_auc']}
        sources.append(row)
    for path in paths:
        assert sha(path) == initial[str(path)], 'Concurrent sealed input change: stop'
    result = dict(schema='diagnostic_only_20261007', model_status='KEEP_N3_UNCHANGED',
                  gpu_used=False, training_started=False, official_test_used=False,
                  formal=overall, pooled_label_oracle=pooled, sources=sources,
                  interpretation_limits=['Oracle thresholds use evaluation labels: never deploy or promote.',
                                         'Selection, source class priors and visual ranking differ; this is not a causal ablation.',
                                         'Outer2 pilot cannot demonstrate successful transfer to source4.',
                                         'No frozen protocol, package, training code, status or index modified.'],
                  input_sha256=initial, analysis_sha256=sha(Path(__file__)))
    write_json(out / 'diagnostic_20261007.json', result)
    case_path = out / 'oracle_error_changes_DIAGNOSTIC_ONLY_20261007.csv'
    changes = []
    for row in outer:
        prediction = int(row['score'] >= pooled['threshold'])
        if prediction != row['pred']:
            changes.append(dict(file_name=row['file_name'], fold=row['fold'], official_label=row['true_label'],
                                score=row['score'], nested_pred=row['pred'], diagnostic_oracle_pred=prediction,
                                status='DIAGNOSTIC_ONLY_NO_DEPLOY'))
    with case_path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_name', 'fold', 'official_label', 'score', 'nested_pred',
                                                   'diagnostic_oracle_pred', 'status'])
        writer.writeheader()
        writer.writerows(changes)
    doc = build_report(result, out)
    with report_path.open('x', encoding='utf-8') as handle:
        handle.write(doc)
    write_json(out / 'receipt_20261007.json', dict(pass_value=True, protected_inputs_unchanged=True,
               hashes={str(path): sha(path) for path in [Path(__file__), out / 'diagnostic_20261007.json', case_path, report_path]},
               input_sha256=initial))
    print(json.dumps({'formal_f1': overall['f1'], 'diagnostic_oracle_f1': pooled['metrics']['f1'],
                      'source_metrics': [{k: item[k] for k in ('fold', 'formal', 'pooled_oracle_moves', 'rank_comparison')}
                                         for item in sources], 'report': str(report_path)}, ensure_ascii=True))


def build_report(result, out):
    sources, pooled = result['sources'], result['pooled_label_oracle']
    lines = ['# 交接只读复审与P0阈值迁移诊断', '', '日期：2026-10-07。独立辅助工作，不修改正在执行的协议、代码、上传包、状态或索引。', '',
             '本报告先核对最新交接，再对已封存P0评分做纯CPU诊断；GPU使用0，新增训练0。N3默认与KEEP_N3裁决保持不变。', '',
             '## 1. 给执行agent的三条补充提醒', '',
             '最新执行入口为[rev2云端开工交接](../../guides/rev2云端开工交接_20261007.md)；原[阶段交接](../../guides/综合推进阶段交接_20261007.md)描述的是接手前状态。P0已独立验收关闭，rev2本地工程attempt4与_r2包已完成，不应从旧交接再跑阶段A/B。', '',
             '只读核对_r2/code_20261007.tar内RUNBOOK及requirements，发现三项执行衔接需要明确；不要求改训练参数、重跑本地工程或覆盖旧包：', '',
             '1. **统一prepared目录。** RUNBOOK第4节的`python -m scripts.local_visual_adaptation_20261006.data`没有CLI入口，不会生成清单。engineering实际生成`<engineering_attempt>/prepared/data_manifest.json`，随后cache/seal/train示例却使用`$RUNS/prepared`。最小衔接办法是在engineering通过后将后续prepared统一指向其实际目录，并先断言清单存在、哈希与receipt绑定相符。不要独立生成另一份路径不同的prepared后直接复用同一工程receipt。', '',
             '2. **明确YN评分与评估地点。** 最新交接说YN评分留在本地，但RUNBOOK的pilot evaluate/acceptance要求`--yn`。若云端评估，需补传已封存CSV/meta小包并先在本地核验实际Dij/Eo三seed依赖，用独立收据绑定所传评分哈希；若本地评估，须先解决Linux prepared绝对依赖路径的恢复核验，不能直接把下载的Linux清单当作可在Windows验收的清单。CSV/meta自洽不足以单独证明底层模型排除成员正确。此项应在正式pilot完成前明确，不需要改变训练协议。', '',
             '3. **区分Windows环境快照与Linux安装清单。** 包内`requirements_frozen_20261007.txt`是本地全环境快照，实际包含`pywin32==312`、`pywin32-ctypes==0.2.3`、`win32_setctime==1.2.0`和大量无关SDK；不能直接照搬为Linux安装入口。保留原freeze作为证据，另明确只含实际运行/评估所需依赖的Linux安装清单及CUDA wheel源，并保持已冻结数值库与模型版本。包内原`configs/.../requirements.txt`只有核心依赖，也须核对是否覆盖正式评估与测试所需库。此项需在付费环境安装前核对；不以静默升级、换精度或换模型解决安装问题。', '',
             '除以上衔接问题，缓存梯度路径、容差、先导门、实际计费和恢复条件已有覆盖。本报告没有联系执行agent，也没有写入其文件。', '',
             '## 2. 正式结果与事后诊断的差异', '',
             '读取[已验收P0事实报告](P0固定融合独立验收事实报告_20261007.md)所指封存评分，核对evaluation manifest逐文件哈希、独立验收pass及输入在分析前后未变。独立穷举每个无样本分数区间，精确F1→Recall→平台宽度→低阈值平局规则，复现5个内层选择阈值和正式1100张混淆矩阵。', '',
             '| 口径 | TP | FP | FN | TN | F1 | Recall |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, item in [('正式nested，内层选阈值', result['formal']), ('同一外层分数，事后使用全部标签选阈值', pooled['metrics'])]:
        lines.append(f"| {name} | {item['tp']} | {item['fp']} | {item['fn']} | {item['tn']} | {item['f1']:.9f} | {item['recall']:.9f} |")
    lines += ['', f"事后全局阈值代表值为{pooled['threshold']:.12f}，正式5个阈值介于{min(s['inner_pool']['threshold'] for s in sources):.6f}与{max(s['inner_pool']['threshold'] for s in sources):.6f}。两种口径使用同一组1100个外层分数；差值来自决策阈值，未更换权重或新增推理。这个分解说明阈值迁移影响很大，但**不能把事后阈值带回正式验证或生产**。它不是候选成绩、可承诺收益或修复方案。", '',
              '## 3. 来源分解', '', '| 来源fold | 图数/正类 | 内层池正类占比 | 内层阈值 | 外层F1 | 外层Recall | 外层AUC | FP/FN |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for item in sources:
        m = item['formal']
        f1 = '不适用' if m['f1'] is None else f"{m['f1']:.6f}"
        recall = '不适用' if m['recall'] is None else f"{m['recall']:.6f}"
        auc = '不适用' if m['roc_auc'] is None else f"{m['roc_auc']:.6f}"
        lines.append(f"| {item['fold']} | {m['n']}/{m['positives']} | {item['inner_pool']['metrics']['positive_fraction']:.2%} | {item['inner_pool']['threshold']:.6f} | {f1} | {recall} | {auc} | {m['fp']}/{m['fn']} |")
    lines += ['', 'fold0全负类，F1/Recall/AUC不适用，正式FP0/TN8、Specificity1。来源编号与封存CSV一致，完整来源族字符串见诊断JSON。', '',
              '| 来源fold | 改用事后全局阈值：修复FP | 新增FP | 修复FN | 新增FN |', '|---|---:|---:|---:|---:|']
    for item in sources:
        m = item['pooled_oracle_moves']
        lines.append(f"| {item['fold']} | {m['fp_fixed']} | {m['fp_added']} | {m['fn_fixed']} | {m['fn_added']} |")
    lines += ['', '上表只用于解释已观察误差，不导出可部署阈值，也不建议按来源挑选决策规则。', '',
              '## 4. 对后续实验意味着什么', '',
              '- **阈值迁移确实是问题之一。** fold2内层池的类别组成与留出来源不同，选中的阈值较低；fold4阈值较高，漏报集中。类别比例、模型训练成员和图像域同时变化，不能仅据此把全部损失归因于类别先验或证明某个校正方法有效。', '',
              '- **fold4也存在排序弱点。** 其融合ROC-AUC约0.643，而fold2约0.928。AUC不依赖选中的决策阈值，说明fold4不能只靠“找一个更好阈值”来证明可靠泛化。全判正策略在高正类比例来源上可能有高F1，须与视觉区分能力分开解释。', '',
              '- **outer2先导只筛选该来源的改进信号。** 即使通过，也不能证明最集中的fold4漏报已经解决。保留原先导门不变；完整矩阵结束后，用既定逐来源指标、阈值、错误迁移同时检查排序与校准，避免只看总体F1或loss。', '',
              '- **互补性尚存在，但没有形成达标候选。** 与同协议YN比，融合的fold2排序改善，fold4没有同样改善；与N3比正式净FP变化0、净FN增加13。P0失败限定于本配置，不据此改变当前微调主候选、搜索融合权重或否定整个融合方向。', '',
              '- **部署阈值迁移仍需最终交付验收。** 达标后按冻结协议做生产阈值与全量拟合，并核验真实单张/批量/重载/离线JSON；不把生产自评当新泛化分数。这是原计划已有要求，本次不提前训练生产模型。', '',
              '## 5. 独立产物和复现', '',
              f"诊断JSON、事后阈值改变判定的逐图CSV、源码/输入/输出SHA收据在`{out.as_posix()}`。所有oracle字段标记DIAGNOSTIC_ONLY，不供训练或正式推理读取。", '',
              '复现入口：[独立CPU诊断脚本](../../../../scripts/fusion_transfer_diagnostic_20261007/analyze.py)。使用冻结CPU环境，指定一个不存在的新out目录及新报告路径；脚本拒绝覆盖旧文件。分析未读取图片、凭据或受保护目录，未改P0封存和rev2上传件。', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--report-path', required=True)
    args = parser.parse_args()
    run(args.out, args.report_path)
