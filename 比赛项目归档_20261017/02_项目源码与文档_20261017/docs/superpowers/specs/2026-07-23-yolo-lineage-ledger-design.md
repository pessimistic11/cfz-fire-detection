# YOLO 候选 Lineage 全量深审设计 Spec

> 日期：2026-07-23  
> 任务入口：`docs/coordination/项目当前状态.md` “下一步执行顺序”第 1 项
> 上游裁决：`docs/coordination/reports/yolo/yolo_09745_forensic_audit_20260723.md`
> 状态：设计定稿；等待实施计划与 TDD 实现  
> 用户授权：按任务书自主、高质量推进，不再为常规实现选择打断

## 1. 目标

建立一个**可重复运行、只读历史资产、证据与裁决分离**的 YOLO lineage 审计包，对所有保留的 YOLO 单模型、复合候选和 YOLO–Qwen 两阶段原型回答以下问题：

1. 权重、`args.yaml`、`results.csv`、`data.yaml`、`split_summary.json` 是否存在，当前 SHA-256 是什么，是否与已登记指纹一致；
2. 实际训练 seed、基础模型声明、训练参数和训练数据路径是什么；
3. 每个训练数据集的逐图 SHA-256 成员集是什么；
4. 训练成员与固定官方 220 dev、Indoor holdout、允许使用的 D-Fire 控制源分别有多少 exact-SHA 交集；
5. 阈值、融合权重、触发规则、切片规则和两阶段 verifier 配置从何而来，是否读取过工程 dev 标签；
6. 候选属于 `eligible_engineering_dev / dev_contaminated / independent_eval_only / provenance_unknown` 中哪一类，允许用于哪些后续动作；
7. 是否存在配置引用但资产缺失的 dangling reference，或 F 盘存在但配置未登记的 orphan weight；
8. 发现的每一项是否都进入了最终台账，没有静默遗漏。

历史 F1 只作为附属事实展示，**永不参与 lineage 资格裁决**。

## 2. 范围

### 2.1 范围内

1. `configs/MODEL_FLEET.yaml` 中全部 `framework: ultralytics_yolo` 模型；
2. 精确输入 `configs/candidates_val.yaml`、现存的 `configs/candidates_cloud_retrain_2sub_20260722.yaml`、`configs/candidates_local_retrain_2sub_20260723.yaml`、`configs/candidates_ultralytics84104_retrain_2sub_20260723.yaml`；若未来存在 `configs/candidates_official.yaml`，须先显式加入 policy 才读取，不因宽泛 glob 自动纳入；
3. `configs/frozen_candidates/*.yaml` 中的 YOLO 冻结快照；纯 Qwen 快照只进入范围排除清单；
4. 精确 glob `configs/prototypes/two_stage_*.yaml` 中的 YOLO–Qwen 两阶段原型；当前预期只命中 `two_stage_yolo_vlm_v1.yaml`，不得匹配同目录的 `qwen2vl_qlora_*.yaml`；
5. `F:/AI/fire_project/runs/**/weights/best.pt` 中未被上述配置引用的权重；
6. 上述模型由 `args.yaml.data` 实际指向的训练数据集；
7. 固定官方 220 dev 的图片字节与文件名，仅用于训练成员 exact-SHA 交集；
8. 仅由 policy 明确配置、且可在不接触禁止池的前提下安全读取的 D-Fire 控制源。

### 2.2 范围外

1. 纯 Qwen / LoRA / 四象限候选的完整权重 lineage；它们进入“范围排除清单”，留给后续 VLM 专项台账；
2. `last.pt`、`epoch*.pt`、ONNX、TensorRT、TorchScript 等非 `best.pt` 孤儿扫描；若声明配置显式引用它们，则仍对声明路径执行 raw/resolved 安全检查、存在性检查和流式 SHA-256：存在时建立正常 `model_asset`，不存在时引用项记 `terminal_disposition=reference_dangling`，依赖候选降为 `provenance_unknown`；
3. 任何 blind、lockbox、stress-blind、OpenFire 目录、图片、标签、索引或运行产物的读取；
4. 任何训练、推理、阈值搜索、融合搜索或候选晋升；
5. 对 `best.pt` 做 PyTorch 反序列化或模型结构加载；审计只做字节哈希，避免不可信 pickle 执行面；
6. 修改历史权重、`scripts/yolo_repro_db.py::EXPECTED_SHA`、`configs/candidates_val.yaml` 或冻结候选；
7. 自动提交、推送、清理脏工作区或批量暂存。

### 2.3 两阶段边界

YOLO proposal 权重执行完整 lineage 深审。Qwen verifier 仅记录：

- 基础模型 ID；
- adapter 声明；
- prompt ID；
- `max_pixels`；
- crop / aggregation 规则；
- 两阶段配置文件 SHA-256；
- `cross_ledger_audit_pending=true`。

不得加载 Qwen 基础权重或 adapter；不得把两阶段的“配置级已审”误写成“Qwen 权重 lineage 已审”。

## 3. 核心原则

### 3.1 事实与策略分离

- **事实层**只从磁盘和配置采集：文件存在性、SHA、YAML 字段、数据成员、交集、引用关系；
- **策略层**只定义 A–F 分层、来源门禁、选择来源和资格规则；
- 策略不能覆盖事实；出现冲突时保留双方并将候选降为 `provenance_unknown`。

### 3.2 模型资产与候选配置分离

一个权重资产可以被多个候选引用；一个候选可以引用多个权重。必须分别建模：

- `model_asset`：训练权重及其训练 lineage；
- `candidate_config`：阈值、融合、触发、切片或两阶段规则；
- `registry_reference`：哪个 YAML 以什么别名引用了它们。

因此，固定 880/220 训练的模型可以是 `eligible_engineering_dev`，而使用 dev 调出的阈值配置可同时是 `independent_eval_only`。

### 3.3 内容身份优先

- 权重身份以 SHA-256 为核心，但不同 run 即使权重 SHA 相同也不自动合并候选身份；
- 图片身份为 `(dataset_id, relative_path)`，SHA-256 是内容属性；
- 文件名或 stem 只作诊断，绝不作为泄漏裁决依据；
- 同一路径不同写法通过统一路径身份层聚合 owner，不产生重复资产行。

### 3.4 缺证据即失败关闭

- 单候选缺权重、args、data、训练成员、来源或规则来源时仍进入台账，但资格为 `provenance_unknown`；
- 尚未构建的参考池写 `not_available`，绝不写数值 0；
- 发现禁止路径、越界读取、输出 schema 不完整或发现集合不守恒时，整次审计失败。

## 4. 五层架构

### 4.1 Layer A — Discovery

输入：

- `configs/MODEL_FLEET.yaml`；
- policy 精确枚举的 4 份现存 `configs/candidates_*.yaml` 输入；
- `configs/frozen_candidates/*.yaml`（实际命中清单冻结入 inputs）；
- `configs/prototypes/two_stage_*.yaml`（当前预期只命中 `two_stage_yolo_vlm_v1.yaml`）；
- orphan scan：`F:/AI/fire_project/runs/**/weights/best.pt`。

输出：

- 每个输入文件的路径、大小、mtime、SHA-256；
- 每个声明引用及其 owner；
- orphan glob 的完整命中清单；
- scope-excluded pure-Qwen 记录；
- discovery error（权限、长路径、reparse 跳过等）；
- `discovery_fingerprint`。

扫描不跟随 symlink/junction/reparse directory。遇到无法读取的子树必须记录 error，不能静默跳过。

### 4.2 Layer B — Assets

对每个声明或扫描到的模型资产：

- 规范化路径并保存 `raw_path` 与 `resolved_path`；
- 对 `best.pt`、`args.yaml`、`results.csv` 分别计算 SHA-256；
- `EXPECTED_SHA` 只从 `scripts/yolo_repro_db.py` 导入只读常量，绝不寻找、创建或更新第二份登记文件；登记连接键为注册项中的 `weights_path` 经统一 helper 解析后的最终物理路径，不能仅按 `model_id` 或目录名猜测；
- `registered_sha_match` 固定为 `matched / unregistered / mismatch / missing`：路径有登记且当前 SHA 相同为 `matched`，无路径登记为 `unregistered`，有登记但 SHA 不同为 `mismatch`，声明文件不存在为 `missing`；后两种情况下不伪造登记 SHA；
- 从 `args.yaml` 读取实际 seed、model、data、epochs、batch、imgsz、optimizer、lr0/lrf、workers、deterministic、cos_lr 等；
- 识别 `reference_dangling`、`orphan_undeclared`、路径别名和相同内容 SHA group；
- 不加载 `.pt` 内容，不声称从权重内部验证架构。

目录名中的 seed 只作为别名；实际 seed 以 `args.yaml` 为准。

### 4.3 Layer C — Datasets

以 `args.yaml.data` 为事实入口，解析实际 `data.yaml` 和 train split：

1. `args.yaml.data` 为绝对路径时直接使用；为相对路径时以 `args.yaml` 所在目录为基准解析，随后执行完整路径安全检查；
2. `data.yaml` 内 `path/train/val` 的相对值按 Ultralytics 数据 YAML 语义，以 `data.yaml` 所在目录及其 `path` 字段组合解析，最终目录再次执行完整安全检查；
3. 哈希 `data.yaml`；`split_summary.json` 只读取 policy 或 `EXPECTED_SHA` 显式登记路径，否则仅在 `data.yaml` 同目录查找，不递归搜索；缺失时 SHA 为 `null`、parse status 为 `missing`；
4. 对允许扩展名 `.jpg/.jpeg/.png/.bmp/.webp/.tif/.tiff`（大小写无关）的每张训练图片计算 SHA-256；其他文件不入 manifest，并记录 advisory；
5. 可选计算项目现有 `scripts/build_validation_exclusion_index.py::dhash64_file` 定义的 64-bit dHash，阈值由 policy 固定；结果仅用于 near-duplicate 人工复核；
6. 生成按相对路径排序的 dataset manifest：`relative_path` 使用相对 raw root 的 forward slash，按 Unicode code point、大小写敏感排序；每行使用 UTF-8 canonical JSON（`sort_keys=True, ensure_ascii=False, separators=(",", ":")`）和单个 LF；
7. 对 manifest 的规范 JSONL 字节计算 `dataset_manifest_sha256`。

相同最终物理 train root 只生成一个 `dataset_id` 和 manifest，并记录 `reference_asset_ids[]` 与 `shared_refcount`；后者必须等于引用该数据集的模型资产数。正式审计默认逐字节重算，不使用“size + mtime 即可信”的跨运行缓存；这避免同大小、同 mtime 内容变更被漏掉。以后如增加复用缓存，必须由已冻结 manifest SHA 显式 opt-in，不能成为 v1 默认。

### 4.4 Layer D — Relationships

建立：

- model → args → data.yaml → train dataset；
- candidate → member model(s)；
- frozen snapshot → reconstructed candidate；
- two-stage → YOLO proposal + Qwen verifier config；
- registry → references；
- model train set → allowed evaluation/control pool exact-SHA overlap。

固定官方 220 dev：

- 只读取图像字节与文件名；
- exact-SHA 交集是裁决依据；
- 同名不同 SHA 和同 SHA 不同名分别作为诊断；
- 不读取标签。

Indoor holdout 尚未构建，统一输出：

```json
{"status": "not_available", "reason": "indoor_holdout_not_built", "overlap_count": null}
```

D-Fire 只有在能通过独立 allowlisted 来源读取、且无需打开任何禁止池或混合索引时才计算；否则输出 `not_available`，不得伪造零交集。

### 4.5 Layer E — Adjudication

裁决使用结构化事实，不读取 F1/P/R 作为输入。每条记录保留：

- `status`；
- `deciding_rules[]`；
- `blocking_reasons[]`；
- `allowed_uses`；
- `manual_review_required`；
- 所有底层事实字段。

## 5. 路径与安全契约

### 5.1 读写白名单

审计只允许读取：

- 工作区内由 policy 精确枚举或精确 glob 命中的配置文件；
- `scripts/yolo_repro_db.py`，仅用于导入只读登记常量；
- `F:/AI/fire_project/runs/` 下声明权重、orphan `best.pt` 及同 run 元数据；
- `F:/AI/fire_project/datasets/` 中由允许的 `data.yaml` 解析出的训练集、同目录 `split_summary.json` 和固定官方 dev；
- policy 明确配置且通过安全检查的 D-Fire 控制根与 manifest。

不得把整个 `docs/`、`scripts/` 或 F 盘作为开放读取根。

唯一允许写入：

- `--output-dir` 对应的 `F:/AI/fire_project/audits/yolo_lineage/<audit_id>.partial/` 及成功后的同名最终目录；
- 轻量 repo 报告仅在正式审计成功后由独立、显式步骤写入 `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md`。

输出 base root 必须已存在、可写、不是 symlink/junction/reparse point；否则 exit 3，不回退到 C 盘或其他目录。

### 5.2 禁止路径

在任何 filesystem dereference 之前：

1. 对 raw path 做语法和 segment 级大小写无关检查；该 lowercased segment 视图只用于 guard，绝不能复用于路径身份聚合；
2. 拒绝 UNC、drive-relative 和 Windows device / extended-length raw spelling（含 `\\?\`）；
3. 若 `lstat` 表明路径不存在，不调用 strict resolve，直接形成 missing fact，由 dangling 规则处理；
4. 若存在，则取得最终物理路径，再做根白名单和禁止 segment 检查；文件自身若是 symlink/junction/reparse point，v1 不跟随读取，记录 sanitized scan error，关联候选降为 `provenance_unknown`；
5. 只有确认越界或命中禁止 segment 时才立即抛出安全错误；普通 `OSError` 形成 sanitized scan error，不伪装为安全命中。

禁止 segment 至少包含：`blind_val_v1`、`blind_val_v2`、`blind_val_v2_lockbox`、`stress_blind_v1`、`lockbox`、`openfire`。配置中的非路径标量（例如 `data_version`、`purpose`、`tag`、`validation.tuning_pool`）只作为标量读取，绝不拼成路径；路径字段（例如 `models[].path`、`model`、`trigger_model`、`slice_model`、proposal 权重）必须执行上述检查。安全错误只输出 `{kind, owner_index, matched_token}`，不回显完整路径。

### 5.3 Windows 路径身份

统一 helper 负责：

- 拒绝 drive-relative 形式（如 `F:foo`）；
- 保存原始 spelling；
- 现存文件用 strict resolve；
- 输出统一为 forward slash、无非根尾斜杠；
- 用 `os.path.samefile` 聚合同一物理文件的 slash/case/alias owner；
- 不用简单全小写代替物理身份；
- symlink/junction/reparse 不跟随扫描，显式记录。

### 5.4 输出纪律

- 历史 `runs/`、`datasets/`、`configs/` 只读；
- 重产物写入独立 F 盘审计目录；
- 轻量 Markdown 报告写入 repo `docs/coordination/`；
- 每个输出先写 `.partial`，成功后 `os.replace`；
- `COMPLETED.json` 最后写，作为完整运行标记；
- 已存在 output dir 默认拒绝覆盖。

## 6. 输入策略配置

新增 `configs/yolo_lineage_audit.yaml`，只放策略，不重复磁盘事实。v1 必填键：

```text
schema_version
rules_version
inputs.files
inputs.globs
orphan_root
fixed_official_dev_root
forbidden_segments
dfire_control
indoor_holdout
source_family_rules
plan_tier_rules
status_rules
selection_provenance_overrides
dhash
outputs.base_root
output_schema_version
```

固定规则：

- `outputs.base_root` v1 固定为 `F:/AI/fire_project/audits/yolo_lineage`；
- `forbidden_segments` 至少包含 §5.2 的六个 token；
- `dfire_control` 必须为 `{status: available|not_available, root, manifest, allowed_components, evidence_ref}`。只有 `available` 且各字段存在、通过路径守卫时才读取；否则固定输出 `not_available / dfire_control_not_configured / count:null`，不得扫描或猜测 D-Fire 根；
- `indoor_holdout` 本轮固定 `{status: not_available, reason: indoor_holdout_not_built}`；
- `plan_tier_rules` 只表达任务书 A–F 历史分组，不参与或替代资格 `status`；
- `selection_provenance_overrides` 是阈值、融合、触发、切片和提示规则来源的唯一政策型输入。每项必须含 `candidate_selector, value, evidence_ref, evidence_sha256`；`value` 仅允许 `preregistered / train_derived / dev_derived / reconstructed / unknown`。配置字段可直接证明的事实保留 config evidence；否则不得根据文件名、mtime、Git 时间或注释猜测；
- `dhash` 固定 `algorithm=project_dhash64_9x8_luma`、`bits=64`、整数 `hamming_threshold`；命中仅设置 `manual_review_required`，不改变 overlap 或资格状态；
- 任何 override 都必须有 `evidence_ref` 和 `evidence_sha256`。

缺少任一必填键、类型错误或 enum 越界均为 exit 3。所有 YAML（policy、candidate、frozen、prototype、args、data）只能通过 `yaml.safe_load` / `CSafeLoader` 解析；禁止 `yaml.load`、`UnsafeLoader`、`FullLoader`、`BaseLoader`，禁止 `eval/exec/ast.literal_eval` 解释字段字符串。解析根对象与字段类型不符合预期时记录 parse status 并失败关闭。

## 7. Canonical Schema

### 7.1 顶层

```text
schema_version
rules_version
audit_id
generated_at
discovery_fingerprint
audit_fingerprint
inputs[]
model_assets[]
candidate_configs[]
datasets[]
validation_references[]
registries[]
reconciliation[]
summary
```

`generated_at` 不参与 `audit_fingerprint`。相同输入内容应产生相同 fingerprint 和相同 canonical facts。

### 7.2 Model Asset

```text
asset_id
model_ids[]
raw_paths[]
resolved_path
weight_sha256
registered_sha256
registered_sha_match (matched|unregistered|mismatch|missing)
args_path / args_sha256 / args_parse_status
training_params {
  seed, model, data, epochs, batch, imgsz,
  optimizer, lr0, lrf, workers, deterministic, cos_lr
}
# 每个 training_params 子项均为 {value, parse_status: present|missing|invalid}
base_model_declared
data_yaml_declared
data_yaml_path / data_yaml_sha256 / data_yaml_parse_status
results_path / results_sha256
plan_tier (A|B|C|D|E|F|unclassified)
source_family
source_eligibility
train_dataset_id
train_manifest_sha256
overlap_results {
  fixed_official_220,
  indoor_holdout,
  dfire_control
}
# 每项为 {status: measured|not_available|unknown, count: integer|null,
#          reason: string|null, reference_id}; 消费者必须先读 status
lineage_completeness
status
deciding_rules[]
blocking_reasons[]
allowed_uses{}
reference_owners[]
orphan_status
duplicate_content_group
```

### 7.3 Candidate Config

```text
candidate_id
mode
registry_refs[]
config_sha256
snapshot_of_candidate_id (nullable)
member_asset_ids[]
member_weights[]
threshold
threshold_provenance
fusion_rule
fusion_rule_provenance
trigger_slice_config
verifier_config {
  status: complete|incomplete|not_applicable,
  verifier_config_path,
  verifier_config_sha256,
  base_model_id,
  adapter_declared,
  prompt_id,
  max_pixels,
  crop_rule,
  aggregation_rule
}
plan_tier (A|B|C|D|E|F|unclassified)
status
deciding_rules[]
blocking_reasons[]
allowed_uses{}
cross_ledger_audit_pending
```

### 7.4 Dataset

```text
dataset_id
raw_root
resolved_root
data_yaml_sha256
split_summary_sha256
train_file_count
train_manifest_sha256
manifest_path
reference_asset_ids[]
shared_refcount
source_family
source_evidence
license_status
semantic_status
scan_errors[]
```

### 7.5 Validation References、Registries 与可空值语义

`validation_references[]` 至少包含：

```text
reference_id
pool_kind
root_token
manifest_sha256
status
reason
```

`registries[]` 至少包含：

```text
registry_path
sha256
declared_asset_ids[]
declared_candidate_ids[]
dangling_reference_ids[]
registry_verdict
```

可空值规则：

- 实测 0：数值 `0`；
- 未构建 / 不可安全访问：`status=not_available` 且数值 `null`；
- 证据缺失：`status=unknown` 且数值 `null`；
- 安全拒绝：整次运行失败，不生成可被误认作完成的 canonical ledger。

消费者必须先读取 `status`，再解释 `count`；禁止使用 `count ?? 0` 将不可用值折叠为零。

## 8. 资格裁决

### 8.1 底层事实轴

单一状态之外，必须保留：

1. `lineage_completeness`: complete / incomplete / contradictory；
2. `train_dev_overlap`: zero / positive / not_available；
3. `selection_provenance`: preregistered / train_derived / dev_derived / reconstructed / unknown；
4. `source_eligibility`: eligible / ineligible / unknown；
5. `asset_integrity`: matched / unregistered / mismatch / missing。

### 8.2 状态推导顺序

按最严格可用性排序：

1. 任一必需证据缺失、矛盾、资产 SHA mismatch、来源未知或复合成员无法展开 → `provenance_unknown`；
2. 训练成员与官方 220 exact-SHA 交集大于 0 → `dev_contaminated`；
3. 训练 lineage 完整且 overlap=0，但阈值/融合/触发/提示规则由该工程 dev 形成或仅能重建 → `independent_eval_only`；
4. lineage 完整、overlap=0、来源合规、选择来源允许 → `eligible_engineering_dev`。

已知污染事实即使同时存在其他缺口，也要保留 `train_dev_overlap=positive` 和对应 blocker；最终单一 status 可以因更严格的 lineage 缺口为 `provenance_unknown`。

### 8.3 复合候选

复合候选的 `allowed_uses` 是所有成员与规则允许用途的交集：

- 任一成员 `provenance_unknown` → 复合候选 `provenance_unknown`；
- 否则任一成员 train/dev overlap positive → `dev_contaminated`；
- 否则任一规则 dev-derived / reconstructed / unknown → `independent_eval_only` 或 `provenance_unknown`；
- 只有所有成员和规则都通过，才可 `eligible_engineering_dev`。

两阶段候选本轮默认 `cross_ledger_audit_pending=true`；即使 YOLO proposal 资产可用，候选本身的 `allowed_uses.independent_eval=false`，直到 VLM 专项台账完成。纯 YOLO 候选的 verifier status 为 `not_applicable` 且 pending=false。

每个 frozen snapshot 产生独立 `candidate_config` 行，并可记录 `snapshot_of_candidate_id`。不得仅因字段相似自动并入 active candidate；只有配置 SHA、成员和规则语义均完全相同时，discovery item 才可 `alias_of`，同时保留 owner。

不得把同一 registry 中一个坏候选传播为其他独立候选的状态；registry 只给出汇总 verdict，候选资格仍逐条 fail-closed。这与任务书“unknown 仍进入比较表”一致。

### 8.4 Allowed Uses

每条模型与候选显式输出：

- `asset_recompute`；
- `official_dev_diagnostic`；
- `official_dev_engineering_comparison`；
- `independent_eval`；
- `promotion_candidate`。

默认规则：

| 状态 | 资产复算 | 官方 dev 诊断 | 官方 dev 工程比较 | 未来独立评估 | 晋升 |
|---|---:|---:|---:|---:|---:|
| eligible_engineering_dev | 是 | 是 | 是 | 是 | 仍需多 seed/独立门禁 |
| independent_eval_only | 是 | 否 | 否 | 是 | 仅独立评估后 |
| dev_contaminated | 是 | 否 | 否 | 是 | 仅独立评估后 |
| provenance_unknown | 仅完整性检查 | 否 | 否 | 否 | 否 |

## 9. 发现集合守恒

每个 discovery item 必须且只能有一个 terminal disposition：

- `kept`；
- `alias_of`；
- `excluded_pure_qwen`；
- `reference_dangling`；
- `orphan_undeclared`；
- `provenance_unknown`；
- `hard_error`。

`terminal_disposition` 只描述 discovery item 的去向；`status` 只描述 `model_asset` / `candidate_config` 的资格。声明权重缺失时，权重引用 item 的 disposition 为 `reference_dangling`，对应资产 `asset_integrity=missing`，依赖候选 status 为 `provenance_unknown`；不得把候选 status 写成 `reference_dangling`。

`reconciliation.csv` 固定列为：

```text
discovery_id, kind, terminal_disposition, owner_ids, evidence_refs, shared_refcount
```

共享 dataset 作为一个 discovery item 计数一次，`shared_refcount` 只作引用数，不进入 disposition 求和。`hard_error` 只登记错误发生前已发现且可安全描述的 item；运行仍必须 exit 2/3，且不得生成最终目录或 `COMPLETED.json`。

验收不变量：

```text
discovered_count == sum(all_terminal_dispositions)
```

任何未分类、重复终态或计数不等使运行失败。该 reconciliation ledger 证明没有静默遗漏。

## 10. 输出

当前正式运行的重产物 base root：

```text
F:/AI/fire_project/audits/yolo_lineage/
```

`audit_id` 默认格式为 `YYYYMMDD_HHMMSS_<discovery_fingerprint 前 8 位 hex>`；时间使用本地 24 小时制，`audit_id` 不参与 `audit_fingerprint`。目标目录、同名 `.partial` 或 `.unsafe-partial` 已存在时一律 exit 3，不覆盖；重跑必须生成新时间戳 ID。

运行时先创建 `<audit_id>.partial/`，所有产物只写该目录；成功完成并 fsync 后将整个目录重命名为 `<audit_id>/`，再原子写入 `COMPLETED.json`。安全拒绝或其他失败时不得留下最终目录；可将 partial 标记为 `.unsafe-partial` 供人工诊断，但其中不得包含 canonical/CSV/Markdown 完成产物。

最终目录产物：

1. `inputs.json`：输入文件、orphan glob 命中与内容 SHA；
2. `audit_canonical.json`：唯一事实源；
3. `model_assets.csv`：一行一个模型资产；
4. `candidate_configs.csv`：一行一个单/复合候选；
5. `datasets.csv`：一行一个训练数据集；
6. `dataset_manifests/<dataset_id>.jsonl`：逐图 SHA 清单；
7. `overlaps.csv`：模型/数据集 × 参考池交集；
8. `reconciliation.csv`：发现项守恒台账；
9. `summary.json`：状态计数、exit code、fingerprint；
10. `audit_report.md`：仅由 canonical JSON 派生；
11. `COMPLETED.json`：最后写入，`artifacts[]` 只列除自身以外的全部产物及 SHA-256；它是完整性清单而非外部签名，不能声称自证真实性。

Repo 中只落轻量交付：

- `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md`；
- 必要时一份精简 summary JSON/CSV，不复制逐图 manifest 或权重。

## 11. CLI 契约

主入口：

```bash
python scripts/audit_yolo_lineage.py \
  --policy configs/yolo_lineage_audit.yaml \
  --output-dir F:/AI/fire_project/audits/yolo_lineage/<audit_id>
```

可选：

- `--audit-id`：显式指定符合上述格式的唯一 ID；
- `--discovery-only`：只输出发现清单，不读权重/数据；
- `--skip-dhash`：跳过 near-duplicate advisory；
- `--verify-output <run_dir>`：安全读取 `COMPLETED.json`，检查实际文件集合与清单完全一致并逐项重算 SHA；不声称验证 marker 自身的外部真实性；
- `--json`：stdout 逐字节输出 `summary.json` 的 canonical UTF-8 JSON 内容并追加一个 LF，不维护第二套 summary schema。

退出码：

- `0`：运行完整，所有发现项均终结；所有 candidate 均无 `provenance_unknown` 或 source-ineligible。发现 `dev_contaminated` 不表示运行失败，但 `summary.safe_for_evaluation=false`；
- `1`：运行完整、输出有效，但至少一个候选为 `provenance_unknown` 或 source-ineligible；
- `2`：安全路径拒绝；不得生成最终目录或 `COMPLETED.json`；
- `3`：policy/schema、守恒、输出原子性、既有目录冲突或内部一致性失败；不得生成最终目录或 `COMPLETED.json`。

`summary` 必须包含 `safe_for_evaluation`、`policy_blockers[]`、`status_counts{}` 和 `exit_code`。exit 0/1 只由逐候选事实决定，registry 汇总 verdict 不得覆盖独立候选判定。是否可评估必须读取每条 `allowed_uses`，不能只看进程退出码。

## 12. 错误处理

| 场景 | 行为 |
|---|---|
| 声明权重不存在 | 保留 dangling 行，候选 `provenance_unknown` |
| orphan 缺 args.yaml | 保留 orphan 行，`provenance_unknown` |
| args.data 与登记 DB 冲突 | 磁盘 args 为事实、登记为 conflict，`provenance_unknown` |
| 训练数据目录不存在 | dataset `unknown`，关联候选 `provenance_unknown` |
| 图片无法读取 | manifest 记录 sanitized error，候选 `provenance_unknown` |
| exact train/dev overlap > 0 | `dev_contaminated`，记录具体计数 |
| dHash 近重复 | `manual_review_required=true`，不自动污染 |
| Indoor holdout 不存在 | `not_available` + null，非错误 |
| D-Fire 安全控制源不可用 | `not_available` + null，非零值禁止伪造 |
| 禁止路径命中 | 立即 exit 2，不回显完整路径 |
| 输出目录已存在 | 拒绝覆盖，exit 3 |
| 中途失败 | 只留下 `.partial`，无 `COMPLETED.json` |

## 13. 测试策略（TDD）

全部单元测试使用 `tmp_path` 合成小图片与 YAML，不依赖 F 盘，更不访问禁止池。

### 13.1 路径安全

- slash / case / trailing separator alias 聚合；
- drive-relative 拒绝；
- symlink/junction 逃逸拒绝或安全跳过；
- raw 与 resolved 两阶段禁止 segment 检查；
- 错误信息不回显敏感完整路径；
- 配置中的 eval-pool 枚举不会被当作 filesystem path 解引用。

### 13.2 发现覆盖

- MODEL_FLEET、candidate、frozen、two-stage、orphan 五种来源；
- declared-existing、declared-missing、orphan、pure-Qwen-excluded；
- 同一路径多 owner 聚合；
- 发现集合守恒；
- 扫描错误不会静默丢失。

### 13.3 资产与 YAML

- args seed 以字段为准而非目录名；
- data path 冲突；
- EXPECTED_SHA match / mismatch / unregistered；
- malformed YAML、缺字段、绝对/相对/drive-relative path；
- `.pt` 只哈希、不反序列化。

### 13.4 数据 manifest

- 文件排序确定性；
- exact SHA；
- 同名不同内容与同内容不同名；
- 不同数据集同 stem 不碰撞；
- 同一次运行共享数据集只扫描一次；
- 内容变化即使保留 mtime 也会改变 manifest SHA；
- unreadable image 进入 error 并失败关闭。

### 13.5 裁决

- overlap=0 + complete → eligible；
- overlap>0 → dev_contaminated；
- dev-derived rule → independent_eval_only；
- missing/contradictory → provenance_unknown；
- F1=0.99 不能覆盖 lineage 缺口；
- 复合候选严格继承；
- `not_available` 不能落成 0。

### 13.6 输出

- canonical JSON 稳定排序，并对 `model_assets`、`candidate_configs`、`datasets`、`validation_references`、`registries`、`reconciliation`、`summary` 全部执行 schema 校验；
- 相同事实仅 timestamp 不同，fingerprint 相同；
- CSV/Markdown 只能由 canonical JSON 派生；
- atomic write；
- existing output dir 拒绝覆盖；
- `COMPLETED.json` 最后生成；
- `--verify-output` 能发现手工篡改。

### 13.7 集成与真实只读 smoke

1. 运行新增单元测试；
2. 运行提交时仓库当前完整测试套件并全部通过，报告实际 passed/skipped 数，不在 spec 固定计数；
3. 运行 `python scripts/repro_check_yolo.py`，应保持 28/28；
4. 对 F 盘执行正式只读审计；
5. 审计前后复核历史权重 SHA、`EXPECTED_SHA` 和 `candidates_val.yaml` 未变；
6. 对输出运行 `--verify-output`。

## 14. 验收标准

1. 所有声明 YOLO 和 orphan `best.pt` 均有终态，守恒不变量通过；
2. 所有模型记录 weight/args/data/split-summary 的存在性与 SHA；
3. 所有可解析训练数据集有逐图 SHA manifest；
4. 官方 220 train/dev overlap 按内容 SHA 计算，不使用 stem 裁决；
5. 已知不同随机切分模型被自动识别为 overlap positive；
6. 固定 `fire_yolo` 候选若 lineage 完整则 overlap=0；
7. Indoor holdout 与不可安全使用的 D-Fire 参考源均正确写 `not_available/null`；
8. 阈值、融合、触发、切片和两阶段规则都有 provenance；无证据即 unknown；
9. 纯 Qwen 只进入排除清单，两阶段 Qwen 只做配置级复核；
10. 禁止路径零读取、零输出泄漏；
11. 新增测试通过，项目全套不退化，28 项资产校验继续通过；
12. 生成可机器读取的 canonical JSON/CSV、逐数据集 manifest、人类报告和完整性标记；
13. 不修改任何历史模型、候选配置或 EXPECTED_SHA；
14. 最终报告明确区分事实、裁决、人工复核项和 `not_available`。

## 15. 明确不做

1. 不读取、构建或填充任何 lockbox/blind/stress pool；
2. 不读取 OpenFire 原始图片或运行其下载/检查脚本；
3. 不运行模型推理或复评；完成台账后，任务书 §7.3 第 3–7 项中的 B 层只读复评、诊断 PR/F1 附录、bbox 面积分桶与错误 taxonomy 仍是后续独立交付，只有 `allowed_uses` 允许的候选才能进入；
4. 不根据审计结果调阈值、权重、提示词或切片参数；
5. 不把 0.9745 恢复为有效基线；
6. 不自动修复历史 args、data 或注册表；只报告矛盾；
7. 不把缺失证据解释为零交集；
8. 不把配置级 Qwen 复核解释为权重 lineage 已验证；
9. 不提交或推送，除非用户另行明确要求。

## 16. 设计审查结论

本设计已进行架构、安全、证据、覆盖、测试和可维护性多视角对抗审查。吸收的关键修正：

- 冻结并哈希发现输入；
- 单一 Windows 路径身份 helper；
- 权重资产与候选身份分离；
- exact SHA 作为唯一自动泄漏裁决；
- 正式运行默认逐字节重算，不信任 mtime 缓存；
- dangling/orphan 显式状态；
- 发现集合守恒；
- 原子输出与 completion marker；
- `not_available` 与 0 的严格语义分离。

未采纳的扩范围建议：扫描 `last.pt/epoch*.pt`、读取任何 blind/lockbox、把纯 Qwen 权重纳入本轮、加载 `.pt` 验证架构、将一个 registry 中单个未知候选传播给所有独立候选。它们或违反已确认边界，或会引入不必要的安全与维护成本。
