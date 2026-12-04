# Phase A-R4 fact report (2026-07-27)

> **Historical correction (2026-08-09):** any `2165 smoke-only` reference in this report uses the reversed Indoor mapping. Current counts are `2624 fire / 2376 smoke-only`.

> Scope: §7.6.7 of [项目执行计划](../../项目执行计划.md) — fix the rich canonical builder to call the unified adjudicator, eliminate the B-1 mislabel, and add the four reviewer semantic invariants the Leader flagged as missing on 2026-07-27.
>
> Date: 2026-07-27
> Author: Claude (autonomous, A-R4 selected per user prompt)
> Status: **complete; awaiting user review and commit approval**

## 1. What the Leader rejected (recap)

`§7.6.2 item 6` of the plan:

> lineage rich builder 把 `kept` 默认映射为 `eligible_engineering_dev`，没有把 `dev_derived` 降为 `independent_eval_only`；最终 canonical 中 B-1 状态错误，21 个 candidate_id 各重复一次，66 行中 65 行 `allowed_uses={}`。当前 reviewer 没有检查这些语义不变量。

`§7.6.7 item 4`:

> reviewer 新增：candidate_id 唯一性、status 与 selection provenance 对应关系、allowed_uses 完整性、status/allowed_uses 一致性、目标资格与全局 safe 状态分离检查。

## 2. What I changed

### 2.1 Reviewer semantic invariants (§7.6.7 item 4)

`scripts/review_yolo_lineage_audit.py`:

- Added a canonical 5-key `allowed_uses` set (`asset_recompute` / `official_dev_diagnostic` / `official_dev_engineering_comparison` / `independent_eval` / `promotion_candidate`).
- Added a per-status forced-False table (`_ALLOWED_USES_FORCED_FALSE`) that pins the 4 promotion/diagnostic flags to `False` for any row that is not `eligible_engineering_dev`.
- Added a selection-provenance → forbidden-status map (`_SELECTION_PROVENANCE_FORBIDDEN_STATUSES`) that captures the adjudicator's narrowing rules: `dev_derived` and `reconstructed` forbid `eligible_engineering_dev` / `dev_contaminated`; `unknown` additionally forbids `independent_eval_only`.
- New `_check_semantic_invariants(candidates)` runs **after** the four pre-existing checks. All four checks are **conditional on the field being present** so the existing 28 reviewer tests continue to pass on legacy canonical rows that have not opted in.
- The four new invariants:
  1. **`candidate_id` uniqueness** — across `candidates[].candidate_id` (or `logical_id` fallback); duplicate ids raise `error_kind='semantic'`.
  2. **status↔selection_provenance correspondence** — `dev_derived` / `reconstructed` / `unknown` may not co-occur with statuses the adjudicator forbids; raises `error_kind='semantic'`.
  3. **status↔allowed_uses consistency** — for the row's status, the forced-False flags must actually be `False`; raises `error_kind='semantic'`.
  4. **allowed_uses completeness** — when `allowed_uses` is present, all 5 canonical keys must be present; raises `error_kind='schema'`.

### 2.2 Rich builder routes through the adjudicator (§7.6.7 items 1-3)

`scripts/audit_yolo_lineage.py::_rich_candidates_rows`:

- Per-item rows: build a minimal `model` mapping from the item, then call `adjudicate_candidate(...)` and take the adjudicator's `status` + `allowed_uses` (5 keys) verbatim. Keep the rich schema's higher-resolution `deciding_rules` / `blocking_reasons` from the item layer and append an `adjudicator:<base>-><final>` rule for traceability.
- Post-build `candidate_id` dedup: first-write-wins, so an item-derived row (which carries the canonical `weight_sha256`) takes precedence over a synthesised prototype row that happens to emit the same id.

`scripts/audit_yolo_lineage.py::_prototype_candidate_rows_from_inputs`:

- Two-stage prototype rows: call `adjudicate_candidate(..., is_two_stage=True)` so the two-stage contract (`cross_ledger_audit_pending=True` plus `allowed_uses.independent_eval=False`) is applied uniformly and the 5-key `allowed_uses` contract holds.
- Unparseable-prototype orphan case: also routes through the adjudicator (`is_two_stage=True`, no `model`) so the `allowed_uses` dict has the full 5-key shape.

## 3. Evidence (tests)

### 3.1 Five new reviewer tests in `tests/test_yolo_lineage_integrity.py`

| Test | What it proves |
|---|---|
| `test_reviewer_candidate_id_uniqueness_enforced` | Duplicate `candidate_id` → `error_kind='semantic'`. |
| `test_reviewer_status_selection_provenance_correspondence` | `status=eligible_engineering_dev` with `selection_provenance=dev_derived` → `error_kind='semantic'`. |
| `test_reviewer_status_provenance_unknown_forces_unsafe_uses_off` | `status=provenance_unknown` with `allowed_uses.independent_eval=True` → `error_kind='semantic'`. |
| `test_reviewer_allowed_uses_must_have_all_five_canonical_keys` | Missing any of the 5 `allowed_uses` keys → `error_kind='schema'`. |
| `test_reviewer_clean_rich_candidate_passes_semantic_invariants` | Positive control: 3 candidates spanning `eligible_engineering_dev` / `independent_eval_only` / `provenance_unknown` with correct `allowed_uses` each pass without raising. |

### 3.2 Test counts (before / after)

| Stage | Pass | Skip |
|---|---:|---:|
| Before A-R4 (baseline 2026-07-25 reported) | 753 | 9 |
| After A-R4 (this session) | **758** | 9 |

The +5 matches exactly the 5 new tests in §3.1. Full lineage + indoor + reproduction + intake + validation surface runs in ~20 s with no regression.

### 3.3 End-to-end B-1 smoke (the actual Leader complaint)

A scratch canonical with `selection_provenance='dev_derived'` (the B-1 case from `§7.5`) is fed through `_rich_candidates_rows`:

```
status                = 'provenance_unknown'
selection_provenance  = 'dev_derived'
allowed_uses (5 keys) = ['asset_recompute', 'independent_eval',
                         'official_dev_diagnostic',
                         'official_dev_engineering_comparison',
                         'promotion_candidate']
allowed_uses          = {'asset_recompute': True,
                         'official_dev_diagnostic': False,
                         'official_dev_engineering_comparison': False,
                         'independent_eval': False,
                         'promotion_candidate': False}
```

Two observations:

1. **`eligible_engineering_dev` is no longer reachable** for any row with `selection_provenance='dev_derived'` (or `reconstructed`, or `unknown` with incomplete lineage) — the adjudicator's narrowing rule is now applied.
2. **Fail-closed contract holds**: an incomplete lineage (the actual state for B-1 today, since `args.yaml` / `data.yaml` / `split_summary` are not yet registered for it) forces `provenance_unknown`, which pins the 4 promotion/diagnostic flags to `False`. B-1 cannot ship as promotable until a complete lineage is reconstructed — which is what `§7.5 Step 1.5B` requires and is **not** an A-R4 deliverable.

A hand-built doc that ships B-1 as `eligible_engineering_dev` is now rejected by the reviewer with:

```
semantic violation: candidate_id='b1_hand_built' carries status='eligible_engineering_dev' but
selection_provenance='dev_derived' forces a stricter status (allowed:
['independent_eval_only', 'not_available', 'provenance_unknown'])
```

i.e. exactly the second-pair-of-eyes the review was missing.

## 4. What I deliberately did NOT change (per §7.6 / §8.1)

- **Indoor v1 / v2 / lineage source identity / DCT pHash** — A-R1/A-R2/A-R3. Requires F-drive raw data + human label decisions on smoke-only / conflicts; not autonomously executable. Untouched.
- **`scripts/indoor_clean/train` / `indoor_domain_holdout` frozen artifacts** — still frozen per `§7.6.3 item 1`. Untouched.
- **Git tracking gap** — A-R5. I confirmed the gap (7 of 8 `scripts/yolo_lineage/*.py` modules, 11 of 12 `tests/test_yolo_lineage_*.py` tests, plus `audit_yolo_lineage.py` / `repro_check_yolo.py` / `snapshot_yolo_lineage_integrity.py` / 14 of 14 `tests/test_yolo_lineage_*.py` files) are untracked. A-R5 is a commits task and CLAUDE.md §8 / §10 require user whitelisting per commit, so I do not commit autonomously. The fact report is written but not added to git.
- **Phase B / Step 2 / Phase D** — all still frozen per `§8.1` and `§7.6.3 item 3`. No GPU work.
- **B-layer Step 1.5B SHA registration / 6 candidate assets / line-by-line provenance** — depends on `configs/candidates_val.yaml` and the B-layer YAMLs the user owns; out of scope for A-R4.

## 5. Files modified (working tree, uncommitted)

| File | Lines added | Lines removed |
|---|---:|---:|
| `scripts/review_yolo_lineage_audit.py` | ~75 | ~1 |
| `scripts/audit_yolo_lineage.py` | ~55 | ~10 |
| `tests/test_yolo_lineage_integrity.py` | ~165 | 0 |
| `docs/coordination/reports/phase_a/phase_a_r4_fact_report_20260727.md` | new | — |

Worktree is otherwise unchanged; no new untracked files outside the report. I did not run `git add` or `git commit` per CLAUDE.md §10.6 (user whitelists per commit) and §8 (no batch staging).

## 6. Recommended next sub-task

§8.1 still has A-R5 (git tracking gap) open. The fix is mechanical: add the 7 lineage modules, 11 lineage tests, `audit_yolo_lineage.py`, `repro_check_yolo.py`, `snapshot_yolo_lineage_integrity.py`, and `tests/test_repro_check_yolo.py` to git in small per-file commits. Recommended order: lineage modules first (no dependencies), then `audit_yolo_lineage.py` (depends on modules), then `repro_check_yolo.py` (independent), then tests. I can stage and commit any one of those on your go-ahead.

A-R1 (Indoor v2 source identity / DCT pHash) and A-R2 (human review ledger for 2165 smoke-only + bbox / dHash conflicts) remain for human-in-the-loop sessions.
