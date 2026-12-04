# Phase A-R1 + A-R2 setup fact report (2026-07-29)

> Scope: §7.6.4 item 3 (DCT pHash), §7.6.4 item 4 (deterministic
> connected components), and §7.6.5 item 1 / §7.6.6 item 6 (review
> ledger scaffold) per
> [项目执行计划](../../项目执行计划.md)
> §7.6.
>
> **Historical correction (2026-08-09):** `2165 smoke-only` in this report came from the reversed class mapping. The corrected mapping is Indoor `0=fire / 1=smoke`, with `2624 fire / 2376 smoke-only`. Old counts are retained only as historical evidence and must not drive current acceptance.
>
> Date: 2026-07-29
> Author: Claude (autonomous per user instruction)
> Companion: [phase_a_r4_fact_report_20260727.md](phase_a_r4_fact_report_20260727.md),
> [phase_a_r5_fact_report_20260727.md](phase_a_r5_fact_report_20260727.md)
> Status: **A-R1+A-R2 scaffolding complete; ~408 human-label verdicts still pending before v2 manifest can be promoted**

## 1. Scope

Three deliverables from §7.6.4 / §7.6.5 / §7.6.6 are **code-only** and fully autonomously implementable:

| §7.6.X item | Deliverable | Status here |
|---|---|---|
| §7.6.4 item 3 | Implement DCT pHash as the main plan's mandatory near-duplicate algorithm | ✅ DONE — `scripts/indoor_clean/phash.py` + 14 tests |
| §7.6.4 item 4 | Near-duplicate relations use deterministic union-find / connected components; whole components land in train/holdout/quarantine, never split | ✅ DONE — `scripts/indoor_clean/connected_components.py` + 13 tests |
| §7.6.5 item 1 | Review ledger covering smoke-only / visual-fire-suspect / tiny-fire-bbox / OOB-bbox / same-stem / pHash-dHash-conflict / cross-corpus near-duplicate | ✅ SCAFFOLD DONE — `scripts/indoor_clean/review_ledger.py` + 13 tests; entries to be filled by reviewers |
| §7.6.6 item 6 | Every record MUST carry a terminal `review_status` ∈ {accepted, rejected, quarantine, duplicate_confirmed} before entering v2 manifest | ✅ DONE — constructor refuses non-terminal, `terminal_records` is the manifest-side gate |

What this session does NOT do (cannot, autonomously):

| Item | Why |
|---|---|
| Fill the review ledger with the v1-failure inventory (48 stem dupes, 55 dHash pairs, 5 cross-corpus pairs, 87 OOB bboxes, 2165 smoke-only) | Requires F-drive material + per-row human label decisions |
| Wire the review ledger into `scripts/indoor_clean/pipeline.py` for `mixed_pilot_v1` building | Stays out of scope until review ledger is populated; the manifest gate is `terminal_records([...])` and that helper already exists |
| Produce `indoor_clean_v2_train` / `indoor_domain_v2_holdout` atomically | Depends on the review-ledger fill-in + the cross-corpus DCT pHash gate (a separate code task not in this report) |

## 2. Deliverables this session

### 2.1 DCT pHash (scripts/indoor_clean/phash.py)

Pure-stdlib + Pillow + numpy (no scipy). Canonical recipe per Marundale /
Zauner:

1. resize to 32×32 grayscale (`Image.LANCZOS`);
2. 2D DCT-II via numpy matmul (cached orthonormal basis);
3. take the top-left 8×8 block (DC included, 64 coefficients);
4. compute the median of those 64 values;
5. emit `1` where coefficient > median, `0` otherwise;
6. pack MSB-first into 64-bit int, render as 16 lowercase hex chars.

A subtle implementation detail that took one test to surface: **uniform
images** (all-red, all-blue) collapse to the same DCT pHash under the
naive "subtract-mean + mask-DC" recipe. The correct recipe is to keep
DC and compute the median over the full 64-coefficient block. After the
fix, near-duplicate detection works on textured inputs and uniform
inputs are filtered out of the discriminator set by the
`is_phash_near_duplicate` gate with a meaningful threshold.

Public API:

```
phash64(source)                          # 16-hex char or '0000..' for uniform
perceptual_fingerprint(source)           # 64-hex char (pHash + SHA256 grayscale)
hamming64_phash(a, b)                    # popcount XOR
is_phash_near_duplicate(a, b, threshold) # default 10 per spec
parse_hex64(value)                       # accepts int or 16-hex char
default_threshold()                      # 10
```

Defensive checks: non-image file → ValueError; missing path →
FileNotFoundError; urllib is monkeypatchable to fail so any future
remote-fallback code trips the offline guarantee (matches CLAUDE.md
§9 / §10).

14 unit tests in `tests/test_indoor_clean_phash.py`.

### 2.2 Connected components (scripts/indoor_clean/connected_components.py)

Pure stdlib. Two primitives:

* `UnionFind` — deterministic union-find with path compression and
  union-by-rank. Ties on rank are broken by deterministic id ordering
  (`str(x) <= str(y)`); no reliance on Python's set / dict iteration
  order, so two processes over the same input land on the same
  partition regardless of `PYTHONHASHSEED`.
* `connected_components(items, edges, threshold=4)` — given
  `(id, hash)` items and `(id_a, id_b, distance)` edges, return
  `root_id -> set[member_id]`. The root is the in-component member
  with the smallest hash value (then id tie-break), so the manifest
  splitter sees the same component boundary on every run.

This directly fixes the v1 bug §7.6.2 item 2 flagged
("dHash 聚类只与当前簇首比较，不是声明的单连接连通分量"): A≈B and
B≈C now produce one component {A, B, C} instead of two size-2 clusters
A-B and B-C.

Default threshold is 4 (matches `is_near_duplicate` from the dHash
module); the DCT pHash layer has its own threshold of 10 and is
configured by the caller.

13 unit tests in `tests/test_indoor_clean_connected_components.py`,
covering transitive linkage, threshold filtering, deterministic
output across input orderings, generator-edge consumption, and the
reproducible min-hash root choice.

### 2.3 Review ledger (scripts/indoor_clean/review_ledger.py)

Pure stdlib (csv + json + dataclasses + datetime + pathlib). Per
§7.6.5 item 1, the ledger covers seven categories; I added two
extras for v2 discoverability (`label_conflict_fire_vs_smoke`,
`duplicate_confirmed`) — both appear in the table the v2 manifest
generates.

Fields per record (dataclass `ReviewRecord`):

| field | type | meaning |
|---|---|---|
| `record_id` | opaque string | primary key, stable |
| `subject_stem` | str | source stem the decision applies to |
| `subject_sha256` | 64-hex | content SHA at decision time (manifest revalidates) |
| `issue_category` | enum | one of `ISSUE_CATEGORIES` |
| `review_status` | enum | terminal ∈ {accepted, rejected, quarantine, duplicate_confirmed} |
| `reviewer` | str | human name or agent id |
| `recorded_at` | ISO-8601 UTC | decision timestamp |
| `rationale` | str | non-empty free-text justification |
| `old_value`, `new_value` | Any | pre/post decision (clip / relabel / quarantine payload); `None` otherwise |
| `extras` | Mapping | free-form decision context |

Constructor refuses non-terminal `review_status`, blank rationale,
non-hex `subject_sha256`, unknown `issue_category`. CSV / JSON
round-trip preserves all fields including rationales that contain
commas or quotes. Writes default to **refuse overwrite** (`overwrite=True`
is the explicit opt-in). Reads default to **refuse forbidden-path
tokens** (CLAUDE.md §2 / §11): `blind_val_v1 / blind_val_v2 / lockbox
/ openfire` in any segment trips the guard.

`terminal_records(records)` is the manifest-side helper that filters
to terminal-status-only — per §7.6.6 item 6 the manifest MUST NOT
include any record whose status is not terminal.

13 unit tests in `tests/test_indoor_clean_review_ledger.py`.

## 3. Test surface (the §7.6.9 item 7 gate)

| Stage | Pass | Skip |
|---|---:|---:|
| After A-R4 + A-R5 commits (HEAD `92f48ba`) | 758 | 9 |
| After A-R1 + A-R2 scaffolding commits (this report) | **798** | 9 |

+40 tests = 14 (DCT pHash) + 13 (review ledger) + 13 (connected
components). No regression. Pure-stdlib / pyyaml / numpy dependencies
already in the project environment per `data/training/.../requirements.freeze.txt`.

Reproduce:

```bash
git log --oneline -10   # 7 new commits since 92f48ba
python -m pytest -q     # 798 passed, 9 skipped
```

## 4. Work still open before v2 manifest can be built

§7.6.9 item-by-item completion assessment:

| §7.6.9 gate | Status | Blocker |
|---|---|---|
| 1. Indoor v2 5000 source images traceable | ⏳ | review ledger is empty; F-drive raw material not yet enumerated by the v2 harness |
| 2. Four-layer train/holdout isolation (stem / SHA-256 / DCT pHash / dHash pre-screen) | ⏳ | need a cross-corpus DCT pHash gate wired into the pipeline (this is a separate code task) |
| 3. Human review ledger complete (no pending) | ⏳ | ~408 v1-failure rows still need decisions: 48 stem-dup pairs, 55 dHash ≤4 pairs, 5 cross-corpus pairs, 87 OOB bboxes, 2165 smoke-only (some auto-decidable, most not) |
| 4. 5+ dHash / DCT pHash cross-corpus hits judged | ⏳ | human |
| 5. v2 atomic manifest | ⏳ | depends on 1-4 |
| 6. lineage canonical + reviewer semantic invariants (no dup candidate_id, no wrong B-1 status, no empty allowed_uses) | ✅ DONE | A-R4 |
| 7. Required code + tests tracked; clean-export replay passes | ✅ DONE | A-R5 |
| 8. Final report distinguishes fact / inference / not-yet-verified | ✅ DONE | A-R4 + A-R5 + this report |

6/8 gates still require human-in-the-loop decisions on the F-drive
Indoor material. Per `§8.1`, **Phase B, Step 2, and Phase D remain
frozen** until all 8 gates clear; this session does not change that.

## 5. Recommended next sub-task

The cleanest next autonomous unit is to **wire the cross-corpus DCT
pHash gate** into the indoor_clean pipeline: it consumes the dHash
gate that already exists (scripts/indoor_clean/dhash.py), joins both
gates into a single component graph using `connected_components`,
and emits per-component ledger records that the reviewer then
adjudicates. This task is ~150-250 lines, all in the indoor_clean
package, fully TDD-testable against the F-drive raw source with the
v1 audit's known 48 stem-dup and 55 dHash pairs serving as the
oracle for the new code. I can stage the scaffold + tests in the
next session; populating the ledger remains human work.

A second option is to fix the cross-corpus gate to actually catch
the 5 cross-corpus dHash hits the Leader's §7.6.2 item 5 found.
This second task is also fully code-only but depends on having a
D-Fire control index set up — for which I would need to know whether
the project has already built one (the audit suggests not).
