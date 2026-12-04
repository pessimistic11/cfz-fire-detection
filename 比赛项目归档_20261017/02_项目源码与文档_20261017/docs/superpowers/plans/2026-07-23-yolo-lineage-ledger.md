# YOLO Lineage Ledger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a rerunnable, read-only YOLO lineage audit package that inventories all declared and orphan `best.pt` assets, hashes their true training members, detects exact overlap with the fixed official 220 dev images, explains candidate rule provenance, and emits fail-closed eligibility verdicts without touching blind/lockbox/stress/OpenFire data.

**Architecture:** A small `scripts/yolo_lineage/` package separates safe path/YAML handling, discovery, asset facts, dataset manifests, relationship/adjudication, and deterministic output. `scripts/audit_yolo_lineage.py` is the only CLI and orchestrator. Unit tests use `tmp_path` only; a final controlled F-drive run writes heavy artifacts under `F:/AI/fire_project/audits/yolo_lineage/<audit_id>/` and a lightweight fact report under `docs/coordination/`.

**Tech Stack:** Python 3.11 stdlib (`argparse`, `csv`, `dataclasses`, `hashlib`, `json`, `os`, `pathlib`, `tempfile`), PyYAML `safe_load`, existing Pillow-based `dhash64_file`, pytest. No torch, Ultralytics, Transformers, model inference, or `.pt` deserialization.

**Execution constraints:** Work inline in the existing dirty workspace. Do not create/switch worktrees, clean files, stage, commit, or push. Never modify historical weights, `scripts/yolo_repro_db.py::EXPECTED_SHA`, `configs/candidates_val.yaml`, or frozen candidates. Every task ends with a scoped `git diff -- <task files>` review instead of a commit.

---

## File Structure

### Create

- `configs/yolo_lineage_audit.yaml` — policy-only discovery inputs, forbidden segments, A–F plan-tier selectors, source/selection evidence, unavailable reference declarations, and F-drive output root.
- `scripts/yolo_lineage/__init__.py` — package marker and public version.
- `scripts/yolo_lineage/safety.py` — safe YAML, raw/resolved path guard, local-drive/reparse rules, and sanitized exceptions.
- `scripts/yolo_lineage/core.py` — enums/dataclasses, canonical JSON bytes, streaming SHA-256, typed nullable fields, and schema validation.
- `scripts/yolo_lineage/discovery.py` — exact config enumeration, orphan `best.pt` scan, reference extraction, input fingerprint, and discovery reconciliation.
- `scripts/yolo_lineage/assets.py` — asset hashing, `args.yaml` extraction, read-only EXPECTED_SHA path join, and model facts.
- `scripts/yolo_lineage/datasets.py` — Ultralytics data-path resolution, deterministic per-image manifests, project dHash advisory, and official-dev exact-overlap calculation.
- `scripts/yolo_lineage/adjudication.py` — registry/candidate expansion, selection provenance, four-state qualification, compound inheritance, and `allowed_uses`.
- `scripts/yolo_lineage/outputs.py` — canonical artifact derivation, atomic partial-directory publication, completion manifest, and output verification.
- `scripts/audit_yolo_lineage.py` — CLI/orchestrator and exit-code mapping.
- `scripts/snapshot_yolo_lineage_integrity.py` — independent pre/post streaming-hash snapshot limited to protected repo inputs, declared historical model artifacts, and fixed official dev image bytes (never labels or unavailable pools).
- `scripts/review_yolo_lineage_audit.py` — independent stdlib-only output reviewer; does not import production lineage modules.
- `tests/test_yolo_lineage_safety.py`
- `tests/test_yolo_lineage_core.py`
- `tests/test_yolo_lineage_discovery.py`
- `tests/test_yolo_lineage_assets.py`
- `tests/test_yolo_lineage_datasets.py`
- `tests/test_yolo_lineage_adjudication.py`
- `tests/test_yolo_lineage_outputs.py`
- `tests/test_yolo_lineage_cli.py`
- `tests/test_yolo_lineage_integrity.py`
- `tests/test_yolo_lineage_integration.py`
- `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md` — generated/edited only after the real audit succeeds.

### Modify

- `docs/coordination/项目当前状态.md` — append the completed lineage-audit fact and re-rank the next action.
- `docs/coordination/项目执行计划.md` — append one new status section; do not rewrite historical sections.

### Explicitly read-only

- `configs/candidates_val.yaml`
- `configs/candidates_cloud_retrain_2sub_20260722.yaml`
- `configs/candidates_local_retrain_2sub_20260723.yaml`
- `configs/candidates_ultralytics84104_retrain_2sub_20260723.yaml`
- `configs/frozen_candidates/*.yaml`
- `configs/prototypes/two_stage_yolo_vlm_v1.yaml`
- `configs/MODEL_FLEET.yaml`
- `scripts/yolo_repro_db.py`
- `F:/AI/fire_project/runs/**`
- `F:/AI/fire_project/datasets/**` only when reached from allowlisted training declarations or the fixed official 220 dev image root.

---

## Task 1: Policy Schema and Core Types

**Files:**
- Create: `configs/yolo_lineage_audit.yaml`
- Create: `scripts/yolo_lineage/__init__.py`
- Create: `scripts/yolo_lineage/core.py`
- Test: `tests/test_yolo_lineage_core.py`

- [ ] **Step 1: Write failing policy/core tests**

Add tests that assert:

```python
from scripts.yolo_lineage.core import (
    AuditPolicyError,
    canonical_json_bytes,
    load_policy,
    nullable_field,
)


def test_policy_requires_every_v1_key(tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(AuditPolicyError, match="missing policy keys"):
        load_policy(policy)


def test_malicious_yaml_tags_are_never_executed(tmp_path, monkeypatch):
    marker = tmp_path / "executed"
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        f"!!python/object/apply:pathlib.Path.write_text ['{marker}', 'bad']\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditPolicyError):
        load_policy(policy)
    assert not marker.exists()


def test_canonical_json_is_key_sorted_utf8_lf_terminated():
    assert canonical_json_bytes({"b": 1, "a": "火"}) == (
        b'{"a":"\xe7\x81\xab","b":1}\n'
    )


def test_nullable_field_never_folds_not_available_to_zero():
    assert nullable_field("not_available", None, "indoor_holdout_not_built") == {
        "status": "not_available",
        "count": None,
        "reason": "indoor_holdout_not_built",
    }
```

Policy fixture must require exactly these top-level v1 keys:

```python
REQUIRED_POLICY_KEYS = {
    "schema_version", "rules_version", "inputs", "orphan_root",
    "fixed_official_dev_root", "forbidden_segments", "dfire_control",
    "indoor_holdout", "source_family_rules", "plan_tier_rules",
    "status_rules", "selection_provenance_overrides", "dhash",
    "outputs", "output_schema_version",
}
```

- [ ] **Step 2: Run focused tests and verify RED**

Run:

```bash
python -m pytest tests/test_yolo_lineage_core.py -q
```

Expected: collection/import failure because `scripts.yolo_lineage.core` does not exist.

- [ ] **Step 3: Implement minimal core and policy**

Implement:

```python
class AuditPolicyError(ValueError): ...


def canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def nullable_field(status: str, count: int | None, reason: str | None) -> dict:
    if status != "measured" and count is not None:
        raise ValueError("unmeasured count must be null")
    return {"status": status, "count": count, "reason": reason}
```

`load_policy()` must use `yaml.safe_load`, require a mapping, validate all keys/types/enums, require every provenance override to include `evidence_ref` and 64-char lowercase `evidence_sha256`, and reject unsafe YAML tags without execution.

Create policy with exact inputs:

```yaml
schema_version: 1
rules_version: "1.0.0"
inputs:
  files:
    - configs/MODEL_FLEET.yaml
    - configs/candidates_val.yaml
    - configs/candidates_cloud_retrain_2sub_20260722.yaml
    - configs/candidates_local_retrain_2sub_20260723.yaml
    - configs/candidates_ultralytics84104_retrain_2sub_20260723.yaml
  globs:
    - configs/frozen_candidates/*.yaml
    - configs/prototypes/two_stage_*.yaml
orphan_root: F:/AI/fire_project/runs
fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val
forbidden_segments:
  - blind_val_v1
  - blind_val_v2
  - blind_val_v2_lockbox
  - stress_blind_v1
  - lockbox
  - openfire
dfire_control:
  status: not_available
  root: null
  manifest: null
  allowed_components: []
  evidence_ref: docs/coordination/项目当前状态.md
indoor_holdout:
  status: not_available
  reason: indoor_holdout_not_built
source_family_rules: []
plan_tier_rules: []
status_rules:
  statuses:
    - eligible_engineering_dev
    - dev_contaminated
    - independent_eval_only
    - provenance_unknown
selection_provenance_overrides:
  - candidate_selector: risk_aware_slicecomp_conf014
    value: dev_derived
    evidence_ref: docs/coordination/reports/yolo/yolo_09745_forensic_audit_20260723.md
    evidence_sha256: 52cc2986c7fa82285b591de0f5359cc94c54cf51032fb27c3e3c77df7c98bb13
dhash:
  enabled: true
  algorithm: project_dhash64_9x8_luma
  bits: 64
  hamming_threshold: 4
outputs:
  base_root: F:/AI/fire_project/audits/yolo_lineage
output_schema_version: 1
```

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```bash
python -m pytest tests/test_yolo_lineage_core.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Review task diff without commit**

Run:

```bash
git diff -- configs/yolo_lineage_audit.yaml scripts/yolo_lineage/__init__.py scripts/yolo_lineage/core.py tests/test_yolo_lineage_core.py
```

Expected: only Task 1 files; no staged changes.

---

## Task 2: Safe Path Identity and Read Guard

**Files:**
- Create: `scripts/yolo_lineage/safety.py`
- Test: `tests/test_yolo_lineage_safety.py`

- [ ] **Step 1: Write failing raw/resolved path tests**

Tests cover:

```python
@pytest.mark.parametrize("raw", ["F:foo", r"\\?\F:\foo", r"\\.\F:\foo", r"\\server\share\x"])
def test_non_absolute_local_drive_spellings_are_refused(raw):
    with pytest.raises(UnsafePathRefused):
        guard_path(raw, allowed_roots=[], forbidden_segments=[])


@pytest.mark.parametrize("token", [
    "blind_val_v1", "blind_val_v2", "blind_val_v2_lockbox",
    "stress_blind_v1", "lockbox", "openfire",
])
def test_forbidden_raw_segments_refused_before_lstat(monkeypatch, token):
    monkeypatch.setattr(os, "lstat", lambda _: pytest.fail("must not lstat forbidden raw path"))
    with pytest.raises(ForbiddenPathRefused) as exc:
        guard_path(f"F:/safe/{token}/images", allowed_roots=[], forbidden_segments=[token])
    assert token in str(exc.value).lower()
    assert "F:/safe" not in str(exc.value)


def test_missing_declared_path_becomes_missing_fact_without_resolve(tmp_path):
    fact = guard_path(
        tmp_path / "missing" / "weights" / "best.pt",
        allowed_roots=[tmp_path],
        forbidden_segments=[],
    )
    assert fact.exists is False
    assert fact.resolved_path is None
```

Add platform-conditional reparse/junction tests. On Windows, use a temporary junction only if creation is permitted; otherwise skip with explicit reason. The scanner itself must never follow a reparse directory.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_safety.py -q
```

Expected: module missing.

- [ ] **Step 3: Implement safety helper**

Key public interfaces:

```python
@dataclass(frozen=True)
class PathFact:
    raw_path: str
    display_path: str
    resolved_path: str | None
    exists: bool
    is_reparse: bool


class ForbiddenPathRefused(RuntimeError): ...
class UnsafePathRefused(RuntimeError): ...
class ReadRootRefused(RuntimeError): ...


def guard_path(raw, *, allowed_roots, forbidden_segments, must_exist=False) -> PathFact: ...

def iter_safe_files(root: PathFact, *, pattern: str, forbidden_segments) -> tuple[list[Path], list[dict]]: ...
```

Rules:

1. Check raw segments before `lstat`.
2. Refuse UNC/device/drive-relative spellings.
3. Missing path returns a missing fact.
4. Existing symlink/junction/reparse is not followed in v1.
5. Resolve existing normal paths strictly, then repeat forbidden and allowed-root checks.
6. Identity uses physical path / `samefile`; the casefolded segment list is guard-only.
7. Errors contain kind/token/owner index only, not full sensitive paths.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_safety.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/safety.py tests/test_yolo_lineage_safety.py
```

---

## Task 3: Discovery, Reference Extraction, and Conservation

**Files:**
- Create: `scripts/yolo_lineage/discovery.py`
- Test: `tests/test_yolo_lineage_discovery.py`

- [ ] **Step 1: Write failing discovery tests**

Fixture tree includes fleet, active candidate, frozen candidate, two-stage prototype, one declared missing path, one orphan `runs/a/weights/best.pt`, one forbidden-named child directory, and one pure-Qwen config.

Assert:

```python
def test_discovery_covers_declared_frozen_prototype_orphan_and_exclusion(tmp_path):
    result = discover(policy_fixture(tmp_path))
    assert {item["source_channel"] for item in result.items} == {
        "fleet", "candidate", "frozen", "prototype", "orphan_scan", "scope_exclusion"
    }
    assert result.discovered_count == sum(result.disposition_counts.values())


def test_orphan_scan_refuses_before_entering_forbidden_child(monkeypatch, tmp_path):
    # iter_safe_files must inspect child segment/reparse before descending.
    ...


def test_same_path_multiple_owners_is_one_asset_reference(tmp_path):
    ...
```

Pure-Qwen detection must occur from known `framework in {transformers, transformers_peft}` or `mode == qwen2_vl` before interpreting artifact-like scalars as YOLO weights. Two-stage prototypes remain in scope.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_discovery.py -q
```

- [ ] **Step 3: Implement discovery**

Use exact policy files/globs; freeze actual glob matches. Extract paths from:

- single `model`;
- `models[].path`;
- `trigger_model` / `slice_model`;
- two-stage `proposal.model`;
- fleet `artifact` and `training_args`.

The orphan scan is exactly `runs/**/weights/best.pt`, no `last.pt`/epoch/export expansion. Every discovered input gets a deterministic `discovery_id`. Build `inputs[]` with size, mtime, SHA for configs and orphan hits. Compute `discovery_fingerprint` from canonical input facts excluding timestamp/output path.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_discovery.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/discovery.py tests/test_yolo_lineage_discovery.py
```

---

## Task 4: Asset Facts, EXPECTED_SHA Join, and Args Parsing

**Files:**
- Create: `scripts/yolo_lineage/assets.py`
- Test: `tests/test_yolo_lineage_assets.py`

- [ ] **Step 1: Write failing asset tests**

Tests must assert:

```python
def test_args_seed_beats_directory_name(tmp_path):
    # run name says seed20260626, args says seed: 0
    fact = inspect_asset(asset_fixture(tmp_path, seed=0))
    assert fact.training_params["seed"] == {"value": 0, "parse_status": "present"}


def test_expected_sha_join_is_by_guarded_physical_registered_path(tmp_path):
    ...  # matched / mismatch / unregistered / missing


def test_pt_is_only_stream_hashed(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", ExplodesOnUse())
    fact = inspect_asset(...)
    assert fact.weight_sha256 == hashlib.sha256(b"fake-pt").hexdigest()


def test_non_best_declared_weight_is_inspected_but_not_orphan_discovered(tmp_path):
    ...
```

Static source test rejects `import torch`, `torch.load`, `ultralytics`, `transformers`, and `safetensors` in all `scripts/yolo_lineage/*.py`.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_assets.py -q
```

- [ ] **Step 3: Implement asset inspector**

Parse YAML only via the safe loader. Each training parameter is `{value, parse_status}`. Resolve `args.yaml.data` relative to the args directory if needed, but leave Ultralytics `data.yaml` semantics to Task 5. Import `RUNS`/`EXPECTED_SHA` read-only and build registry path mapping from `RUNS[].weights_path`; never alter it. SHA mismatch/incomplete required args make lineage incomplete and later fail closed.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_assets.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/assets.py tests/test_yolo_lineage_assets.py
```

---

## Task 5: Dataset Resolution and Deterministic Manifests

**Files:**
- Create: `scripts/yolo_lineage/datasets.py`
- Test: `tests/test_yolo_lineage_datasets.py`

- [ ] **Step 1: Write failing dataset tests**

Tests cover data.yaml `path/train/val` combinations, same physical root reuse, two datasets sharing a stem, canonical JSONL bytes, byte changes with preserved mtime, unsupported extensions, and unreadable images.

```python
def test_manifest_is_deterministic_and_content_sensitive(tmp_path):
    ...
    first = build_dataset_manifest(...)
    os.utime(image, ns=(fixed, fixed))
    image.write_bytes(b"changed-same-size")
    os.utime(image, ns=(fixed, fixed))
    second = build_dataset_manifest(...)
    assert first.manifest_sha256 != second.manifest_sha256


def test_unavailable_references_are_never_touched(monkeypatch, policy):
    monkeypatch.setattr(Path, "open", fail_if_unavailable_pool)
    refs = build_reference_facts(policy)
    assert refs["indoor_holdout"]["count"] is None
    assert refs["dfire_control"]["count"] is None
```

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_datasets.py -q
```

- [ ] **Step 3: Implement dataset layer**

Use allowed image extensions and canonical JSONL. Default to full byte SHA each formal run. Use existing `dhash64_file()` only when enabled; an image decode error creates sanitized `scan_error` and marks the dataset incomplete. Never read labels. Resolve fixed official dev only from the policy’s exact image root. Indoor/D-Fire status `not_available` must produce no filesystem call.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_datasets.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/datasets.py tests/test_yolo_lineage_datasets.py
```

---

## Task 6: Exact-SHA Overlap and Relationship Expansion

**Files:**
- Modify: `scripts/yolo_lineage/datasets.py`
- Test: `tests/test_yolo_lineage_datasets.py`

- [ ] **Step 1: Add failing overlap/relationship tests**

```python
def test_exact_sha_not_stem_drives_overlap(tmp_path):
    # same stem/different bytes -> 0; different name/same bytes -> 1
    ...


def test_shared_dataset_reference_count_matches_assets(tmp_path):
    ...


def test_frozen_snapshot_is_separate_unless_semantically_identical(tmp_path):
    ...
```

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_datasets.py -q
```

- [ ] **Step 3: Implement exact-overlap and candidate relationship records**

Add `compute_exact_overlap(train_manifest, reference_manifest)`. Preserve positive observations even if a stricter missing-provenance blocker later controls final status. Expand active, frozen, ensemble, triggered-slice, single, and two-stage relationships. Frozen identity derives from source config SHA + local candidate ID.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_datasets.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/datasets.py tests/test_yolo_lineage_datasets.py
```

---

## Task 7: Adjudication and Allowed Uses

**Files:**
- Create: `scripts/yolo_lineage/adjudication.py`
- Test: `tests/test_yolo_lineage_adjudication.py`

- [ ] **Step 1: Write failing status tests**

Parametrize:

- complete + exact overlap 0 + source allowed + preregistered → eligible;
- complete + exact overlap > 0 → dev contaminated;
- complete + overlap 0 + dev-derived rule → independent-eval-only;
- missing/contradictory/mismatch/source unknown → provenance unknown;
- `local_best.f1=0.99` cannot override missing lineage;
- a bad registry candidate does not poison unrelated candidate statuses;
- compound inherits member blockers;
- two-stage candidate remains cross-ledger pending and cannot independent-eval this round;
- override evidence SHA mismatch means `unknown`, not trusted provenance.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_adjudication.py -q
```

- [ ] **Step 3: Implement adjudication**

Use fact axes and deterministic rule order from the spec. Store all `deciding_rules[]`, not just final one. Implement `allowed_uses` exactly:

```python
ALLOWED_USE_FIELDS = (
    "asset_recompute",
    "official_dev_diagnostic",
    "official_dev_engineering_comparison",
    "independent_eval",
    "promotion_candidate",
)
```

Registry verdict is summary only and never overrides independent per-candidate status.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_adjudication.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/adjudication.py tests/test_yolo_lineage_adjudication.py
```

---

## Task 8: Deterministic Outputs, Atomic Publication, and Verification

**Files:**
- Create: `scripts/yolo_lineage/outputs.py`
- Test: `tests/test_yolo_lineage_outputs.py`

- [ ] **Step 1: Write failing output tests**

Cover:

```python
def test_fingerprint_excludes_generated_at_and_output_location(): ...
def test_existing_final_or_partial_dir_refused_before_write(): ...
def test_invariant_failure_never_publishes_final_dir(): ...
def test_completed_lists_every_artifact_except_itself(): ...
def test_verify_detects_missing_extra_or_tampered_artifact(): ...
def test_verify_does_not_claim_external_authenticity_for_marker(): ...
```

Also validate schemas for all canonical sections and ensure report/CSVs are derived from canonical facts, not reparsed configs.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_outputs.py -q
```

- [ ] **Step 3: Implement output layer**

`publish_audit()` creates `<audit_id>.partial` exclusively, writes and fsyncs all files, verifies reconciliation, renames the whole directory to final, then atomically writes `COMPLETED.json`. Refuse output base if missing, not writable, forbidden, or reparse. Never overwrite. Use one canonical fingerprint function from `core.py` for discovery and audit fingerprints.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_outputs.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/yolo_lineage/outputs.py tests/test_yolo_lineage_outputs.py
```

---

## Task 9: CLI Orchestrator and Exit Codes

**Files:**
- Create: `scripts/audit_yolo_lineage.py`
- Test: `tests/test_yolo_lineage_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Test `run`, `--discovery-only`, `--skip-dhash`, `--verify-output`, and `--json`. Pin exit codes:

```text
0 = complete, no unknown/source-ineligible candidate
1 = complete package with unknown/source-ineligible candidate
2 = forbidden/safety path refusal, no final package
3 = policy/schema/conservation/output collision/internal failure, no final package
```

`--json` stdout is exactly the bytes of `summary.json` plus its single LF.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_cli.py -q
```

- [ ] **Step 3: Implement CLI in one file**

No separate runner module. CLI validates policy and output ancestry before mkdir. Audit ID validator:

```python
AUDIT_ID_RE = re.compile(r"^\d{8}_\d{6}_[0-9a-f]{8}$")
```

Default ID is local `YYYYMMDD_HHMMSS` plus `discovery_fingerprint[:8]`, where the prefix is explicitly assigned after discovery. If any input changes between discovery-only preflight and formal run, abort with exit 3 rather than silently reuse the ID.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_cli.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/audit_yolo_lineage.py tests/test_yolo_lineage_cli.py
```

---

## Task 10: End-to-End Synthetic Integration

**Files:**
- Create: `tests/test_yolo_lineage_integration.py`

- [ ] **Step 1: Write a fully synthetic end-to-end test**

Build two fake runs and two train datasets under `tmp_path`, plus fixed official dev images. One model has zero overlap; one shares exact bytes. Include a known fake `best.pt` byte string and assert streaming SHA. Include ensemble and two-stage config-only candidates.

Assert:

- all layers execute;
- no `.pt` is loaded;
- eligible/contaminated/unknown states are correct;
- post-adjudication reconciliation still conserves all discoveries;
- not-available references remain null and untouched;
- canonical output verifies;
- run twice with fixed clock/input facts gives identical fingerprint and fact sections.

- [ ] **Step 2: Verify RED or incomplete pipeline failure**

```bash
python -m pytest tests/test_yolo_lineage_integration.py -q
```

- [ ] **Step 3: Make only integration wiring fixes**

Do not add new behavior here; fix mismatched interfaces/order uncovered by the test.

- [ ] **Step 4: Run all lineage tests**

```bash
python -m pytest tests/test_yolo_lineage_*.py -q
```

Expected: all lineage tests pass.

- [ ] **Step 5: Review complete implementation diff**

```bash
git diff -- configs/yolo_lineage_audit.yaml scripts/yolo_lineage scripts/audit_yolo_lineage.py tests/test_yolo_lineage_*.py
```

---

## Task 11: Independent Integrity Snapshot Utility

**Files:**
- Create: `scripts/snapshot_yolo_lineage_integrity.py`
- Create: `tests/test_yolo_lineage_integrity.py`

- [ ] **Step 1: Write failing snapshot tests**

The read set must be explicit and label-free:

- protected repo files: `scripts/yolo_repro_db.py`, `configs/candidates_val.yaml`, all frozen YAMLs;
- declared historical weight/args/data/split-summary files;
- fixed official `fire_yolo/images/val` image bytes only;
- never labels, validation config, unavailable Indoor/D-Fire, or any forbidden pool.

Pin CSV columns:

```text
logical_id,kind,status,size,sha256
```

Add `test_generated_at_excluded_from_snapshot_fingerprint` and a monkeypatched test proving unavailable paths receive no `stat/open/iterdir` call.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_integrity.py -q
```

- [ ] **Step 3: Implement snapshot utility**

Use only stdlib and shared safety/core helpers. No model imports. Provide `snapshot` and `compare` subcommands; compare output columns:

```text
logical_id,kind,status,size_before,size_after,sha256_before,sha256_after
```

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_integrity.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/snapshot_yolo_lineage_integrity.py tests/test_yolo_lineage_integrity.py
```

---

## Task 12: Independent Output Reviewer

**Files:**
- Create: `scripts/review_yolo_lineage_audit.py`
- Test: `tests/test_yolo_lineage_integrity.py`

- [ ] **Step 1: Add failing independent-review tests**

Reviewer uses stdlib only. A static source assertion rejects these lines:

```python
"from scripts.yolo_lineage"
"import scripts.yolo_lineage"
```

Reviewer independently checks JSON parse, required top-level keys, status counts, reconciliation conservation, overlap-status/count semantics, candidate/member inheritance, output hashes, and no forbidden token in serialized path fields.

- [ ] **Step 2: Verify RED**

```bash
python -m pytest tests/test_yolo_lineage_integrity.py -q
```

- [ ] **Step 3: Implement reviewer**

It may duplicate small schema/invariant logic intentionally to avoid correlated implementation errors. It must not import production lineage modules or model libraries.

- [ ] **Step 4: Verify GREEN**

```bash
python -m pytest tests/test_yolo_lineage_integrity.py -q
```

- [ ] **Step 5: Review scoped diff**

```bash
git diff -- scripts/review_yolo_lineage_audit.py tests/test_yolo_lineage_integrity.py
```

---

## Task 13: Safe Compatibility Verification

**Files:** None unless a real regression is found.

- [ ] **Step 1: Run focused lineage suite**

```bash
python -m pytest tests/test_yolo_lineage_*.py -q
```

- [ ] **Step 2: Audit the project test collection before broad execution**

List collected tests without running them:

```bash
python -m pytest tests --collect-only -q
```

Review test names and existing sources for any test that loads `.pt`, invokes training/inference, or opens forbidden/unavailable pools. The existing suite is expected to use synthetic fixtures/skip heavy dependencies; if the review finds a real unsafe test, stop and run only the proven-safe subset rather than assuming full pytest is safe.

- [ ] **Step 3: Run current full safe test suite**

```bash
python scripts/run_unit_tests.py
```

Expected: all current safe tests pass; report actual passed/skipped counts.

- [ ] **Step 4: Verify historical asset registry remains intact**

```bash
python scripts/repro_check_yolo.py
```

Expected: exit 0, `checked: 28`, `ok: true`.

- [ ] **Step 5: Check formatting and workspace discipline**

```bash
git diff --check -- configs/yolo_lineage_audit.yaml scripts/yolo_lineage scripts/audit_yolo_lineage.py scripts/snapshot_yolo_lineage_integrity.py scripts/review_yolo_lineage_audit.py tests/test_yolo_lineage_*.py docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md
git status --porcelain=v1
git diff --cached --name-only
```

Expected: no new staged paths; unrelated dirty files untouched.

---

## Task 14: Controlled Real F-Drive Audit

**Files / outputs:**
- Heavy: `F:/AI/fire_project/audits/yolo_lineage/<audit_id>/`
- Temporary control: a new exclusive `F:/AI/fire_project/audits/yolo_lineage_control/<audit_id>/`

- [ ] **Step 1: Reserve a unique control directory safely**

Use a Python helper, not shell `mkdir` assumptions, to:

1. validate base roots are local F-drive paths, non-reparse, allowed, and writable;
2. create the control directory with `Path.mkdir(exist_ok=False)`;
3. refuse if any target final/partial/control directory already exists.

- [ ] **Step 2: Run discovery-only preflight and freeze fingerprint**

```bash
python scripts/audit_yolo_lineage.py \
  --policy configs/yolo_lineage_audit.yaml \
  --discovery-only \
  --json
```

Capture `discovery_fingerprint` once. Define:

```text
FP8 = discovery_fingerprint[0:8]
AUDIT_ID = local YYYYMMDD_HHMMSS + "_" + FP8
```

Validate with `^\d{8}_\d{6}_[0-9a-f]{8}$`. Save the exact fingerprint/input set in the control directory; formal run must abort if rediscovery differs.

- [ ] **Step 3: Capture pre-audit integrity and registry verification**

```bash
python scripts/snapshot_yolo_lineage_integrity.py snapshot \
  --policy configs/yolo_lineage_audit.yaml \
  --output <control>/pre_integrity.json
python scripts/repro_check_yolo.py > <control>/pre_repro.json
```

Require repro command exit 0 before continuing.

- [ ] **Step 4: Run formal audit**

```bash
python scripts/audit_yolo_lineage.py \
  --policy configs/yolo_lineage_audit.yaml \
  --audit-id <AUDIT_ID> \
  --expected-discovery-fingerprint <full fingerprint> \
  --output-dir F:/AI/fire_project/audits/yolo_lineage/<AUDIT_ID> \
  --json
```

Accept exit 0 or 1 as a completed evidence package. Exit 2/3 blocks acceptance and must be investigated; do not write status docs.

- [ ] **Step 5: Verify output independently**

```bash
python scripts/audit_yolo_lineage.py --verify-output <run_dir>
python scripts/review_yolo_lineage_audit.py <run_dir>
```

Both must pass.

- [ ] **Step 6: Capture post-audit integrity and compare**

```bash
python scripts/snapshot_yolo_lineage_integrity.py snapshot \
  --policy configs/yolo_lineage_audit.yaml \
  --output <control>/post_integrity.json
python scripts/snapshot_yolo_lineage_integrity.py compare \
  --before <control>/pre_integrity.json \
  --after <control>/post_integrity.json \
  --output <control>/integrity_compare.csv
python scripts/repro_check_yolo.py > <control>/post_repro.json
```

Require every protected row unchanged and post repro exit 0.

- [ ] **Step 7: Preserve evidence, do not clean it**

Record control/run paths in the light report. Do not delete historical outputs or overwrite prior audits.

---

## Task 15: Independent Result Review and Completeness Critic

**Files:** No production changes unless a verified defect is found.

- [ ] **Step 1: Review concrete factual invariants**

Inspect canonical JSON/CSVs for:

- discovered count conservation;
- every declared YOLO and orphan `best.pt` terminal state;
- every parsed training dataset manifest and reference count;
- fixed official 220 overlap measured by SHA only;
- Indoor/D-Fire unavailable as null, not zero;
- threshold/fusion/trigger/two-stage provenance evidence;
- Qwen exclusions/pending tags;
- allowed uses consistent with status.

- [ ] **Step 2: Run an adversarial multi-agent review**

Use a workflow with independent coverage, leakage, security, and schema reviewers. For each finding, require a concrete input/state → wrong result scenario and adversarial verification. Fix only confirmed issues via a new RED test first, then rerun Tasks 10–14 as needed.

- [ ] **Step 3: Run a completeness critic**

Ask what declared source, orphan subtree, shared dataset, dangling reference, or selection-provenance rule is missing. Any newly found item must become a discovery input or explicit exclusion; no silent omissions.

---

## Task 16: Lightweight Fact Report and Project Status Update

**Files:**
- Create: `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md`
- Modify: `docs/coordination/项目当前状态.md`
- Modify: `docs/coordination/项目执行计划.md`

- [ ] **Step 1: Write report from verified canonical facts only**

Required sections:

1. scope/safety statement;
2. audit ID, fingerprint, run/control paths, exit code;
3. discovery/model/candidate/dataset counts;
4. qualification table ordered by status and plan tier;
5. exact overlap findings;
6. dangling/orphan/missing evidence;
7. selection provenance and compound rules;
8. not-available references;
9. integrity verification and test evidence;
10. what this audit does not prove;
11. exact next eligible B-tier read-only re-evaluation queue.

- [ ] **Step 2: Update current status**

Mark lineage item complete only if the report and reviewer pass. Re-rank next work to B-tier read-only evaluation for candidates with `allowed_uses.official_dev_engineering_comparison=true`; provenance-unknown candidates stay blocked.

- [ ] **Step 3: Append plan status section**

Append a new `§10.19` (or next available section) with facts only. Explicitly preserve the 0.9745 leakage invalidation and state no blind/lockbox/OpenFire access occurred.

- [ ] **Step 4: Review docs diff**

```bash
git diff -- docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md docs/coordination/项目当前状态.md docs/coordination/项目执行计划.md
```

---

## Task 17: Final Verification

- [ ] **Step 1: Re-run lineage tests**

```bash
python -m pytest tests/test_yolo_lineage_*.py -q
```

- [ ] **Step 2: Re-run current safe project suite**

```bash
python scripts/run_unit_tests.py
```

- [ ] **Step 3: Re-run historical asset check**

```bash
python scripts/repro_check_yolo.py
```

Expected: 28/28 and `ok: true`.

- [ ] **Step 4: Re-run output and independent review**

```bash
python scripts/audit_yolo_lineage.py --verify-output <run_dir>
python scripts/review_yolo_lineage_audit.py <run_dir>
```

- [ ] **Step 5: Verify dirty workspace discipline**

Compare `git status --porcelain=v1` and `git diff --cached --name-only` against the pre-task baseline. Only task whitelist files may be newly changed; no staged paths may be added.

- [ ] **Step 6: Report evidence honestly**

State actual test counts, exit codes, candidate status counts, audit/control paths, confirmed blockers, and skipped/unavailable references. Do not claim completion if any completion marker, reviewer, integrity compare, or 28/28 check failed.
