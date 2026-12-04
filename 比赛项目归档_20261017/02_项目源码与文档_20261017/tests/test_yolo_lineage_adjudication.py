"""Unit tests for scripts.yolo_lineage.adjudication (Layer E).

These tests cover the v1 contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §8
(candidate eligibility / allowed_uses / composite inheritance /
registry fail-closed semantics).

The adjudication module is pure-stdlib; it does NOT touch the
filesystem, does NOT hash bytes, and never imports torch /
ultralytics / transformers / PIL.

Core contract:

  * status enum (canonical, exactly four values):
        eligible_engineering_dev
        dev_contaminated
        independent_eval_only
        provenance_unknown
  * precedence ordering (strictest-wins):
        dev_contaminated > provenance_unknown > independent_eval_only
                          > eligible_engineering_dev
  * allowed_uses defaults per spec §8.4:
        eligible_engineering_dev -> all True (promotion_candidate gated
                                     by per-model promotion gate)
        independent_eval_only    -> independent_eval=True, others False
        dev_contaminated         -> asset_recompute=True, independent_eval=True,
                                     official_dev_* all False, promotion False
        provenance_unknown       -> all False except asset_recompute
  * tag floor: any model carrying a tag in
        {leaky_historical, preserve_for_independent_reevaluation,
         dev_overlap_contaminated}
    floors the model status to ``dev_contaminated`` and
    ``preserved_as_historical_leakage_inheritance_prohibited=True``.
  * lineage_completeness is derived from required-field parse_status:
    a missing / invalid required field forces provenance_unknown.
  * selection_provenance enum load: from policy's
    ``selection_provenance_overrides`` keyed by ``candidate_selector``;
    unknown selectors fall back to ``"unknown"`` (which then forces
    ``provenance_unknown``).
  * two_stage prototype: ``cross_ledger_audit_pending=True`` and the
    YOLO proposal asset alone determines the composite status;
    ``allowed_uses.independent_eval=False`` is forced.

These tests are strict-TDD: they RED until ``adjudication.py`` is
implemented per the contract above.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Canonical four-value status enum
# ---------------------------------------------------------------------------


CANONICAL_STATUSES = frozenset({
    "eligible_engineering_dev",
    "dev_contaminated",
    "independent_eval_only",
    "provenance_unknown",
})

CANONICAL_ALLOWED_USES = frozenset({
    "asset_recompute",
    "official_dev_diagnostic",
    "official_dev_engineering_comparison",
    "independent_eval",
    "promotion_candidate",
})


# ---------------------------------------------------------------------------
# Helpers — minimal model / candidate payloads used across tests
# ---------------------------------------------------------------------------


def _model(
    *,
    asset_id: str = "asset_a",
    overlap_count: int = 0,
    overlap_status: str = "measured",
    selection_provenance: str = "preregistered",
    lineage_complete: bool = True,
    registered_sha_match: str = "matched",
    source_allowed: bool = True,
    required_field_missing: bool = False,
    tag: str | None = None,
    local_best_f1: float | None = None,
    promotion_eligible: bool = True,
) -> dict[str, Any]:
    """Construct a minimal model payload matching the B (asset) shape the
    adjudicator consumes."""
    params: dict[str, dict[str, str]] = {}
    fields = ("seed", "model", "data", "epochs", "batch", "imgsz",
              "optimizer", "lr0", "lrf", "workers", "deterministic",
              "cos_lr")
    for name in fields:
        if required_field_missing and name == "model":
            params[name] = {"value": None, "parse_status": "missing"}
        else:
            params[name] = {"value": "any", "parse_status": "present"}

    model: dict[str, Any] = {
        "asset_id": asset_id,
        "registered_sha_match": registered_sha_match,
        "training_params": params,
        "overlap_results": [
            {
                "reference_id": "fixed_official_220",
                "status": overlap_status,
                "count": overlap_count if overlap_status == "measured" else None,
                "reason": None if overlap_status == "measured" else
                          ("dfire_control_not_available"
                           if overlap_status == "not_available"
                           else "evidence_missing"),
            },
        ],
        "selection_provenance": selection_provenance,
        "lineage_completeness": "complete" if lineage_complete else "incomplete",
        "source_eligibility": ("eligible" if source_allowed else "ineligible"),
        "allowed_uses": None,  # adjudicator fills this in
    }
    if tag is not None:
        model["tag"] = tag
    if local_best_f1 is not None:
        model["local_best"] = {"f1": local_best_f1}
    if not promotion_eligible:
        model["promotion_eligible"] = False
    return model


def _policy_overrides(
    selection_provenance: str = "preregistered",
    candidate_selector: str = "model_a",
) -> list[dict[str, Any]]:
    """Build a minimal ``selection_provenance_overrides`` list.

    Defaults to ``preregistered`` for ``candidate_selector='model_a'`` —
    the most common path. Tests that need a different provenance or
    selector pass the keyword args explicitly, and the adjudication
    helper below threads them through to build a per-test policy.
    """
    return [
        {
            "candidate_selector": candidate_selector,
            "value": selection_provenance,
            "evidence_ref": "docs/refs/prov.md",
            "evidence_sha256": "a" * 64,
        },
    ]  # noqa: E501


def _adjudicate_single(
    *,
    model: dict[str, Any] | None = None,
    overlap_count: int = 0,
    overlap_status: str = "measured",
    selection_provenance: str | None = None,
    is_ensemble: bool = False,
    member_models: list[dict[str, Any]] | None = None,
    tag: str | None = None,
    mode: str = "single",
    lineage_complete: bool = True,
    registered_sha_match: str = "matched",
    source_allowed: bool = True,
    required_field_missing: bool = False,
    policy_overrides: list[dict[str, Any]] | None = None,
    candidate_selector: str | None = None,
    is_two_stage: bool = False,
    missing_role_warnings: list[dict[str, Any]] | None = None,
    promotion_eligible: bool = True,
) -> dict[str, Any]:
    """Invoke the adjudicator over a single (or ensemble) candidate.

    The function imports from ``scripts.yolo_lineage.adjudication`` lazily
    so the import-time failure surfaces as a clean RED (missing module /
    missing symbol) instead of polluting every test with an
    ``ImportError``-as-collection-error.
    """
    from scripts.yolo_lineage import adjudication

    if model is None:
        model = _model(
            asset_id="asset_a",
            overlap_count=overlap_count,
            overlap_status=overlap_status,
            selection_provenance=selection_provenance or "preregistered",
            lineage_complete=lineage_complete,
            registered_sha_match=registered_sha_match,
            source_allowed=source_allowed,
            required_field_missing=required_field_missing,
            tag=tag,
            promotion_eligible=promotion_eligible,
        )
    else:
        model = dict(model)
        if selection_provenance is not None:
            model["selection_provenance"] = selection_provenance
        if tag is not None:
            model["tag"] = tag
        if not promotion_eligible:
            model["promotion_eligible"] = False

    registry_candidate: dict[str, Any] = {
        "candidate_id": "model_a" if candidate_selector is None else candidate_selector,
        "mode": ("two_stage" if is_two_stage else mode),
    }
    if candidate_selector is not None:
        registry_candidate["candidate_id"] = candidate_selector

    # Build the per-call policy: tests that pass an explicit
    # ``selection_provenance`` want the policy_override to reflect
    # that value, not the default "preregistered".
    effective_selector = candidate_selector or "model_a"
    effective_provenance = (
        selection_provenance if selection_provenance is not None
        else "preregistered"
    )
    effective_policy = policy_overrides or _policy_overrides(
        selection_provenance=effective_provenance,
        candidate_selector=effective_selector,
    )

    if is_ensemble:
        # member_models are the per-member adjudicated statuses; we
        # expand the ensemble by passing member_models through
        # ``adjudicate_member`` ourselves and let the registry composes
        # them.
        members = member_models or [model]
        return adjudication.adjudicate_registry(
            registry_candidates=[
                {
                    "candidate_id": registry_candidate["candidate_id"],
                    "mode": "ensemble",
                    "members": members,
                }
            ],
            policy={"selection_provenance_overrides": effective_policy},
        )

    if is_two_stage:
        # Two-stage: the registry carries the proposal asset (model);
        # the qwen_verifier is config-only and must not change the
        # status on its own.
        return adjudication.adjudicate_registry(
            registry_candidates=[
                {
                    "candidate_id": registry_candidate["candidate_id"],
                    "mode": "two_stage",
                    "stage_one": {"proposal_model": model},
                    "missing_role_warnings": missing_role_warnings or [],
                }
            ],
            policy={"selection_provenance_overrides": effective_policy},
        )

    # single-candidate path: always go through adjudicate_registry
    # so the helper uniformly returns a registry envelope, letting the
    # same assertion helpers work for both single and ensemble cases.
    return adjudication.adjudicate_registry(
        registry_candidates=[
            {
                "candidate_id": registry_candidate["candidate_id"],
                "mode": mode,
                "model": model,
                "missing_role_warnings": missing_role_warnings or [],
            }
        ],
        policy={"selection_provenance_overrides": effective_policy},
    )


def _training_params_present(extra: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Return the canonical 12-field training_params block with every
    required field reporting ``parse_status='present'``.

    Inline ad-hoc fixtures used elsewhere in this file only carry a
    ``model`` slot; this helper lifts them to the canonical minimum so
    the lineage-complete gate from §8.1 accepts them. Callers that
    need an invalid field can override via *extra*.
    """
    names = (
        "seed", "model", "data", "epochs", "batch", "imgsz",
        "optimizer", "lr0", "lrf", "workers", "deterministic",
        "cos_lr",
    )
    out: dict[str, dict[str, Any]] = {
        name: {"value": "any", "parse_status": "present"} for name in names
    }
    if extra:
        for k, v in extra.items():
            out[k] = v
    return out


def _d(row: dict[str, Any]) -> dict[str, Any]:
    """Return the first per-candidate verdict from a registry envelope.

    "adjudicate_registry" returns a {"registry_verdict": ..., "candidates": [...]} shape;
    this helper unpacks the single-entry case. Direct
    "adjudicate_candidate" callers receive a flat dict — we return it
    as-is so the same helpers work for both shapes.
    """
    if isinstance(row, dict) and "candidates" in row:
        return row["candidates"][0]
    return row


# ---------------------------------------------------------------------------
# 1. Canonical status enum
# ---------------------------------------------------------------------------


def test_status_uses_strictest_precedence_ordering() -> None:
    """The strictest-wins precedence must hold for ALL four canonical
    statuses when paired with a weaker status. The function never
    silently demotes the strictest member."""
    a = _adjudicate_single(
        selection_provenance="preregistered",
        overlap_count=0,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    assert _d(a)["status"] == "eligible_engineering_dev"

    # Each stricter status dominates eligible_engineering_dev.
    contaminated = _adjudicate_single(
        selection_provenance="preregistered",
        overlap_count=1,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    assert _d(contaminated)["status"] == "dev_contaminated"

    unknown = _adjudicate_single(
        required_field_missing=True,  # forces provenance_unknown
        selection_provenance="preregistered",
        overlap_count=0,
        lineage_complete=False,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    assert _d(unknown)["status"] == "provenance_unknown"

    indep_only = _adjudicate_single(
        selection_provenance="dev_derived",
        overlap_count=0,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    assert _d(indep_only)["status"] == "independent_eval_only"


def test_status_never_returns_unknown_for_canonical_inputs() -> None:
    """With all evidence consistent (no required-field missing, source
    allowed, overlap zero, selection preregistered) the function MUST
    return one of the four canonical statuses — never a free-form string."""
    a = _adjudicate_single()
    status = _d(a)["status"]
    assert status in CANONICAL_STATUSES, (
        f"adjudicate produced non-canonical status: {status!r}"
    )


def test_allow_uses_keys_are_exact() -> None:
    """The allowed_uses dict must contain exactly the five spec keys —
    no extras, no missing — regardless of the status."""
    for sp, exp_status in (
        ("preregistered", "eligible_engineering_dev"),
        ("dev_derived", "independent_eval_only"),
    ):
        result = _adjudicate_single(selection_provenance=sp)
        verdict = _d(result)
        assert verdict["status"] == exp_status
        keys = set(verdict["allowed_uses"].keys())
        assert keys == CANONICAL_ALLOWED_USES, (
            f"allowed_uses keys mismatch for {exp_status}: "
            f"got {sorted(keys)}, expected {sorted(CANONICAL_ALLOWED_USES)}"
        )


# ---------------------------------------------------------------------------
# 2. Eligible engineering dev: clean, preregistered, zero overlap
# ---------------------------------------------------------------------------


def test_eligible_when_complete_zero_overlap_preregistered() -> None:
    """A clean candidate — zero overlap, all params present, source
    allowed, threshold provenance preregistered — is eligible."""
    result = _adjudicate_single(
        selection_provenance="preregistered",
        overlap_count=0,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "eligible_engineering_dev"
    au = verdict["allowed_uses"]
    # Per spec §8.4 table: eligible_engineering_dev => all True,
    # promotion_candidate still True at the allowed_uses layer
    # (a separate ``promotion_eligible`` model gate may override this
    # downstream — see test below).
    assert au == {
        "asset_recompute": True,
        "official_dev_diagnostic": True,
        "official_dev_engineering_comparison": True,
        "independent_eval": True,
        "promotion_candidate": True,
    }


def test_promotion_candidate_gate_downgrades_when_promotion_blocked() -> None:
    """Even when eligible_engineering_dev, a model-level
    ``promotion_eligible=False`` MUST force ``promotion_candidate=False``
    in allowed_uses. The other four uses remain True."""
    result = _adjudicate_single(
        selection_provenance="preregistered",
        overlap_count=0,
        lineage_complete=True,
        source_allowed=True,
        promotion_eligible=False,
    )
    verdict = _d(result)
    assert verdict["status"] == "eligible_engineering_dev"
    au = verdict["allowed_uses"]
    assert au["promotion_candidate"] is False
    assert au["asset_recompute"] is True
    assert au["official_dev_diagnostic"] is True
    assert au["official_dev_engineering_comparison"] is True
    assert au["independent_eval"] is True


# ---------------------------------------------------------------------------
# 3. Dev-contaminated: any positive overlap
# ---------------------------------------------------------------------------


def test_dev_contaminated_when_overlap_positive() -> None:
    """A positive train-dev SHA intersection forces dev_contaminated,
    even when everything else is clean."""
    result = _adjudicate_single(
        selection_provenance="preregistered",
        overlap_count=1,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "dev_contaminated"
    au = verdict["allowed_uses"]
    assert au == {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": True,
        "promotion_candidate": False,
    }


# ---------------------------------------------------------------------------
# 4. Provenance unknown: missing evidence or dev_derived-ish leak
# ---------------------------------------------------------------------------


def test_independent_eval_only_when_dev_derived_rule() -> None:
    """A candidate with zero overlap but ``selection_provenance='dev_derived'``
    is ``independent_eval_only`` — the rule itself was formed using the
    dev pool, so the candidate must not be used as engineering evidence
    on the dev pool, but is still usable for independent evaluation."""
    result = _adjudicate_single(
        selection_provenance="dev_derived",
        overlap_count=0,
        lineage_complete=True,
        registered_sha_match="matched",
        source_allowed=True,
        promotion_eligible=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "independent_eval_only"
    au = verdict["allowed_uses"]
    assert au == {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": True,
        "promotion_candidate": False,
    }


def test_provenance_unknown_when_required_evidence_missing() -> None:
    """Missing a required training-param (e.g. ``model``) raises the
    lineage-completeness gate, forcing ``provenance_unknown``. The
    ``allowed_uses.promotion_candidate`` MUST be False (the spec
    contract) — the function MUST NOT silently promote."""
    result = _adjudicate_single(
        required_field_missing=True,
        selection_provenance="preregistered",
        overlap_count=0,
        source_allowed=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "provenance_unknown"
    au = verdict["allowed_uses"]
    # per spec §8.4 table: provenance_unknown => asset_recompute only
    assert au == {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": False,
        "promotion_candidate": False,
    }


def test_provenance_unknown_when_source_ineligible() -> None:
    """An ineligible source forces provenance_unknown regardless of
    overlap and provenance (no eligible use)."""
    result = _adjudicate_single(
        selection_provenance="preregistered",
        source_allowed=False,
        overlap_count=0,
        lineage_complete=True,
        registered_sha_match="matched",
        promotion_eligible=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "provenance_unknown"
    assert verdict["allowed_uses"]["promotion_candidate"] is False


def test_provenance_unknown_when_registered_sha_mismatch() -> None:
    """A ``registered_sha_match='mismatch'`` is itself a contradiction
    between declared and observed, so the status floors to
    provenance_unknown."""
    result = _adjudicate_single(
        selection_provenance="preregistered",
        registered_sha_match="mismatch",
        overlap_count=0,
        lineage_complete=True,
        source_allowed=True,
    )
    verdict = _d(result)
    assert verdict["status"] == "provenance_unknown"


def test_local_best_f1_does_not_override_lineage() -> None:
    """Even if ``local_best.f1=0.99`` is reported on the model, a missing
    training param still floors the status to ``provenance_unknown``.
    Local best F1 is a diagnostic field only — it must never override
    the lineage gate."""
    model = _model(
        required_field_missing=True,
        overlap_count=0,
        source_allowed=True,
        registered_sha_match="matched",
        lineage_complete=False,
        selection_provenance="preregistered",
        local_best_f1=0.99,
    )
    result = _adjudicate_single(model=model)
    verdict = _d(result)
    assert verdict["status"] == "provenance_unknown"
    # And it must NEVER be eligible_engineering_dev.
    assert verdict["status"] != "eligible_engineering_dev"


# ---------------------------------------------------------------------------
# 5. Tag floor: historical-leakage inheritance
# ---------------------------------------------------------------------------


def test_tag_floor_forces_dev_contaminated_and_records_inheritance_prohibited() -> None:
    """Models tagged ``leaky_historical`` (or any of the spec floor
    tags) force ``dev_contaminated`` and the verdict MUST advertise
    ``preserved_as_historical_leakage_inheritance_prohibited=True`` so
    a downstream reader never auto-promotes the model on the strength
    of clean asset facts alone."""
    for tag in ("leaky_historical",
                "preserve_for_independent_reevaluation",
                "dev_overlap_contaminated"):
        result = _adjudicate_single(
            tag=tag,
            selection_provenance="preregistered",
            overlap_count=0,
            lineage_complete=True,
            registered_sha_match="matched",
            source_allowed=True,
            promotion_eligible=True,
        )
        verdict = _d(result)
        assert verdict["status"] == "dev_contaminated", (
            f"tag={tag!r} should floor status to dev_contaminated; "
            f"got {verdict['status']!r}"
        )
        assert verdict.get(
            "preserved_as_historical_leakage_inheritance_prohibited"
        ) is True


# ---------------------------------------------------------------------------
# 6. Composite candidates — strictest member wins
# ---------------------------------------------------------------------------


def test_compound_candidate_strictest_member_inherits() -> None:
    """Ensemble members follow the strictest-wins rule:

      * one eligible + one provenance_unknown => provenance_unknown
      * one dev_contaminated + one eligible   => dev_contaminated
      * pure two_stage                       => cross_ledger_audit_pending
        stays True and allowed_uses.independent_eval is False, regardless
        of the YOLO proposal asset status.
    """
    eligible = {
        "asset_id": "asset_eligible",
        "registered_sha_match": "matched",
        "training_params": _training_params_present(),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "measured",
             "count": 0,
             "reason": None},
        ],
        "selection_provenance": "preregistered",
        "lineage_completeness": "complete",
        "source_eligibility": "eligible",
    }
    unknown = {
        "asset_id": "asset_unknown",
        "registered_sha_match": "mismatch",
        "training_params": _training_params_present({"model": {"value": "yolov8n", "parse_status": "invalid"}}),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "unknown",
             "count": None,
             "reason": "evidence_missing"},
        ],
        "selection_provenance": "unknown",
        "lineage_completeness": "incomplete",
        "source_eligibility": "ineligible",
    }
    contaminated = {
        "asset_id": "asset_contam",
        "registered_sha_match": "matched",
        "training_params": _training_params_present(),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "measured",
             "count": 1,
             "reason": None},
        ],
        "selection_provenance": "preregistered",
        "lineage_completeness": "complete",
        "source_eligibility": "eligible",
    }

    # eligible + provenance_unknown -> provenance_unknown
    mixed1 = _adjudicate_single(
        is_ensemble=True,
        member_models=[eligible, unknown],
    )
    assert _d(mixed1)["status"] == "provenance_unknown"

    # dev_contaminated + eligible -> dev_contaminated
    mixed2 = _adjudicate_single(
        is_ensemble=True,
        member_models=[eligible, contaminated],
    )
    assert _d(mixed2)["status"] == "dev_contaminated"

    # two_stage stays cross_ledger_audit_pending=True and
    # independent_eval=False even on a clean YOLO proposal asset.
    two_stage = _adjudicate_single(
        is_two_stage=True,
        model=eligible,
    )
    verdict_ts = _d(two_stage)
    assert verdict_ts["cross_ledger_audit_pending"] is True
    assert verdict_ts["allowed_uses"]["independent_eval"] is False


# ---------------------------------------------------------------------------
# 7. Registry fail-closed without poisoning peers
# ---------------------------------------------------------------------------


def test_bad_registry_candidate_does_not_poison_others() -> None:
    """A registry containing one provenance_unknown candidate and one
    eligible candidate MUST emit two independent candidate rows. The
    eligible one stays ``eligible_engineering_dev``. The registry
    verdict is summary-only and may flip to ``fail_closed`` without
    overwriting the eligible candidate's per-row status."""
    from scripts.yolo_lineage import adjudication

    eligible_payload = {
        "asset_id": "asset_e",
        "registered_sha_match": "matched",
        "training_params": _training_params_present(),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "measured",
             "count": 0,
             "reason": None},
        ],
        "selection_provenance": "preregistered",
        "lineage_completeness": "complete",
        "source_eligibility": "eligible",
    }
    unknown_payload = {
        "asset_id": "asset_u",
        "registered_sha_match": "mismatch",
        "training_params": _training_params_present({"model": {"value": "yolov8n", "parse_status": "invalid"}}),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "unknown",
             "count": None,
             "reason": "evidence_missing"},
        ],
        "selection_provenance": "unknown",
        "lineage_completeness": "incomplete",
        "source_eligibility": "unknown",
    }

    policy = {
        "selection_provenance_overrides": [
            {
                "candidate_selector": "model_good",
                "value": "preregistered",
                "evidence_ref": "docs/refs/good.md",
                "evidence_sha256": "1" * 64,
            },
            {
                "candidate_selector": "model_bad",
                "value": "unknown",
                "evidence_ref": "docs/refs/bad.md",
                "evidence_sha256": "2" * 64,
            },
        ]
    }

    result = adjudication.adjudicate_registry(
        registry_candidates=[
            {
                "candidate_id": "model_good",
                "mode": "single",
                "model": eligible_payload,
                "missing_role_warnings": [],
            },
            {
                "candidate_id": "model_bad",
                "mode": "single",
                "model": unknown_payload,
                "missing_role_warnings": [],
            },
        ],
        policy=policy,
    )

    rows = {row["candidate_id"]: row for row in result["candidates"]}

    # Two independent rows.
    assert set(rows.keys()) == {"model_good", "model_bad"}

    # Eligible candidate keeps its verdict (NOT demoted by the bad peer).
    assert rows["model_good"]["status"] == "eligible_engineering_dev"
    assert rows["model_good"]["allowed_uses"]["promotion_candidate"] is True

    # The bad candidate is provenance_unknown.
    assert rows["model_bad"]["status"] == "provenance_unknown"

    # Registry verdict aggregates into fail_closed (one provenance_unknown
    # member is enough) without overwriting individual statuses.
    assert result["registry_verdict"] == "fail_closed"


# ---------------------------------------------------------------------------
# 8. Missing-role warnings are per-relationship, not status blockers
# ---------------------------------------------------------------------------


def test_missing_role_warning_does_not_poison_member() -> None:
    """A ``missing_role_warning`` (e.g. ``trigger_model`` absent on a
    ``triggered_slice`` candidate) is a per-relationship diagnostic; the
    missing role does NOT collapse the candidate to provenance_unknown
    when every asset row is otherwise eligible. The candidate must
    keep its eligible status."""
    from scripts.yolo_lineage import adjudication

    eligible_payload = {
        "asset_id": "asset_eligible",
        "registered_sha_match": "matched",
        "training_params": _training_params_present(),
        "overlap_results": [
            {"reference_id": "fixed_official_220",
             "status": "measured",
             "count": 0,
             "reason": None},
        ],
        "selection_provenance": "preregistered",
        "lineage_completeness": "complete",
        "source_eligibility": "eligible",
    }

    result = adjudication.adjudicate_registry(
        registry_candidates=[
            {
                "candidate_id": "model_slice",
                "mode": "triggered_slice",
                "members": [eligible_payload],
                "missing_role_warnings": [
                    {"role": "trigger_model", "missing": True},
                ],
            },
        ],
        policy={"selection_provenance_overrides": [
            {
                "candidate_selector": "model_slice",
                "value": "preregistered",
                "evidence_ref": "docs/refs/slice.md",
                "evidence_sha256": "3" * 64,
            }
        ]},
    )

    row = result["candidates"][0]
    # The missing_role_warning is reported but does NOT poison the
    # member's eligible status. The candidate status reflects the
    # STRICTEST member status — eligible stays eligible.
    assert row["status"] == "eligible_engineering_dev"
    assert row["allowed_uses"]["promotion_candidate"] is True


# ---------------------------------------------------------------------------
# 9. Regression coverage for fail-closed gate propagation
# ---------------------------------------------------------------------------


def test_status_precedence_lineage_gap_dominates_overlap() -> None:
    """Unknown provenance outranks a simultaneously measured dev overlap."""
    model = _model(
        overlap_count=3,
        required_field_missing=True,
        source_allowed=True,
    )
    model["source_eligibility"] = "unknown"

    verdict = _d(_adjudicate_single(model=model))

    assert verdict["status"] == "provenance_unknown"
    assert verdict["allowed_uses"]["promotion_candidate"] is False
    assert verdict["allowed_uses"]["independent_eval"] is False


def test_promotion_eligible_string_false_is_respected() -> None:
    """Promotion gates use strict boolean-like parsing, not truthiness."""
    expected = (
        ("false", False),
        (0, False),
        (True, True),
    )
    for raw_value, expected_allowed in expected:
        model = _model()
        model["promotion_eligible"] = raw_value

        verdict = _d(_adjudicate_single(model=model))

        assert verdict["status"] == "eligible_engineering_dev"
        assert verdict["allowed_uses"]["promotion_candidate"] is expected_allowed


def test_ensemble_member_selection_provenance_is_preserved() -> None:
    """Candidate policy cannot erase stricter member selection provenance."""
    from scripts.yolo_lineage import adjudication

    member_a = _model(asset_id="member_a", selection_provenance="preregistered")
    member_b = _model(asset_id="member_b", selection_provenance="dev_derived")
    candidate_override = _policy_overrides(
        selection_provenance="preregistered",
        candidate_selector="ensemble_a",
    )

    result = adjudication.adjudicate_registry(
        registry_candidates=[{
            "candidate_id": "ensemble_a",
            "mode": "ensemble",
            "members": [member_a, member_b],
        }],
        policy={"selection_provenance_overrides": candidate_override},
    )
    verdict = _d(result)

    assert verdict["selection_provenance"] == "dev_derived"
    assert verdict["status"] == "independent_eval_only"
    assert verdict["allowed_uses"]["promotion_candidate"] is False

    # A per-member override is resolved for that member before the ensemble
    # takes the strictest provenance; an unrelated candidate-level default
    # does not replace it.
    member_b["selection_provenance"] = "preregistered"
    per_member_overrides = candidate_override + _policy_overrides(
        selection_provenance="reconstructed",
        candidate_selector="member_b",
    )
    overridden = adjudication.adjudicate_registry(
        registry_candidates=[{
            "candidate_id": "ensemble_a",
            "mode": "ensemble",
            "members": [member_a, member_b],
        }],
        policy={"selection_provenance_overrides": per_member_overrides},
    )
    overridden_verdict = _d(overridden)
    assert overridden_verdict["selection_provenance"] == "reconstructed"
    assert overridden_verdict["status"] == "independent_eval_only"
    assert overridden_verdict["allowed_uses"]["promotion_candidate"] is False


def test_train_dev_overlap_emits_not_available_when_unmeasured() -> None:
    """Reference status is read before count when deriving the overlap axis."""
    unavailable = _model(overlap_status="not_available")
    unavailable["overlap_results"][0]["count"] = 9
    unavailable_verdict = _d(_adjudicate_single(model=unavailable))
    assert unavailable_verdict["train_dev_overlap"] == "not_available"

    measured_zero = _model(overlap_status="measured", overlap_count=0)
    measured_positive = _model(overlap_status="measured", overlap_count=2)
    assert _d(_adjudicate_single(model=measured_zero))["train_dev_overlap"] == "zero"
    assert _d(_adjudicate_single(model=measured_positive))["train_dev_overlap"] == "positive"


def test_pure_yolo_candidate_emits_verifier_status_not_applicable() -> None:
    """Verifier state distinguishes pure YOLO from two-stage prototypes."""
    from scripts.yolo_lineage import adjudication

    proposal = _model(asset_id="proposal")
    policy = {
        "selection_provenance_overrides": [
            *_policy_overrides(candidate_selector="pure_yolo"),
            *_policy_overrides(candidate_selector="two_stage_missing"),
            *_policy_overrides(candidate_selector="two_stage_present"),
        ],
    }
    missing_warning = {"role": "qwen_verifier_config", "missing": True}
    result = adjudication.adjudicate_registry(
        registry_candidates=[
            {
                "candidate_id": "pure_yolo",
                "mode": "single",
                "model": proposal,
            },
            {
                "candidate_id": "two_stage_missing",
                "mode": "two_stage",
                "stage_one": {"proposal_model": proposal},
                "missing_role_warnings": [missing_warning],
            },
            {
                "candidate_id": "two_stage_present",
                "mode": "two_stage",
                "stage_one": {"proposal_model": proposal},
                "stage_two": {
                    "qwen_verifier": {"config_path": "configs/qwen.yaml"},
                },
            },
        ],
        policy=policy,
    )
    rows = {row["candidate_id"]: row for row in result["candidates"]}

    assert rows["pure_yolo"]["verifier_status"] == "not_applicable"
    assert rows["pure_yolo"]["cross_ledger_audit_pending"] is False
    assert rows["two_stage_missing"]["verifier_status"] == "incomplete"
    assert rows["two_stage_missing"]["cross_ledger_audit_pending"] is True
    assert missing_warning in rows["two_stage_missing"]["missing_role_warnings"]
    assert rows["two_stage_present"]["verifier_status"] == "present"
    assert rows["two_stage_present"]["cross_ledger_audit_pending"] is True


def test_promotion_eligible_propagates_to_ensemble_and_gate() -> None:
    """A false-like member gate blocks promotion for the whole ensemble."""
    member_a = _model(asset_id="member_a")
    member_b = _model(asset_id="member_b")
    member_b["promotion_eligible"] = "false"

    verdict = _d(_adjudicate_single(
        is_ensemble=True,
        member_models=[member_a, member_b],
    ))

    assert verdict["status"] == "eligible_engineering_dev"
    assert verdict["allowed_uses"]["promotion_candidate"] is False
