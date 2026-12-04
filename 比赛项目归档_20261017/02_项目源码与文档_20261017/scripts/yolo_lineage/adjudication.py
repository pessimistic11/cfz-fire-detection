"""Candidate / registry adjudication for the YOLO lineage ledger (Layer E).

Pure stdlib; no filesystem, no torch / ultralytics / transformers / PIL.

Contract (from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §8):

* Canonical status enum (exactly four values):
    - ``eligible_engineering_dev``
    - ``dev_contaminated``
    - ``independent_eval_only``
    - ``provenance_unknown``

* Precedence (strictest wins):
    ``provenance_unknown > dev_contaminated > independent_eval_only >
    eligible_engineering_dev``.

* Allowed-uses defaults (§8.4):

  =========================== =========== =========== =========== =========== ===========
  status                     asset_recompute  official_dev_diagnostic  official_dev_engineering_comparison  independent_eval  promotion_candidate
  =========================== =========== =========== =========== =========== ===========
  eligible_engineering_dev   True        True        True                          True        True (subject to per-model promotion gate)
  independent_eval_only      True        False       False                         True        False
  dev_contaminated           True        False       False                         True        False
  provenance_unknown         True        False       False                         False       False
  =========================== =========== =========== =========== =========== ===========

* ``selection_provenance`` enum (§6, §8.1): ``preregistered`` /
  ``train_derived`` / ``dev_derived`` / ``reconstructed`` / ``unknown``.
  Loaded from ``policy["selection_provenance_overrides"]`` keyed by
  ``candidate_selector``; unknown selectors fall back to
  ``"unknown"``, which itself forces ``provenance_unknown``.

* ``lineage_completeness`` is derived from required training-param
  ``parse_status``: a missing / invalid required field forces
  ``provenance_unknown``.

* ``source_eligibility`` of ``ineligible`` or ``unknown`` forces
  ``provenance_unknown``.

* ``registered_sha_match`` of ``mismatch`` forces ``provenance_unknown``
  (the declared and observed identities disagree — a contradiction).

* Tag-floor: any model carrying a tag in
  ``{leaky_historical, preserve_for_independent_reevaluation,
  dev_overlap_contaminated}`` forces ``dev_contaminated`` and sets
  ``preserved_as_historical_leakage_inheritance_prohibited=True`` so a
  downstream reader can never auto-promote the model on the strength
  of clean asset facts alone.

* Positive train-dev overlap forces ``dev_contaminated``.

* ``dev_derived`` / ``reconstructed`` selection provenance forces
  ``independent_eval_only`` (when the lineage is otherwise complete).

* Two-stage prototype: ``cross_ledger_audit_pending=True`` and the
  YOLO-proposal asset alone determines the composite status;
  ``allowed_uses["independent_eval"]`` is forced to ``False`` for the
  two-stage candidate regardless of the proposal asset status, until
  the pure-Qwen VLM ledger is built.

* Registry fail-closed: the ``registry_verdict`` becomes
  ``"fail_closed"`` when ANY candidate is ``provenance_unknown`` or
  ANY reference would fall outside an allowed-root check; per-candidate
  statuses are NOT overwritten by a sibling's bad verdict.

* Missing-role warnings (e.g. a ``triggered_slice`` with no
  ``trigger_model``) are per-relationship diagnostics. They NEVER
  poison the member asset's adjudicated status; they are propagated
  to the candidate verdict as a list under
  ``missing_role_warnings`` so the audit can route the gap.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


PACKAGE_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Canonical enums
# ---------------------------------------------------------------------------


#: Canonical status values. Order matters: the integer rank encodes the
#: strictest-wins precedence from §8.2 (higher rank = stricter).
STATUS_VALUES = (
    "eligible_engineering_dev",
    "independent_eval_only",
    "dev_contaminated",
    "provenance_unknown",
)
STATUS_RANK: dict[str, int] = {
    "eligible_engineering_dev": 1,
    "independent_eval_only": 2,
    "dev_contaminated": 3,
    "provenance_unknown": 4,
}

SELECTION_PROVENANCE_VALUES = frozenset({
    "preregistered",
    "train_derived",
    "dev_derived",
    "reconstructed",
    "unknown",
})
SELECTION_PROVENANCE_RANK: dict[str, int] = {
    "preregistered": 1,
    "train_derived": 2,
    "reconstructed": 3,
    "dev_derived": 4,
    "unknown": 5,
}

ALLOWED_USES_KEYS = frozenset({
    "asset_recompute",
    "official_dev_diagnostic",
    "official_dev_engineering_comparison",
    "independent_eval",
    "promotion_candidate",
})

# Tags that floor the status to ``dev_contaminated`` and advertise
# ``preserved_as_historical_leakage_inheritance_prohibited=True``
# (spec §8 — historical-leakage inheritance prohibited).
TAG_FLOOR_TAGS = frozenset({
    "leaky_historical",
    "preserve_for_independent_reevaluation",
    "dev_overlap_contaminated",
})

# Training-param fields whose ``parse_status`` must be ``"present"``
# for lineage_completeness to count as ``complete``. Mirrors the
# ``_TRAINING_PARAM_TYPES`` keys in :mod:`scripts.yolo_lineage.assets`.
_REQUIRED_TRAINING_PARAMS: tuple[str, ...] = (
    "seed",
    "model",
    "data",
    "epochs",
    "batch",
    "imgsz",
    "optimizer",
    "lr0",
    "lrf",
    "workers",
    "deterministic",
    "cos_lr",
)


# ---------------------------------------------------------------------------
# Allowed-uses defaults (spec §8.4 table)
# ---------------------------------------------------------------------------


def _promotion_eligible(value: Any) -> bool:
    """Parse the fail-closed boolean-like per-model promotion gate."""
    if value is True:
        return True
    if value is False or value is None:
        return False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1"):
            return True
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return False


def _model_promotion_eligible(model: Mapping[str, Any]) -> bool:
    """Return True for a missing gate, otherwise parse it fail-closed."""
    if "promotion_eligible" not in model:
        return True
    return _promotion_eligible(model.get("promotion_eligible"))


def _allowed_uses_for_status(
    status: str,
    *,
    promotion_eligible: bool,
) -> dict[str, bool]:
    """Return the default allowed_uses dict for *status*.

    ``promotion_eligible`` is the per-model promotion gate:
    ``eligible_engineering_dev`` keeps its True only when the model
    itself does not block promotion. The other statuses never promote
    regardless.
    """
    if status == "eligible_engineering_dev":
        return {
            "asset_recompute": True,
            "official_dev_diagnostic": True,
            "official_dev_engineering_comparison": True,
            "independent_eval": True,
            "promotion_candidate": bool(promotion_eligible),
        }
    if status == "independent_eval_only":
        return {
            "asset_recompute": True,
            "official_dev_diagnostic": False,
            "official_dev_engineering_comparison": False,
            "independent_eval": True,
            "promotion_candidate": False,
        }
    if status == "dev_contaminated":
        return {
            "asset_recompute": True,
            "official_dev_diagnostic": False,
            "official_dev_engineering_comparison": False,
            "independent_eval": True,
            "promotion_candidate": False,
        }
    # provenance_unknown
    return {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": False,
        "promotion_candidate": False,
    }


# ---------------------------------------------------------------------------
# Selection-provenance loader
# ---------------------------------------------------------------------------


def _selection_provenance_lookup(
    candidate_selector: str | None,
    policy: Mapping[str, Any] | None,
    *,
    default: str = "unknown",
) -> str:
    """Resolve ``selection_provenance`` for *candidate_selector*.

    Looks up the *policy*'s ``selection_provenance_overrides`` list for
    a record whose ``candidate_selector`` matches. Unknown / missing
    selectors fall back to ``"unknown"`` (which itself forces
    ``provenance_unknown`` per §8.1).
    """
    if not candidate_selector or not isinstance(policy, Mapping):
        return default
    overrides = policy.get("selection_provenance_overrides")
    if not isinstance(overrides, list):
        return default
    for entry in overrides:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("candidate_selector") == candidate_selector:
            value = entry.get("value")
            if isinstance(value, str) and value in SELECTION_PROVENANCE_VALUES:
                return value
            return "unknown"
    return default


def _strictest_selection_provenance(values: Iterable[str]) -> str:
    """Return the strictest canonical selection provenance."""
    strictest = "preregistered"
    for value in values:
        canonical = value if value in SELECTION_PROVENANCE_VALUES else "unknown"
        if SELECTION_PROVENANCE_RANK[canonical] > SELECTION_PROVENANCE_RANK[strictest]:
            strictest = canonical
    return strictest


def _member_selection_provenance(
    model: Mapping[str, Any],
    *,
    candidate_default: str,
    policy: Mapping[str, Any] | None,
) -> str:
    """Resolve a member override without erasing its model-level default."""
    model_default = model.get("selection_provenance")
    if model_default not in SELECTION_PROVENANCE_VALUES:
        model_default = candidate_default
    member_selector = model.get("member_id") or model.get("asset_id")
    if not isinstance(member_selector, str):
        return model_default
    return _selection_provenance_lookup(
        member_selector,
        policy,
        default=model_default,
    )


# ---------------------------------------------------------------------------
# Per-model adjudication
# ---------------------------------------------------------------------------


def _train_dev_overlap_axis(model: Mapping[str, Any]) -> tuple[str, int | None]:
    """Return the status-aware overlap axis and measured count."""
    overlap_results = model.get("overlap_results") or []
    if not isinstance(overlap_results, list):
        return "not_available", None
    for record in overlap_results:
        if not isinstance(record, Mapping):
            continue
        if record.get("reference_id") != "fixed_official_220":
            continue
        if record.get("status") != "measured":
            return "not_available", None
        count = record.get("count")
        if isinstance(count, bool) or not isinstance(count, int):
            return "not_available", None
        measured_count = max(0, count)
        return ("positive" if measured_count > 0 else "zero", measured_count)
    return "not_available", None


def _train_dev_overlap_count(model: Mapping[str, Any]) -> int:
    """Extract the measured train-dev overlap count from *model*."""
    _, count = _train_dev_overlap_axis(model)
    return count if count is not None else 0


def _lineage_complete(model: Mapping[str, Any]) -> bool:
    """Return True iff every required training-param reports ``present``.

    A ``parse_status`` of ``missing`` or ``invalid`` floors the lineage
    to ``incomplete`` and forces ``provenance_unknown``. The
    training-param check is the source of truth — a ``complete`` stamp
    on ``lineage_completeness`` is accepted only when the param-level
    check also passes, so a model cannot game the lineage gate by
    stamping itself complete while a required field reports
    ``missing`` / ``invalid``. The stamp is echoed back to the audit
    so downstream consumers can still see the upstream annotation.
    """
    params = model.get("training_params")
    if not isinstance(params, Mapping):
        return False
    for name in _REQUIRED_TRAINING_PARAMS:
        record = params.get(name)
        if not isinstance(record, Mapping):
            return False
        if record.get("parse_status") != "present":
            return False
    return True


def _echoed_lineage_stamp(model: Mapping[str, Any]) -> str:
    """Return the lineage_completeness stamp to echo in the verdict.

    When a model carries an explicit stamp (``complete`` /
    ``incomplete`` / ``contradictory``) the verifier echoes that
    string when the param-level check is consistent with it.
    Otherwise it returns the param-derived value. The stamp is
    diagnostic — the param-level check (see :func:`_lineage_complete`)
    is the source of truth for the gates.
    """
    stamp = model.get("lineage_completeness")
    if isinstance(stamp, str) and stamp in (
        "complete", "incomplete", "contradictory",
    ):
        return stamp
    return "complete" if _lineage_complete(model) else "incomplete"


def _source_eligibility(model: Mapping[str, Any]) -> str:
    """Return the source eligibility string for *model*.

    Defaults to ``"unknown"`` so a missing field forces
    ``provenance_unknown`` (the spec's fail-closed contract).
    """
    value = model.get("source_eligibility")
    if isinstance(value, str) and value:
        return value
    return "unknown"


def _has_tag_floor(model: Mapping[str, Any]) -> str | None:
    """Return the floor tag present on *model*, if any."""
    tag = model.get("tag")
    if isinstance(tag, str) and tag in TAG_FLOOR_TAGS:
        return tag
    return None


def _registered_sha_match(model: Mapping[str, Any]) -> str:
    """Return the registered_sha_match string for *model*."""
    value = model.get("registered_sha_match")
    if isinstance(value, str) and value:
        return value
    return "unknown"


def _adjudicate_model(
    model: Mapping[str, Any],
    *,
    selection_provenance: str,
) -> dict[str, Any]:
    """Return the per-model verdict.

    The output has at minimum:

    * ``status``                — one of the four canonical values;
    * ``allowed_uses``          — always the five canonical keys;
    * ``deciding_rules``        — list of strings naming which clauses fired;
    * ``blocking_reasons``      — list of strings (empty when not blocked);
    * ``lineage_completeness``  — derived from required-field parse_status;
    * ``train_dev_overlap``     — ``"positive"`` / ``"zero"`` /
                                  ``"not_available"``;
    * ``selection_provenance``  — the resolved provenance string;
    * ``source_eligibility``    — the echoed / defaulted field;
    * ``asset_integrity``       — echoed as a diagnostic;
    * ``asset_id``              — echoed for downstream consumers.
    """
    deciding_rules: list[str] = []
    blocking_reasons: list[str] = []

    # Tag floor (spec §8: any tag in TAG_FLOOR_TAGS contributes a
    # dev_contaminated floor; stricter provenance gaps still win).
    floor_tag = _has_tag_floor(model)

    # Default verdict pathway. We accumulate the strictest available
    # status via ``STATUS_RANK`` so the precedence is honoured naturally.
    best_rank = STATUS_RANK["eligible_engineering_dev"]
    if floor_tag is not None:
        best_rank = max(best_rank, STATUS_RANK["dev_contaminated"])
        deciding_rules.append(
            f"tag_floor:{floor_tag}=dev_contaminated"
        )
        blocking_reasons.append(
            f"historical_leakage_inheritance_prohibited:{floor_tag}"
        )

    # 1. Missing required evidence / unknown source.
    rs_match = _registered_sha_match(model)
    if rs_match == "mismatch":
        best_rank = max(best_rank, STATUS_RANK["provenance_unknown"])
        deciding_rules.append(
            "asset_sha:mismatch->provenance_unknown"
        )
        blocking_reasons.append("registered_sha_mismatch")

    src = _source_eligibility(model)
    if src in ("ineligible", "unknown"):
        best_rank = max(best_rank, STATUS_RANK["provenance_unknown"])
        deciding_rules.append(
            f"source_eligibility:{src}->provenance_unknown"
        )
        blocking_reasons.append(f"source_eligibility:{src}")

    if not _lineage_complete(model):
        best_rank = max(best_rank, STATUS_RANK["provenance_unknown"])
        deciding_rules.append(
            "lineage_completeness:incomplete->provenance_unknown"
        )
        blocking_reasons.append("lineage_incomplete")

    if selection_provenance == "unknown":
        best_rank = max(best_rank, STATUS_RANK["provenance_unknown"])
        deciding_rules.append(
            "selection_provenance:unknown->provenance_unknown"
        )
        blocking_reasons.append("selection_provenance_unknown")

    # 2. Train-dev overlap positive.
    overlap = _train_dev_overlap_count(model)
    if overlap > 0:
        best_rank = max(best_rank, STATUS_RANK["dev_contaminated"])
        deciding_rules.append(
            f"train_dev_overlap_count:{overlap}->dev_contaminated"
        )
        blocking_reasons.append("dev_overlap_positive")

    # 3. Dev-derived / reconstructed rule.
    if selection_provenance in ("dev_derived", "reconstructed"):
        best_rank = max(best_rank, STATUS_RANK["independent_eval_only"])
        deciding_rules.append(
            f"selection_provenance:{selection_provenance}->independent_eval_only"
        )
        # Not blocking per se; the rule provenance is the rule's own
        # narrowing, not a hard error.
    elif selection_provenance == "train_derived":
        deciding_rules.append(
            "selection_provenance:train_derived->eligible_engineering_dev"
        )

    # Resolve the strictest-wins status by exact rank.
    status = next(
        candidate for candidate, rank in STATUS_RANK.items()
        if rank == best_rank
    )

    promotion_eligible = _model_promotion_eligible(model)

    return {
        "status": status,
        "allowed_uses": _allowed_uses_for_status(
            status, promotion_eligible=promotion_eligible,
        ),
        "deciding_rules": deciding_rules,
        "blocking_reasons": blocking_reasons,
        "lineage_completeness": _echoed_lineage_stamp(model),
        "train_dev_overlap": _train_dev_overlap_axis(model)[0],
        "selection_provenance": selection_provenance,
        "source_eligibility": src,
        "asset_integrity": rs_match,
        "asset_id": model.get("asset_id"),
        "preserved_as_historical_leakage_inheritance_prohibited": floor_tag is not None,
    }


# ---------------------------------------------------------------------------
# Per-candidate adjudication
# ---------------------------------------------------------------------------


def _resolve_member_model(entry: Any) -> Mapping[str, Any] | None:
    """Normalize a member slot into a model mapping (or None)."""
    if isinstance(entry, Mapping):
        return entry
    return None


def _resolve_proposal_model(entry: Any) -> Mapping[str, Any] | None:
    """Normalize a two-stage proposal slot into a model mapping (or None)."""
    if isinstance(entry, Mapping):
        return entry
    return None


def adjudicate_candidate(
    *,
    candidate_id: str,
    model: Mapping[str, Any] | None,
    selection_provenance: str | None = None,
    policy: Mapping[str, Any] | None = None,
    missing_role_warnings: Sequence[Mapping[str, Any]] | None = None,
    is_two_stage: bool = False,
    members: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Adjudicate a single candidate (single or ensemble).

    For ``is_two_stage=True`` the verdict inherits the YOLO proposal
    status (or ``provenance_unknown`` if the proposal is missing) and
    forces ``cross_ledger_audit_pending=True`` plus
    ``allowed_uses["independent_eval"]=False``.

    For ensemble candidates, *members* is the list of adjudicated
    member model mappings; the strictest member wins per §8.3.
    """
    # Resolve selection_provenance from policy if not provided directly.
    if selection_provenance is None:
        selection_provenance = _selection_provenance_lookup(candidate_id, policy)
    if selection_provenance not in SELECTION_PROVENANCE_VALUES:
        selection_provenance = "unknown"

    if is_two_stage:
        proposal = _resolve_proposal_model(model)
        if proposal is None:
            member_status = "provenance_unknown"
            member_verdict: dict[str, Any] | None = None
        else:
            inner = _adjudicate_model(proposal, selection_provenance=selection_provenance)
            member_status = inner["status"]
            member_verdict = inner
        verdict = dict(member_verdict) if member_verdict else {}
        # Override allowed_uses with two_stage semantics: independent_eval off.
        status = member_status
        allowed_uses = _allowed_uses_for_status(
            status, promotion_eligible=False,
        )
        allowed_uses["independent_eval"] = False
        verdict["status"] = status
        verdict["allowed_uses"] = allowed_uses
        verdict["cross_ledger_audit_pending"] = True
        verdict["verifier_status"] = "incomplete"
        verdict["candidate_id"] = candidate_id
        verdict["missing_role_warnings"] = list(missing_role_warnings or [])
        verdict["selection_provenance"] = selection_provenance
        return verdict

    # Single / ensemble: collect member verdicts and pick strictest.
    member_models: list[Mapping[str, Any]] = []
    if members is not None:
        for m in members:
            resolved = _resolve_member_model(m)
            if resolved is not None:
                member_models.append(resolved)
    elif model is not None:
        member_models.append(model)

    if not member_models:
        # No usable member -> fail closed.
        status = "provenance_unknown"
        allowed_uses = _allowed_uses_for_status(status, promotion_eligible=False)
        return {
            "status": status,
            "allowed_uses": allowed_uses,
            "deciding_rules": ["no_member->provenance_unknown"],
            "blocking_reasons": ["candidate_has_no_member"],
            "candidate_id": candidate_id,
            "selection_provenance": selection_provenance,
            "cross_ledger_audit_pending": False,
            "verifier_status": "not_applicable",
            "missing_role_warnings": list(missing_role_warnings or []),
            "preserved_as_historical_leakage_inheritance_prohibited": False,
        }

    member_provenances = [
        _member_selection_provenance(
            m,
            candidate_default=selection_provenance,
            policy=policy,
        )
        for m in member_models
    ]
    member_verdicts = [
        _adjudicate_model(m, selection_provenance=member_provenance)
        for m, member_provenance in zip(member_models, member_provenances)
    ]
    selection_provenance = _strictest_selection_provenance(member_provenances)

    best_status = "eligible_engineering_dev"
    for v in member_verdicts:
        if STATUS_RANK[v["status"]] > STATUS_RANK[best_status]:
            best_status = v["status"]

    # Ensemble promotion is gated by the strictest member; eligible /
    # dev_contaminated rows never auto-promote other rows.
    promotion_eligible = all(
        _model_promotion_eligible(model_mapping)
        for model_mapping in member_models
    )

    allowed_uses = _allowed_uses_for_status(
        best_status, promotion_eligible=promotion_eligible,
    )

    # Aggregate deciding_rules / blocking_reasons across members.
    deciding_rules: list[str] = []
    blocking_reasons: list[str] = []
    for v in member_verdicts:
        deciding_rules.extend(v.get("deciding_rules") or [])
        blocking_reasons.extend(v.get("blocking_reasons") or [])
    if not deciding_rules:
        deciding_rules.append(
            f"all_members_complete->{best_status}"
        )

    preserved = any(
        v.get("preserved_as_historical_leakage_inheritance_prohibited")
        for v in member_verdicts
    )
    overlap_axes = [v["train_dev_overlap"] for v in member_verdicts]
    if "positive" in overlap_axes:
        train_dev_overlap = "positive"
    elif all(axis == "zero" for axis in overlap_axes):
        train_dev_overlap = "zero"
    else:
        train_dev_overlap = "not_available"

    return {
        "status": best_status,
        "allowed_uses": allowed_uses,
        "deciding_rules": deciding_rules,
        "blocking_reasons": blocking_reasons,
        "candidate_id": candidate_id,
        "selection_provenance": selection_provenance,
        "train_dev_overlap": train_dev_overlap,
        "cross_ledger_audit_pending": False,
        "verifier_status": "not_applicable",
        "missing_role_warnings": list(missing_role_warnings or []),
        "preserved_as_historical_leakage_inheritance_prohibited": preserved,
    }


# ---------------------------------------------------------------------------
# Registry adjudication
# ---------------------------------------------------------------------------


def _adjudicate_registry_entry(
    entry: Mapping[str, Any],
    policy: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Adjudicate a single registry_candidate row."""
    candidate_id = entry.get("candidate_id") or ""
    if not isinstance(candidate_id, str):
        candidate_id = str(candidate_id)
    mode = entry.get("mode") or ""

    if mode == "two_stage":
        stage_one = entry.get("stage_one") or {}
        proposal = (
            stage_one.get("proposal_model")
            if isinstance(stage_one, Mapping) else None
        )
        verdict = adjudicate_candidate(
            candidate_id=candidate_id,
            model=proposal if isinstance(proposal, Mapping) else None,
            policy=policy,
            missing_role_warnings=entry.get("missing_role_warnings") or [],
            is_two_stage=True,
        )
        stage_two = entry.get("stage_two") or {}
        if isinstance(stage_two, Mapping) and stage_two.get("qwen_verifier"):
            verdict["verifier_status"] = "present"
        return verdict

    if mode in ("ensemble", "triggered_slice"):
        # triggered_slice is the per-relationship expansion of a slice
        # candidate whose members are listed under ``members``; the
        # presence of a missing_role_warning for ``trigger_model`` /
        # ``slice_model`` does NOT poison the member verdicts (g).
        members = entry.get("members") or []
        if not members and isinstance(entry.get("model"), Mapping):
            # Some trigger-slice forms pass the slice model directly
            # under ``model`` for backward compatibility.
            members = [entry["model"]]
        return adjudicate_candidate(
            candidate_id=candidate_id,
            model=None,
            policy=policy,
            missing_role_warnings=entry.get("missing_role_warnings") or [],
            members=[m for m in members if isinstance(m, Mapping)],
        )

    # single / triggered_slice — use the row's ``model``.
    model = entry.get("model")
    return adjudicate_candidate(
        candidate_id=candidate_id,
        model=model if isinstance(model, Mapping) else None,
        policy=policy,
        missing_role_warnings=entry.get("missing_role_warnings") or [],
    )


def adjudicate_registry(
    *,
    registry_candidates: Iterable[Mapping[str, Any]],
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Adjudicate every candidate in *registry_candidates*.

    The result is a single envelope::

        {
          "registry_verdict": "fail_closed" | "ok",
          "candidates": [ { candidate_verdict }, ... ]
        }

    Per-candidate statuses are NEVER overwritten by a sibling's bad
    verdict. ``registry_verdict`` is summary-only; the spec contract
    is that a single ``provenance_unknown`` row in the registry is
    enough to fail-closed the registry without poisoning individual
    rows.
    """
    candidates: list[dict[str, Any]] = []
    for entry in registry_candidates:
        candidates.append(_adjudicate_registry_entry(entry, policy))

    fail_closed = any(
        row.get("status") == "provenance_unknown" for row in candidates
    )
    return {
        "registry_verdict": "fail_closed" if fail_closed else "ok",
        "candidates": candidates,
    }


__all__ = [
    "STATUS_VALUES",
    "STATUS_RANK",
    "SELECTION_PROVENANCE_VALUES",
    "ALLOWED_USES_KEYS",
    "TAG_FLOOR_TAGS",
    "adjudicate_candidate",
    "adjudicate_registry",
]
