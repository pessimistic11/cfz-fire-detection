"""External v2 branch: D-Fire-2000 initialization for the official visual candidates.

Plan: docs/coordination/达标候选交付与F1继续提升执行计划_20261009.md §4–§9. This package
implements the D-stage local engineering (D0–D7) of that plan: frozen inputs, the v2 data
contract (author labels preserved, class-1-only ROI), the 15-task official matrix, the real
training/scoring/acceptance state machine, the prefix-only cache adapter, nested evaluation
with the two pre-fixed outputs, single-owner scheduling and the upload package. GPU stages
refuse to run until a human-confirmed paid range and an execution seal exist (exit 4).
"""
