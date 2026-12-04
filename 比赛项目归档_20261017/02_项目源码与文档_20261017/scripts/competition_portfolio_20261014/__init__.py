"""Competition-day CPU candidate portfolio tool (derive / verify).

Independent of the frozen mainline dispatcher: it reads the mainline attempt roots and
merged C1 outputs read-only, derives the pre-registered candidate submissions on the CPU
and verifies them by re-derivation. It never runs a model, never touches the GPU and never
modifies the mainline package (`scripts/competition_execution_20261014/`).
"""
