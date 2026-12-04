"""N3 three-threshold official inference and submission engineering package (2026-10-16).

Scope: one shared three-seed N3 scoring of the official 5313-image test set, bounded
microbatch inference that preserves the Ultralytics 8.4.78 whole-list preprocessing
semantics, and CPU-side derivation of the three fixed threshold label maps
(N3_BASE / N3_LOW / N3_HIGH).  This package never trains, never resizes beyond the
frozen contract, and never submits to the platform.
"""
