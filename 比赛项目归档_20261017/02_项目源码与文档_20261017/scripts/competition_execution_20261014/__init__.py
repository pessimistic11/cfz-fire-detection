"""External shard dispatcher for the competition-day C1 formal inference (2026-10-14).

This package never imports or edits the frozen C1 package. Every model call is a
subprocess of the original frozen entry (`scripts.c1_combined_delivery_20261011.run_c1`),
byte-for-byte the code that was accepted on 2026-10-11. This package only adds I/O
organisation (fixed 512-image shards), identity/environment/acceptance binding, a
single-executor lock, verified-shard reuse and a deterministic merge, all executed as
new code outside the frozen package.

Stages: plan | verify | run | resume | merge (see `__main__.py`).
"""
