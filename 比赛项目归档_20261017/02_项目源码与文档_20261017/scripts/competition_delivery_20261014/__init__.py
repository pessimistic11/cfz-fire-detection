"""C role delivery kit: explicit model-package staging, anonymity audit,
delivery manifest. Stdlib only; no GPU; no network in the kit itself.

Scope: scripts/competition_delivery_20261014. Frozen source assets are
read-only; every check re-hashes actual bytes, never trusts chat prefixes.
"""

__all__ = ["delivery_kit"]
