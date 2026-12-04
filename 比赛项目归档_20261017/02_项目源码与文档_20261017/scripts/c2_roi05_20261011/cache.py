"""C2 shim: the sealed v2 cache module is reused unchanged (every value it reads from the
sealed contract is identical in the C2 contract; the ROI weight never appears in it)."""
from scripts.external_visual_adaptation_v2_20261009.cache import *  # noqa: F401,F403 - re-exported on purpose
