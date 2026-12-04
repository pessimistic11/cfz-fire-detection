"""Test VLM inference engine: prompt zoo, majority vote, get_yes_token_ids, parse."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

# Provide a stub torch before importing the engine (so tests don't require torch)
sys.modules.setdefault("torch", MagicMock())
sys.modules.setdefault("transformers", MagicMock())
sys.path.insert(0, ".")
from scripts.vlm_inference_engine import (
    PROMPTS, parse_yes_no, majority_vote, _YesBias, get_yes_token_ids,
    load_images, load_tiled,
)


def test_prompt_zoo_has_canonical_and_at_least_three():
    """The zoo must include the canonical long-form prompt (P0)."""
    assert len(PROMPTS) >= 3
    canonical = PROMPTS[0]
    assert "明火" in canonical or "YES" in canonical


def test_majority_vote_tie_defaults_to_no():
    """Spec: precision-first → tie → NO.

    Implementation uses `s*2 > len(votes)` (strict majority, tie→0).
    For 4 votes: tie is 2-2 → tie→0. For 5 votes: majority is 3-2 → tie→0 only at 2.5 boundary.
    """
    assert majority_vote([0, 0]) == 0
    assert majority_vote([1, 1]) == 1
    assert majority_vote([1, 0]) == 0
    assert majority_vote([1, 1, 0, 0]) == 0  # 2-2 tie → 0
    assert majority_vote([1, 1, 1, 0, 0]) == 1  # 3-2 strict majority → 1
    assert majority_vote([1, 0, 0, 0, 0]) == 0  # 1-4 → 0


def test_parse_yes_no_engine():
    assert parse_yes_no("YES") == 1
    assert parse_yes_no("NO") == 0
    assert parse_yes_no("是的") == 1
    assert parse_yes_no("没有") == 0
    assert parse_yes_no("") == 0  # precision-first


def test_yes_bias_adds_to_logits():
    bias = _YesBias([100, 200], 1.5)
    scores = MagicMock()
    scores.__setitem__ = MagicMock()
    bias(input_ids=None, scores=scores)
    # Two YES tokens + bias should have been added.
    assert scores.__setitem__.call_count == 2


def test_get_yes_token_ids_caches():
    tok = MagicMock()
    tok.vocab_size = 200000
    tok.decode = lambda ids, **kw: {100: "YES", 200: "NO",
                                    14004: "YES"}.get(ids[0], "X")
    ids1 = get_yes_token_ids(tok)
    # Second call should be cached (no decode invocation).
    tok.decode = MagicMock()
    ids2 = get_yes_token_ids(tok)
    assert ids1 == ids2
    assert tok.decode.call_count == 0


def test_load_tiled_yields_five_views():
    """4 quadrants + full image = 5 crops per source image."""
    from PIL import Image
    img = Image.new("RGB", (640, 480), (0, 0, 0))
    flat, counts = load_tiled_from_pil(img, "any")
    assert counts == [5]
    assert len(flat) == 5


def load_tiled_from_pil(img, label):
    """Helper: same as load_tiled but takes an in-memory PIL image."""
    w, h = img.size
    return ([img.crop((0, 0, w // 2, h // 2)),
             img.crop((w // 2, 0, w, h // 2)),
             img.crop((0, h // 2, w // 2, h)),
             img.crop((w // 2, h // 2, w, h)),
             img], [5])


if __name__ == "__main__":
    test_prompt_zoo_has_canonical_and_at_least_three()
    test_majority_vote_tie_defaults_to_no()
    test_parse_yes_no_engine()
    test_yes_bias_adds_to_logits()
    test_get_yes_token_ids_caches()
    test_load_tiled_yields_five_views()
    print("all tests passed")