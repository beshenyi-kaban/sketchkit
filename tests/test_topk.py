import random

import pytest

from sketchkit import TopK


def test_returns_top_items():
    top = TopK(k=25)
    rng = random.Random(0)
    weights = {f"hot-{i}": 1000 - i * 100 for i in range(5)}
    events: list[str] = []
    for item, w in weights.items():
        events.extend([item] * w)
    for _ in range(2000):
        events.append(f"cold-{rng.randint(0, 999)}")
    rng.shuffle(events)
    for e in events:
        top.offer(e)
    monitored = {k for k, _ in top.top()}
    # All five hot keys should remain monitored.
    for k in weights:
        assert k in monitored


def test_top_orders_by_count_desc():
    top = TopK(k=3)
    for _ in range(10):
        top.offer("a")
    for _ in range(5):
        top.offer("b")
    for _ in range(3):
        top.offer("c")
    pairs = top.top()
    counts = [c for _, c in pairs]
    assert counts == sorted(counts, reverse=True)


def test_estimate_for_unseen_is_zero():
    top = TopK(k=3)
    top.offer("x")
    assert top.estimate("never") == 0


def test_error_bound_present_after_eviction():
    top = TopK(k=2)
    for c in "aabbcd":
        top.offer(c)
    # Some item should have a non-zero error after eviction.
    assert any(top.error(it) > 0 for it, _ in top.items())


def test_total_tracks_offers():
    top = TopK(k=10)
    for x in "aaaabbbcccc":
        top.offer(x)
    assert top.total == 11


def test_invalid_args():
    with pytest.raises(ValueError):
        TopK(k=0)
    top = TopK(k=3)
    with pytest.raises(ValueError):
        top.offer("x", weight=-1)
