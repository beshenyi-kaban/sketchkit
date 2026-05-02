import random

import pytest

from sketchkit import CountMinSketch


def test_estimate_is_upper_bound():
    cms = CountMinSketch(epsilon=1e-3, delta=1e-3)
    truth = {f"k-{i}": (i + 1) for i in range(50)}
    for k, c in truth.items():
        for _ in range(c):
            cms.update(k)
    for k, c in truth.items():
        assert cms.estimate(k) >= c


def test_heavy_hitters_finds_skew():
    cms = CountMinSketch(epsilon=1e-4, delta=1e-3)
    rng = random.Random(7)
    for _ in range(20_000):
        cms.update("popular")
    for _ in range(50_000):
        cms.update(f"noise-{rng.randint(0, 9999)}")
    hh = cms.heavy_hitters(["popular"] + [f"noise-{i}" for i in range(50)],
                           threshold=0.05)
    assert "popular" in hh


def test_merge_combines_counts():
    a = CountMinSketch(epsilon=1e-2, delta=1e-2)
    b = CountMinSketch(epsilon=1e-2, delta=1e-2)
    for _ in range(100):
        a.update("x")
    for _ in range(50):
        b.update("x")
    a.merge(b)
    assert a.estimate("x") >= 150


def test_merge_dimension_check():
    a = CountMinSketch(epsilon=1e-2, delta=1e-2)
    b = CountMinSketch(epsilon=1e-3, delta=1e-2)
    with pytest.raises(ValueError):
        a.merge(b)


def test_invalid_args():
    with pytest.raises(ValueError):
        CountMinSketch(epsilon=0)
    with pytest.raises(ValueError):
        CountMinSketch(delta=0)


def test_conservative_update_basic():
    cms = CountMinSketch(epsilon=1e-3, delta=1e-3)
    for _ in range(10):
        cms.conservative_update("a")
    for _ in range(5):
        cms.conservative_update("b")
    assert cms.estimate("a") >= 10
    assert cms.estimate("b") >= 5
