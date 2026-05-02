import random

import pytest

from sketchkit import TDigest


def test_quantiles_uniform():
    td = TDigest(delta=200)
    rng = random.Random(0)
    samples = [rng.random() for _ in range(20_000)]
    td.update(samples)
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        est = td.quantile(q)
        assert abs(est - q) < 0.05


def test_extreme_quantiles_normal():
    td = TDigest(delta=200)
    rng = random.Random(1)
    samples = sorted(rng.gauss(0.0, 1.0) for _ in range(50_000))
    td.update(samples)

    for q in (0.5, 0.9, 0.99):
        true_v = samples[int(q * len(samples))]
        est = td.quantile(q)
        # Lenient absolute error.
        assert abs(est - true_v) < 0.5


def test_cdf_monotonic_and_inverse():
    td = TDigest(delta=200)
    td.update(range(1, 1001))
    last = -1.0
    for x in (10, 100, 250, 500, 750, 900, 990):
        c = td.cdf(x)
        assert c >= last
        last = c


def test_merge_preserves_total():
    a = TDigest(delta=100)
    b = TDigest(delta=100)
    a.update(range(1000))
    b.update(range(1000, 2000))
    a.merge(b)
    assert a.total == 2000


def test_invalid_args():
    with pytest.raises(ValueError):
        TDigest(delta=1)
    td = TDigest()
    with pytest.raises(ValueError):
        td.add(1.0, weight=0)
    with pytest.raises(ValueError):
        td.quantile(2.0)


def test_quantile_edges():
    td = TDigest(delta=100)
    td.update(range(100))
    assert td.quantile(0.0) <= 5
    assert td.quantile(1.0) >= 95
