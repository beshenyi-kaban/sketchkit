from collections import Counter

import pytest

from sketchkit import ReservoirSampler


def test_fill_phase():
    rs = ReservoirSampler(k=10, seed=0)
    rs.update(range(10))
    assert sorted(rs.sample) == list(range(10))


def test_size_capped_at_k():
    rs = ReservoirSampler(k=100, seed=0)
    rs.update(range(10_000))
    assert len(rs) == 100


def test_seen_counts_all_offers():
    rs = ReservoirSampler(k=5, seed=0)
    rs.update(range(1000))
    assert rs.seen == 1000


def test_uniform_sampling_distribution():
    """Each item should appear in the sample with roughly equal frequency."""
    n = 100
    k = 10
    trials = 5000
    counts = Counter()
    for t in range(trials):
        rs = ReservoirSampler(k=k, seed=t)
        rs.update(range(n))
        counts.update(rs.sample)
    expected = trials * k / n  # 500 per item.
    # Lenient: within 30% of expected for every item.
    for i in range(n):
        assert 0.7 * expected <= counts[i] <= 1.3 * expected


def test_invalid_args():
    with pytest.raises(ValueError):
        ReservoirSampler(k=0)


def test_reset():
    rs = ReservoirSampler(k=5, seed=0)
    rs.update(range(100))
    rs.reset()
    assert len(rs) == 0
    assert rs.seen == 0
