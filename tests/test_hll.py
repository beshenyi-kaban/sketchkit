import pytest

from sketchkit import HyperLogLog


def test_distinct_count_high_precision():
    hll = HyperLogLog(precision=14)
    n = 100_000
    hll.update(f"u-{i}" for i in range(n))
    est = len(hll)
    assert 0.95 * n <= est <= 1.05 * n


def test_small_cardinality():
    hll = HyperLogLog(precision=12)
    items = [f"x-{i}" for i in range(50)]
    hll.update(items)
    est = len(hll)
    # Linear-counting regime: should be quite tight.
    assert 40 <= est <= 60


def test_empty():
    hll = HyperLogLog(precision=10)
    assert len(hll) == 0


def test_merge_takes_register_max():
    a = HyperLogLog(precision=12)
    b = HyperLogLog(precision=12)
    a.update(f"l-{i}" for i in range(5000))
    b.update(f"r-{i}" for i in range(5000))
    a.merge(b)
    est = len(a)
    # Combined cardinality is ~10k.
    assert 9000 <= est <= 11000


def test_merge_precision_mismatch():
    a = HyperLogLog(precision=10)
    b = HyperLogLog(precision=12)
    with pytest.raises(ValueError):
        a.merge(b)


def test_serialization_roundtrip():
    hll = HyperLogLog(precision=12)
    hll.update(f"k-{i}" for i in range(5000))
    blob = hll.serialize()
    restored = HyperLogLog.deserialize(blob)
    assert restored.precision == hll.precision
    assert abs(len(restored) - len(hll)) <= 1


def test_invalid_precision():
    with pytest.raises(ValueError):
        HyperLogLog(precision=3)
    with pytest.raises(ValueError):
        HyperLogLog(precision=17)
