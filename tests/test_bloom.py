import random

import pytest

from sketchkit import BloomFilter


def test_basic_membership():
    bf = BloomFilter(capacity=1000, error_rate=0.01)
    items = [f"item-{i}" for i in range(500)]
    bf.update(items)
    for x in items:
        assert x in bf


def test_false_positive_rate_within_target():
    bf = BloomFilter(capacity=10_000, error_rate=0.01)
    inserted = {f"hit-{i}" for i in range(10_000)}
    bf.update(inserted)

    rng = random.Random(0)
    queries = [f"miss-{rng.randint(0, 10**9)}" for _ in range(20_000)]
    queries = [q for q in queries if q not in inserted]

    fps = sum(1 for q in queries if q in bf)
    rate = fps / len(queries)
    # Allow a generous slack over the configured 1%.
    assert rate < 0.05


def test_no_false_negatives():
    bf = BloomFilter(capacity=2000, error_rate=0.001)
    items = [f"x-{i}" for i in range(2000)]
    bf.update(items)
    for x in items:
        assert x in bf


def test_union_combines_membership():
    a = BloomFilter(capacity=1000, error_rate=0.01)
    b = BloomFilter(capacity=1000, error_rate=0.01)
    a.update(["alpha", "bravo", "charlie"])
    b.update(["delta", "echo", "foxtrot"])
    u = a.union(b)
    for x in ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]:
        assert x in u


def test_intersection_is_subset_of_each():
    a = BloomFilter.from_size(1024, 5)
    b = BloomFilter.from_size(1024, 5)
    a.update(["x", "y", "z", "w"])
    b.update(["y", "z"])
    i = a.intersection(b)
    assert "y" in i
    assert "z" in i


def test_serialization_roundtrip():
    bf = BloomFilter(capacity=1000, error_rate=0.01)
    bf.update(f"k-{i}" for i in range(200))
    blob = bf.serialize()
    restored = BloomFilter.deserialize(blob)
    assert restored.num_bits == bf.num_bits
    assert restored.num_hashes == bf.num_hashes
    for i in range(200):
        assert f"k-{i}" in restored


def test_invalid_args():
    with pytest.raises(ValueError):
        BloomFilter(capacity=0)
    with pytest.raises(ValueError):
        BloomFilter(capacity=10, error_rate=0.0)
    with pytest.raises(ValueError):
        BloomFilter(capacity=10, error_rate=1.0)


def test_cardinality_estimate_is_close():
    bf = BloomFilter(capacity=5000, error_rate=0.01)
    n = 2000
    bf.update(f"u-{i}" for i in range(n))
    est = bf.cardinality()
    # Lenient: allow 50% slack.
    assert 0.5 * n <= est <= 1.5 * n
