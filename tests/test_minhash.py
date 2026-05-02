import pytest

from sketchkit import MinHash, MinHashLSH


def _shingles(text: str, k: int = 3) -> set[str]:
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def test_jaccard_self_similarity():
    a = MinHash(num_perm=128)
    a.update(_shingles("the quick brown fox jumps over the lazy dog"))
    assert a.jaccard(a) == 1.0


def test_jaccard_disjoint():
    a = MinHash(num_perm=128)
    b = MinHash(num_perm=128)
    a.update(["x", "y", "z"])
    b.update(["1", "2", "3"])
    assert a.jaccard(b) <= 0.05


def test_jaccard_estimates_overlap():
    a, b = MinHash(num_perm=256), MinHash(num_perm=256)
    sa = {f"s-{i}" for i in range(1000)}
    sb = {f"s-{i}" for i in range(750, 1750)}
    true_j = len(sa & sb) / len(sa | sb)
    a.update(sa)
    b.update(sb)
    est = a.jaccard(b)
    # Allow generous slack.
    assert abs(est - true_j) < 0.1


def test_minhash_invalid():
    with pytest.raises(ValueError):
        MinHash(num_perm=0)
    a = MinHash(num_perm=64)
    b = MinHash(num_perm=128)
    with pytest.raises(ValueError):
        a.jaccard(b)


def test_lsh_finds_similar():
    index = MinHashLSH(threshold=0.5, num_perm=128)
    base = {f"s-{i}" for i in range(500)}
    sims = {
        "near": base | {"extra-1", "extra-2"},
        "halfway": {f"s-{i}" for i in range(250, 750)},
        "far": {f"z-{i}" for i in range(500)},
    }
    for key, s in sims.items():
        mh = MinHash(num_perm=128)
        mh.update(s)
        index.insert(key, mh)

    probe = MinHash(num_perm=128)
    probe.update(base)
    candidates = index.query(probe)
    assert "near" in candidates


def test_lsh_invalid_args():
    with pytest.raises(ValueError):
        MinHashLSH(threshold=0.0)
    with pytest.raises(ValueError):
        MinHashLSH(threshold=1.0)
