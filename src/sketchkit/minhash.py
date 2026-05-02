"""MinHash signatures and Locality-Sensitive Hashing (LSH).

For two sets *A* and *B* with Jaccard similarity ``J(A, B) = |A ∩ B| /
|A ∪ B|``, the MinHash signature gives an unbiased estimator of *J*
via the fraction of matching positions in their per-permutation
minimum-hash vectors (Broder, 1997).

The LSH index splits each signature into ``b`` bands of ``r`` rows;
two items hash to the same bucket in any band iff they have agreed on
all ``r`` rows of that band, giving a tunable s-curve threshold for
candidate selection.
"""
from __future__ import annotations

import math
from typing import Hashable, Iterable, Iterator, List, Tuple

from ._hashing import hash32

__all__ = ["MinHash", "MinHashLSH"]


# A Mersenne prime greater than 2**32 used as the modulus for the
# universal hash family h(x) = (a * x + b) mod p.
_PRIME = (1 << 61) - 1
# Sentinel used to seed the per-permutation minimum: any real hash value
# from the universal family is strictly less than this.
_SENTINEL = _PRIME


class _LCG:
    """A deterministic linear congruential generator used to draw the
    coefficients of the universal hash family.  This keeps signatures
    reproducible across processes without requiring the user to pickle
    a numpy ``Generator`` or similar."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFF

    def next(self) -> int:
        # Numerical Recipes constants.
        self._state = (1103515245 * self._state + 12345) & 0x7FFFFFFF
        return self._state


class MinHash:
    """A MinHash signature for a set of hashable elements."""

    __slots__ = ("_num_perm", "_a", "_b", "_sig")

    def __init__(self, num_perm: int = 128, seed: int = 1) -> None:
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self._num_perm = num_perm
        rng = _LCG(seed)
        self._a = [rng.next() % _PRIME for _ in range(num_perm)]
        self._b = [rng.next() % _PRIME for _ in range(num_perm)]
        self._sig = [_SENTINEL] * num_perm

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def num_perm(self) -> int:
        return self._num_perm

    @property
    def signature(self) -> List[int]:
        return list(self._sig)

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #

    def add(self, item: Hashable) -> None:
        h = hash32(item)
        for i in range(self._num_perm):
            ph = (self._a[i] * h + self._b[i]) % _PRIME
            if ph < self._sig[i]:
                self._sig[i] = ph

    def update(self, items: Iterable[Hashable]) -> "MinHash":
        for x in items:
            self.add(x)
        return self

    # ------------------------------------------------------------------ #
    # Comparison
    # ------------------------------------------------------------------ #

    def jaccard(self, other: "MinHash") -> float:
        """Return the estimated Jaccard similarity to *other*."""
        if self._num_perm != other._num_perm:
            raise ValueError("MinHash signatures must have matching length")
        matches = sum(1 for x, y in zip(self._sig, other._sig) if x == y)
        return matches / self._num_perm

    def merge(self, other: "MinHash") -> None:
        """In-place union of two MinHash signatures."""
        if self._num_perm != other._num_perm:
            raise ValueError("MinHash signatures must have matching length")
        for i in range(self._num_perm):
            if other._sig[i] < self._sig[i]:
                self._sig[i] = other._sig[i]

    def __repr__(self) -> str:
        return f"MinHash(num_perm={self._num_perm})"


class MinHashLSH:
    """Locality-sensitive hashing index for approximate Jaccard search."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 128) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self._threshold = threshold
        self._num_perm = num_perm
        self._b, self._r = self._best_band_split(threshold, num_perm)
        self._buckets: List[dict[int, list[Hashable]]] = [dict() for _ in range(self._b)]
        self._keys: dict[Hashable, MinHash] = {}

    # ------------------------------------------------------------------ #
    # Band-split selection
    # ------------------------------------------------------------------ #

    @staticmethod
    def _best_band_split(threshold: float, num_perm: int) -> Tuple[int, int]:
        """Pick (b, r) whose s-curve crossover sits closest to *threshold*.

        At the crossover point the candidate-selection probability is
        roughly 0.5; tuning it to the user's threshold balances false
        positives against false negatives.
        """
        best: Tuple[int, int] | None = None
        best_err = math.inf
        for b in range(1, num_perm + 1):
            if num_perm % b != 0:
                continue
            r = num_perm // b
            crossover = (1.0 / b) ** (1.0 / r)
            err = abs(crossover - threshold)
            if err < best_err:
                best = (b, r)
                best_err = err
        assert best is not None
        return best

    # ------------------------------------------------------------------ #
    # Index operations
    # ------------------------------------------------------------------ #

    @property
    def bands(self) -> int:
        return self._b

    @property
    def rows(self) -> int:
        return self._r

    def __len__(self) -> int:
        return len(self._keys)

    def insert(self, key: Hashable, mh: MinHash) -> None:
        sig = mh.signature
        self._keys[key] = mh
        for i in range(self._b):
            band = tuple(sig[i * self._r : (i + 1) * self._r])
            h = hash(band)
            self._buckets[i].setdefault(h, []).append(key)

    def query(self, mh: MinHash) -> set:
        """Return the candidate keys whose signature shares at least one band."""
        out: set = set()
        sig = mh.signature
        for i in range(self._b):
            band = tuple(sig[i * self._r : (i + 1) * self._r])
            h = hash(band)
            if h in self._buckets[i]:
                out.update(self._buckets[i][h])
        return out

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._keys)

    def __repr__(self) -> str:
        return (
            f"MinHashLSH(threshold={self._threshold}, "
            f"num_perm={self._num_perm}, b={self._b}, r={self._r})"
        )
