"""Classical Bloom filter.

A Bloom filter is parameterised by two values:

  * ``m`` — the number of bits in the filter
  * ``k`` — the number of hash functions

For a target capacity *n* and false-positive rate *p* the optimal
parameters are derived from the standard formulas (Bloom, 1970)::

    m = -n * ln(p) / (ln 2)^2
    k =  (m / n) * ln 2

This implementation uses the Kirsch–Mitzenmacher double-hashing
optimisation: only two real hashes are computed per item, and the
remaining ``k - 2`` indices are derived as ``h1 + i * h2 (mod m)``.
"""
from __future__ import annotations

import math
from typing import Iterable, Iterator

from ._hashing import Hashable, double_hash
from ._utils import popcount_bytes, round_up_to_byte

__all__ = ["BloomFilter"]


class BloomFilter:
    """A space-efficient probabilistic set."""

    __slots__ = ("_m", "_k", "_bits", "_n", "_capacity", "_target_p")

    def __init__(self, capacity: int, error_rate: float = 0.01) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not 0.0 < error_rate < 1.0:
            raise ValueError("error_rate must be in (0, 1)")

        self._capacity = capacity
        self._target_p = error_rate

        # Optimal sizing per Bloom (1970):
        #   m = -n * ln(p) / (ln 2)^2
        #   k = (m / n) * ln 2
        m = -capacity * math.log(error_rate) / math.log(2)
        self._m = max(8, int(math.ceil(m)))
        self._k = max(1, int(round((self._m / capacity) * math.log(2))))
        self._bits = bytearray(round_up_to_byte(self._m))
        self._n = 0

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @classmethod
    def from_size(cls, m: int, k: int) -> "BloomFilter":
        """Construct a filter with explicit ``m`` and ``k`` parameters."""
        if m <= 0 or k <= 0:
            raise ValueError("m and k must be positive")
        obj = cls.__new__(cls)
        obj._m = m
        obj._k = k
        obj._bits = bytearray(round_up_to_byte(m))
        obj._n = 0
        obj._capacity = 0
        obj._target_p = 0.0
        return obj

    # ------------------------------------------------------------------ #
    # Read-only properties
    # ------------------------------------------------------------------ #

    @property
    def num_bits(self) -> int:
        return self._m

    @property
    def num_hashes(self) -> int:
        return self._k

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        """Number of insertions performed against this filter."""
        return self._n

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #

    def _indices(self, item: Hashable) -> Iterator[int]:
        h1, h2 = double_hash(item)
        m = self._m
        for i in range(self._k):
            yield (h1 + i * h2) % m

    def add(self, item: Hashable) -> bool:
        """Insert *item*. Returns ``True`` iff the item was probably new."""
        was_new = False
        for idx in self._indices(item):
            byte, bit = idx >> 3, idx & 7
            mask = 1 << bit
            if not (self._bits[byte] & mask):
                was_new = True
                self._bits[byte] |= mask
        self._n += 1
        return was_new

    def update(self, items: Iterable[Hashable]) -> None:
        """Insert every value of *items*."""
        for x in items:
            self.add(x)

    def __contains__(self, item: object) -> bool:
        for idx in self._indices(item):  # type: ignore[arg-type]
            byte, bit = idx >> 3, idx & 7
            if not (self._bits[byte] & (1 << bit)):
                return False
        return True

    # ------------------------------------------------------------------ #
    # Statistics
    # ------------------------------------------------------------------ #

    def expected_fpr(self) -> float:
        """Estimated false-positive rate at the current load.

        Uses the standard ``(1 - exp(-k n / m))^k`` model.
        """
        if self._n == 0:
            return 0.0
        return (1.0 - math.exp(-self._k * self._n / self._m)) ** self._k

    def cardinality(self) -> int:
        """Approximate the number of distinct items inserted.

        Implements the Swamidass–Baldi (2007) estimator::

            n ≈ -(m / k) * ln(1 - X / m)

        where *X* is the number of bits set to one.
        """
        x = popcount_bytes(self._bits)
        if x >= self._m:
            return self._capacity if self._capacity else self._n
        return int(-(self._m / self._k) * math.log(1.0 - x / self._m))

    def bit_load(self) -> float:
        """Fraction of filter bits set to one."""
        return popcount_bytes(self._bits) / self._m

    # ------------------------------------------------------------------ #
    # Set operations
    # ------------------------------------------------------------------ #

    def union(self, other: "BloomFilter") -> "BloomFilter":
        """Return the union of two compatible filters."""
        if self._m != other._m:
            raise ValueError("filters must have the same bit width")
        out = BloomFilter.from_size(self._m, self._k)
        for i in range(len(self._bits)):
            out._bits[i] = self._bits[i] | other._bits[i]
        out._n = self._n + other._n
        return out

    def intersection(self, other: "BloomFilter") -> "BloomFilter":
        """Approximate intersection of two compatible filters.

        The result is a valid Bloom filter for the intersection set, but
        with potentially elevated false-positive rate.
        """
        if self._m != other._m or self._k != other._k:
            raise ValueError("filters must have identical (m, k)")
        out = BloomFilter.from_size(self._m, self._k)
        for i in range(len(self._bits)):
            out._bits[i] = self._bits[i] & other._bits[i]
        out._n = min(self._n, other._n)
        return out

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    _MAGIC = b"BF01"

    def serialize(self) -> bytes:
        """Stable binary encoding."""
        header = (
            self._MAGIC
            + self._m.to_bytes(8, "big")
            + self._k.to_bytes(4, "big")
            + self._n.to_bytes(8, "big")
        )
        return header + bytes(self._bits)

    @classmethod
    def deserialize(cls, payload: bytes) -> "BloomFilter":
        if payload[:4] != cls._MAGIC:
            raise ValueError("invalid Bloom filter payload")
        m = int.from_bytes(payload[4:12], "big")
        k = int.from_bytes(payload[12:16], "big")
        n = int.from_bytes(payload[16:24], "big")
        obj = cls.from_size(m, k)
        obj._bits = bytearray(payload[24:])
        obj._n = n
        return obj

    def __repr__(self) -> str:
        return f"BloomFilter(m={self._m}, k={self._k}, n={self._n})"
