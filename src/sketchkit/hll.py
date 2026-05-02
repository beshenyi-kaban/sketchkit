"""HyperLogLog cardinality estimator.

Implements the original Flajolet et al. (2007) sketch with the small-
and large-range corrections recommended by Heule et al. (2013).

The number of registers is ``m = 2^p`` where ``p`` is the precision
parameter (typically in the range 4..16).  Each register stores the
maximum number of leading zeros observed in the suffix of items routed
to it.

Standard error of the estimator is approximately ``1.04 / sqrt(m)``.
"""
from __future__ import annotations

import math
from typing import Iterable

from ._hashing import Hashable, hash32

__all__ = ["HyperLogLog"]


# Bias-correction constants from Flajolet et al. (2007).
_ALPHA_TABLE = {16: 0.673, 32: 0.697, 64: 0.709}


def _alpha(m: int) -> float:
    """Return the multiplicative bias-correction constant for *m* registers."""
    if m in _ALPHA_TABLE:
        return _ALPHA_TABLE[m]
    return 0.7213 * (1.0 + 1.079 / m)


class HyperLogLog:
    """A HyperLogLog cardinality sketch."""

    __slots__ = ("_p", "_m", "_registers")

    def __init__(self, precision: int = 14) -> None:
        if not 4 <= precision <= 16:
            raise ValueError("precision must be in [4, 16]")
        self._p = precision
        self._m = 1 << precision
        self._registers = bytearray(self._m)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def precision(self) -> int:
        return self._p

    @property
    def num_registers(self) -> int:
        return self._m

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #

    def add(self, item: Hashable) -> None:
        """Hash *item* and update the appropriate register."""
        h = hash32(item)
        bucket = h >> (32 - self._p)

        suffix_width = 32 - self._p
        suffix = h & ((1 << suffix_width) - 1)
        # Position (1-indexed) of the leftmost 1-bit in the suffix.
        if suffix == 0:
            rank = suffix_width + 1
        else:
            rank = suffix_width - suffix.bit_length() + 1

        if rank > self._registers[bucket]:
            self._registers[bucket] = rank

    def update(self, items: Iterable[Hashable]) -> None:
        for x in items:
            self.add(x)

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def cardinality(self) -> int:
        """Estimate the number of distinct items added."""
        m = self._m
        z = 0.0
        zeros = 0
        for r in self._registers:
            z += 2.0 ** -r
            if r == 0:
                zeros += 1
        e = _alpha(m) * m * m / z

        # Small-range correction: linear counting when many registers are empty.
        if e <= 2.5 * m and zeros > 0:
            e = m * math.log(m / zeros)
        # Large-range correction for the 32-bit hash space.
        elif e > (1 << 32) / 30.0:
            e = -(1 << 32) * math.log(1.0 - e / (1 << 32))

        return int(e)

    def __len__(self) -> int:
        return self.cardinality()

    # ------------------------------------------------------------------ #
    # Composition
    # ------------------------------------------------------------------ #

    def merge(self, other: "HyperLogLog") -> None:
        """Merge another sketch in place. Both must have the same precision."""
        if self._p != other._p:
            raise ValueError("HLL precision mismatch")
        # Take the per-register max.
        for i in range(self._m):
            if other._registers[i] > self._registers[i]:
                self._registers[i] = other._registers[i]

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    _MAGIC = b"HLL1"

    def serialize(self) -> bytes:
        return self._MAGIC + bytes([self._p]) + bytes(self._registers)

    @classmethod
    def deserialize(cls, payload: bytes) -> "HyperLogLog":
        if payload[:4] != cls._MAGIC:
            raise ValueError("invalid HyperLogLog payload")
        p = payload[4]
        obj = cls(precision=p)
        obj._registers = bytearray(payload[5:])
        return obj

    def __repr__(self) -> str:
        return f"HyperLogLog(precision={self._p}, m={self._m})"
