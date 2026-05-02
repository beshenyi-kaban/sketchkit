"""Count-Min Sketch — frequency estimation in sub-linear space.

The sketch supports point-frequency queries over a stream::

    estimate(x) >= true_count(x)
    Pr[ estimate(x) - true_count(x) <= epsilon * total ] >= 1 - delta

Sizing follows Cormode & Muthukrishnan (2005)::

    width  w = ceil(e / epsilon)
    depth  d = ceil(ln(1 / delta))
"""
from __future__ import annotations

import math
from typing import Iterable

from ._hashing import Hashable, hash32

__all__ = ["CountMinSketch"]


# A 32-bit odd constant derived from the golden ratio.  Multiplying the
# row index by this value spreads the per-row seeds throughout the
# 32-bit hash space so that the rows behave as independent hash
# functions.
_SEED_STRIDE = 0x9E3779B1


class CountMinSketch:
    """A Count-Min Sketch with optional conservative-update support."""

    __slots__ = ("_w", "_d", "_table", "_seeds", "_total")

    def __init__(self, epsilon: float = 1e-3, delta: float = 1e-3) -> None:
        if not 0.0 < epsilon < 1.0:
            raise ValueError("epsilon must be in (0, 1)")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must be in (0, 1)")
        self._w = int(math.ceil(math.e / epsilon))
        self._d = int(math.ceil(math.log(1.0 / delta)))
        self._table: list[list[int]] = [[0] * self._w for _ in range(self._d)]
        self._seeds: list[int] = [(i + 1) * _SEED_STRIDE & 0xFFFFFFFF for i in range(self._d)]
        self._total = 0

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def width(self) -> int:
        return self._w

    @property
    def depth(self) -> int:
        return self._d

    @property
    def total(self) -> int:
        return self._total

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _columns(self, item: Hashable) -> Iterable[int]:
        for s in self._seeds:
            yield hash32(item, seed=s) % self._w

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #

    def update(self, item: Hashable, count: int = 1) -> None:
        """Increment the counter for *item* by *count*."""
        if count < 0:
            raise ValueError("negative counts are not supported")
        if count == 0:
            return
        for row, col in enumerate(self._columns(item)):
            self._table[row][col] += count
        self._total += count

    def conservative_update(self, item: Hashable, count: int = 1) -> None:
        """Update *item* using the conservative-update optimisation.

        Conservative update (Estan & Varghese, 2002) sets each counter
        to ``max(current, current_min + count)``.  This reduces error
        for low-frequency items by avoiding gratuitous increments of
        already-overcounting cells.
        """
        if count < 0:
            raise ValueError("negative counts are not supported")
        if count == 0:
            return
        cols = list(self._columns(item))
        current_min = min(self._table[r][c] for r, c in enumerate(cols))
        new_value = current_min + count
        for r, c in enumerate(cols):
            if self._table[r][c] < new_value:
                self._table[r][c] = new_value
        self._total += count

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def estimate(self, item: Hashable) -> int:
        """Return the upper-bound estimate of *item*'s frequency."""
        return min(self._table[row][col] for row, col in enumerate(self._columns(item)))

    def heavy_hitters(
        self, items: Iterable[Hashable], threshold: float = 0.01
    ) -> list[Hashable]:
        """Return the items whose estimated frequency exceeds *threshold* of the total."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        cutoff = threshold * self._total
        return [it for it in items if self.estimate(it) > cutoff]

    # ------------------------------------------------------------------ #
    # Composition
    # ------------------------------------------------------------------ #

    def merge(self, other: "CountMinSketch") -> None:
        """Add the counts of *other* into this sketch in place."""
        if self._w != other._w or self._d != other._d:
            raise ValueError("incompatible sketch dimensions")
        for r in range(self._d):
            mine, theirs = self._table[r], other._table[r]
            for c in range(self._w):
                mine[c] += theirs[c]
        self._total += other._total

    def __repr__(self) -> str:
        return f"CountMinSketch(w={self._w}, d={self._d}, total={self._total})"
