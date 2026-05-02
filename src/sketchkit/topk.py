"""Approximate Top-K via the Space-Saving algorithm.

Maintains at most *k* monitored items.  On each event:

  * If the item is currently monitored, increment its counter.
  * Otherwise, evict the entry with the smallest counter, replacing it
    with the new item whose counter is set to ``min + weight``.  The
    over-estimation error of the new item is bounded by the previous
    minimum counter (Metwally et al., 2005).

For sufficiently skewed streams this gives the heaviest *k* items with
small bounded error.
"""
from __future__ import annotations

from typing import Hashable, List, Tuple

import heapq

__all__ = ["TopK"]


class TopK:
    """A Space-Saving Top-K sketch."""

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self._k = k
        self._counts: dict[Hashable, int] = {}
        self._errors: dict[Hashable, int] = {}
        self._total: int = 0

    @property
    def capacity(self) -> int:
        return self._k

    @property
    def total(self) -> int:
        return self._total

    def __len__(self) -> int:
        return len(self._counts)

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #

    def offer(self, item: Hashable, weight: int = 1) -> None:
        """Record one or more occurrences of *item*."""
        if weight <= 0:
            raise ValueError("weight must be positive")
        self._total += weight

        if item in self._counts:
            self._counts[item] += weight
            return

        if len(self._counts) < self._k:
            self._counts[item] = weight
            self._errors[item] = 0
            return

        # Evict the smallest-count entry.
        victim = min(self._counts, key=self._counts.get)  # type: ignore[arg-type]
        carry = self._counts.pop(victim)
        self._errors.pop(victim, None)
        self._counts[item] = carry + weight
        self._errors[item] = carry

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def estimate(self, item: Hashable) -> int:
        """Estimated frequency of *item* (0 if not monitored)."""
        return self._counts.get(item, 0)

    def error(self, item: Hashable) -> int:
        """Maximum over-count for *item*'s estimate."""
        return self._errors.get(item, 0)

    def top(self, n: int | None = None) -> List[Tuple[Hashable, int]]:
        """Return the heaviest *n* (item, count) pairs in descending order."""
        n = n or self._k
        return heapq.nlargest(n, self._counts.items(), key=lambda kv: kv[1])

    def items(self) -> List[Tuple[Hashable, int]]:
        """All currently monitored (item, count) pairs."""
        return list(self._counts.items())

    def __repr__(self) -> str:
        return f"TopK(k={self._k}, monitored={len(self._counts)}, total={self._total})"
