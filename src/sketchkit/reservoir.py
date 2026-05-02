"""Reservoir sampling — uniform random sample over a stream of unknown length.

Implements Algorithm R (Vitter, 1985).  After processing *n* items every
item has been included in the reservoir of size *k* with probability
``k / n``.
"""
from __future__ import annotations

import random
from typing import Iterable, Iterator, List, TypeVar

T = TypeVar("T")

__all__ = ["ReservoirSampler"]


class ReservoirSampler:
    """A fixed-size uniform reservoir."""

    __slots__ = ("_k", "_buf", "_seen", "_rng")

    def __init__(self, k: int, seed: int | None = None) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self._k = k
        self._buf: list = []
        self._seen = 0
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def capacity(self) -> int:
        return self._k

    @property
    def seen(self) -> int:
        """Total number of items offered to the sampler so far."""
        return self._seen

    @property
    def sample(self) -> List:
        """A copy of the current reservoir."""
        return list(self._buf)

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self) -> Iterator:
        return iter(self._buf)

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #

    def offer(self, item: T) -> None:
        """Offer a new item to the sampler."""
        self._seen += 1
        if len(self._buf) < self._k:
            self._buf.append(item)
            return
        # With probability k / seen, replace a uniformly chosen reservoir slot.
        j = self._rng.randint(0, self._seen)
        if j < self._k:
            self._buf[j] = item

    def update(self, items: Iterable[T]) -> None:
        for x in items:
            self.offer(x)

    def reset(self) -> None:
        """Empty the reservoir without resetting the RNG state."""
        self._buf.clear()
        self._seen = 0

    def __repr__(self) -> str:
        return f"ReservoirSampler(k={self._k}, seen={self._seen})"
