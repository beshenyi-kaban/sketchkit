"""Streaming quantile estimation via the t-digest (Dunning, 2019).

A t-digest summarises the distribution of a stream of real numbers as a
collection of weighted *centroids*.  The maximum weight of each
centroid depends on its quantile location: centroids near the tails
are kept small (giving high accuracy at p99 / p999), while centroids
near the median are allowed to grow large.

The bound used here is the K_2 scale function::

    max_weight(q) = 4 * n * q * (1 - q) / delta

where *n* is the total count seen so far and *delta* (the compression
parameter) controls accuracy versus space.
"""
from __future__ import annotations

import bisect
import math
from typing import Iterable, List

__all__ = ["TDigest"]


class TDigest:
    """A streaming t-digest with batched insertion."""

    def __init__(self, delta: float = 100.0) -> None:
        if delta <= 1.0:
            raise ValueError("delta must be > 1")
        self._delta = float(delta)
        # Sorted parallel arrays: means and weights of centroids.
        self._means: List[float] = []
        self._weights: List[float] = []
        self._total: float = 0.0
        # Buffer raw samples for batched insertion.
        self._buf: List[float] = []
        self._buf_max = max(64, int(delta))

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def total(self) -> float:
        return self._total

    @property
    def num_centroids(self) -> int:
        self._flush()
        return len(self._means)

    # ------------------------------------------------------------------ #
    # Insertion
    # ------------------------------------------------------------------ #

    def add(self, value: float, weight: float = 1.0) -> None:
        """Add a single sample of given *weight*."""
        if weight <= 0:
            raise ValueError("weight must be positive")
        self._buf.append(float(value))
        self._total += weight
        if len(self._buf) >= self._buf_max:
            self._flush()

    def update(self, values: Iterable[float]) -> None:
        for v in values:
            self.add(v)

    def _flush(self) -> None:
        if not self._buf:
            return
        for v in sorted(self._buf):
            self._insert_one(v, 1.0)
        self._buf.clear()

    # ------------------------------------------------------------------ #
    # Centroid management
    # ------------------------------------------------------------------ #

    def _k_size(self, q: float) -> float:
        """Maximum allowable weight for a centroid located at quantile *q*."""
        return 4.0 * self._total * q * (1.0 - q) / self._delta

    def _insert_one(self, value: float, weight: float) -> None:
        if not self._means:
            self._means.append(value)
            self._weights.append(weight)
            return

        idx = bisect.bisect_left(self._means, value)

        # Inspect the neighbouring centroids and choose the closest one
        # that still has spare capacity.
        candidates: list[int] = []
        if idx > 0:
            candidates.append(idx - 1)
        if idx < len(self._means):
            candidates.append(idx)

        # Cumulative weight up to (but not including) the first candidate.
        cum = sum(self._weights[: candidates[0]])

        best: int | None = None
        best_dist = math.inf
        running = cum
        for j in candidates:
            d = abs(self._means[j] - value)
            q = (running + self._weights[j] / 2.0) / self._total
            if self._weights[j] + weight <= self._k_size(q) and d < best_dist:
                best = j
                best_dist = d
            running += self._weights[j]

        if best is None:
            # No neighbour has room for one more sample: open a new centroid.
            self._means.insert(idx, value)
            self._weights.insert(idx, weight)
        else:
            new_weight = self._weights[best] + weight
            # Weighted mean update.
            self._means[best] += (value - self._means[best]) * weight / new_weight
            self._weights[best] = new_weight

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def quantile(self, q: float) -> float:
        """Return the estimated value at quantile *q* (0 ≤ q ≤ 1)."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        self._flush()
        n = len(self._means)
        if n == 0:
            return float("nan")
        if n == 1:
            return self._means[0]

        target = q * self._total
        cum = 0.0
        for i, w in enumerate(self._weights):
            mid = cum + w / 2.0
            if mid >= target:
                if i == 0:
                    return self._means[0]
                left_mid = cum - self._weights[i - 1] / 2.0
                t = (target - left_mid) / (mid - left_mid)
                return self._means[i - 1] + t * (self._means[i] - self._means[i - 1])
            cum += w
        return self._means[-1]

    def cdf(self, value: float) -> float:
        """Approximate cumulative distribution P[X <= value]."""
        self._flush()
        if not self._means:
            return float("nan")
        if value < self._means[0]:
            return 0.0
        if value > self._means[-1]:
            return 1.0
        cum = 0.0
        for i, m in enumerate(self._means):
            w = self._weights[i]
            if m >= value:
                if i == 0:
                    return (w / 2.0) / self._total
                prev_m, prev_w = self._means[i - 1], self._weights[i - 1]
                left = cum - prev_w / 2.0
                right = cum + w / 2.0
                t = (value - prev_m) / (m - prev_m)
                return (left + t * (right - left)) / self._total
            cum += w
        return 1.0

    # ------------------------------------------------------------------ #
    # Composition
    # ------------------------------------------------------------------ #

    def merge(self, other: "TDigest") -> None:
        """Merge centroids of *other* into this digest."""
        self._flush()
        other._flush()
        # Combine and re-insert in random order to avoid pathological growth.
        pairs = list(zip(other._means, other._weights))
        for v, w in pairs:
            self._total += w
            self._insert_one(v, w)

    def __repr__(self) -> str:
        return f"TDigest(delta={self._delta}, n={self._total}, centroids={len(self._means)})"
