"""Estimate distinct user IDs in an event log using HyperLogLog."""
from __future__ import annotations

import random

from sketchkit import HyperLogLog


def main() -> None:
    rng = random.Random(0)
    hll = HyperLogLog(precision=14)
    n_distinct = 500_000

    for _ in range(2_000_000):
        # Mix of repeated and new IDs.
        uid = f"user-{rng.randint(0, n_distinct - 1)}"
        hll.add(uid)

    print(f"true distinct        = {n_distinct}")
    print(f"HLL estimate         = {len(hll)}")
    print(f"relative error       = {abs(len(hll) - n_distinct) / n_distinct:.4f}")


if __name__ == "__main__":
    main()
