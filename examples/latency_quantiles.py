"""Approximate p50 / p99 / p999 latency from a stream of measurements."""
from __future__ import annotations

import random

from sketchkit import TDigest


def main() -> None:
    rng = random.Random(0)
    td = TDigest(delta=200)
    n = 200_000

    for _ in range(n):
        # 99% normal traffic, 1% slow tail.
        if rng.random() < 0.99:
            td.add(rng.gauss(50.0, 10.0))
        else:
            td.add(rng.gauss(500.0, 200.0))

    for q in (0.5, 0.9, 0.99, 0.999):
        print(f"p{int(q * 1000):>4}  = {td.quantile(q):.2f} ms")


if __name__ == "__main__":
    main()
