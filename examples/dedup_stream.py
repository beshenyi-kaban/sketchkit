"""Use a Bloom filter to deduplicate a stream of records."""
from __future__ import annotations

import random

from sketchkit import BloomFilter


def main() -> None:
    rng = random.Random(0)
    bf = BloomFilter(capacity=200_000, error_rate=0.001)

    forwarded = 0
    suppressed = 0
    for _ in range(500_000):
        key = f"event-{rng.randint(0, 200_000)}"
        if key in bf:
            suppressed += 1
        else:
            bf.add(key)
            forwarded += 1

    print(f"forwarded   = {forwarded}")
    print(f"suppressed  = {suppressed}")
    print(f"expected fpr= {bf.expected_fpr():.5f}")


if __name__ == "__main__":
    main()
