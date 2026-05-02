"""Hashing primitives shared by the sketch implementations.

All sketches use 32-bit MurmurHash3 (via the :mod:`mmh3` C extension) as
their underlying hash function. Where multiple independent hashes are
required, we apply the Kirsch–Mitzenmacher trick

    h_i(x) = h1(x) + i * h2(x)

which provides asymptotically equivalent guarantees for Bloom filters
and similar structures while computing only two real hashes per item.
"""
from __future__ import annotations

from typing import Tuple, Union

import mmh3

_MASK32 = (1 << 32) - 1

Hashable = Union[str, bytes, bytearray, int, float]


def _to_bytes(item: Hashable) -> bytes:
    """Coerce *item* to a stable byte representation for hashing."""
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    return repr(item).encode("utf-8")


def hash32(item: Hashable, seed: int = 0) -> int:
    """Return an unsigned 32-bit MurmurHash3 of *item*."""
    return mmh3.hash(_to_bytes(item), seed=seed, signed=False)


def hash64(item: Hashable, seed: int = 0) -> int:
    """Return the lower 64 bits of MurmurHash3-x64-128 of *item*."""
    lo, _ = mmh3.hash64(_to_bytes(item), seed=seed, signed=False)
    return lo


def double_hash(item: Hashable, seed: int = 0) -> Tuple[int, int]:
    """Return two 32-bit hashes derived from a single 64-bit MurmurHash.

    Used by Bloom filters and other structures that need *k* independent
    hash positions per item without paying for *k* hashes.
    """
    h = hash64(item, seed=seed)
    h1 = h & _MASK32
    h2 = (h >> 32) & _MASK32
    return h1, h2
