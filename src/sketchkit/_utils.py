"""Small numeric helpers shared by the sketches."""
from __future__ import annotations


def round_up_to_byte(n: int) -> int:
    """Return the number of bytes needed to hold *n* bits."""
    return (n + 7) // 8


def popcount_bytes(buf: bytes | bytearray) -> int:
    """Count the number of set bits in *buf*."""
    # int.bit_count() is the fastest path on CPython 3.10+.
    return int.from_bytes(buf, "little").bit_count()


def leading_zeros(value: int, width: int) -> int:
    """Number of leading zero bits in *value* assuming a *width*-bit field."""
    if value == 0:
        return width
    return width - value.bit_length()
