"""IEEE-754 binary64 primitives shared by every summation mode.

The conversions here do not rely on the host's implicit rounding of
``a / b`` or ``int -> float``.  Those raise on overflow instead of producing
signed infinity, and cannot express the exact omission rules we need.  All
rounding is implemented explicitly with integer arithmetic so the semantics
are identical on any CPython >= 3.9 and testable against ``Fraction``.

Covered by construction:

* every finite binary64, including subnormals and signed zero,
* nearest-even ties, including the overflow tie and the underflow tie,
* the exact overflow threshold ``(2**1024 - 2**970)``,
* NaN normalisation to one canonical bit pattern.
"""

from __future__ import annotations

import math
import struct

SIGN = 1 << 63
MANT_MASK = (1 << 52) - 1
EXP_MASK = ((1 << 11) - 1) << 52
MAX_FINITE_Q = (1 << 53) - 1
MAX_FINITE_S = 971  # 2**1024 - 2**970 == (2**53 - 1) * 2**971

POS_INF = struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000000))[0]
NEG_INF = struct.unpack("<d", struct.pack("<Q", 0xFFF0000000000000))[0]
#: Canonical quiet NaN: sign clear, payload zero.  Every produced NaN is
#: mapped to these bits so results compare bit-for-bit.
NAN = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000))[0]


def bits(x: float) -> int:
    """Raw 64-bit pattern of *x* as an unsigned integer."""
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(u: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", u & 0xFFFFFFFFFFFFFFFF))[0]


def is_nan(x: float) -> bool:
    u = bits(x)
    return (u & EXP_MASK) == EXP_MASK and (u & MANT_MASK) != 0


def is_inf(x: float) -> bool:
    u = bits(x)
    return (u & EXP_MASK) == EXP_MASK and (u & MANT_MASK) == 0


def is_finite(x: float) -> bool:
    return (bits(x) & EXP_MASK) != EXP_MASK


def canonicalize(x: float) -> float:
    """Collapse all NaN payloads/signs to :data:`NAN`; leave others alone."""
    return NAN if is_nan(x) else x


def negative_zero(x: float) -> bool:
    return bits(x) == SIGN


def decompose(x: float) -> tuple[int, int]:
    """Return ``(q, e)`` with ``x == q * 2**e`` exactly and ``e == 0`` for 0.

    ``x`` must be finite.  ``q`` is a signed integer; every binary64 is a
    dyadic rational, so this is always exact.
    """
    if x == 0.0:
        return 0, 0
    num, den = x.as_integer_ratio()
    return num, -(den.bit_length() - 1)


def round_to_binary64(q: int, s: int, *, negative_zero: bool = False) -> float:
    """Correctly rounded (nearest-even) value of ``q * 2**s``.

    ``q`` and ``s`` are arbitrary Python integers, so the exact sum of many
    floats can be rounded on its own terms without intermediate overflow.
    Ties at the overflow midpoint round to infinity, exactly as IEEE 754
    specifies; values at most half a subnormal round to signed zero.  Set
    *negative_zero* to return ``-0.0`` when the result is zero.
    """
    if q == 0:
        return from_bits(SIGN) if negative_zero else 0.0
    sign = SIGN if q < 0 else 0
    a = -q if q < 0 else q

    # E is floor(log2(a * 2**s)).
    E = a.bit_length() - 1 + s

    # Underflow boundary.  2**-1075 is the exact tie between 0 and the
    # smallest subnormal, and ties go to even (zero).
    if E < -1075:
        return from_bits(sign)
    if E == -1075:
        # a is a power of two exactly when it is the sole leading bit.
        return from_bits(sign) if a == 1 << (a.bit_length() - 1) else from_bits(sign | 1)

    # Quantum exponent: 2**(E-52) for normals, 2**-1074 for subnormals.
    qexp = E - 52
    if qexp < -1074:
        qexp = -1074
    drop = qexp - s
    if drop <= 0:
        m = a << -drop
        rem = 0
        half = 0
        tie = False
    else:
        m, rem = divmod(a, 1 << drop)
        half = 1 << (drop - 1)
        tie = rem == half and (m & 1) == 1
    if rem > half or tie:
        m += 1
    if m == 0:
        return from_bits(sign)

    if qexp == -1074 and m < 1 << 52:
        return from_bits(sign | m)  # subnormal (m >= 1)

    # Normal: m is in [2**52, 2**53] (the top end can carry).
    if m >= 1 << 53:
        m >>= 1
        qexp += 1
    exp_field = qexp + 52 + 1023
    if exp_field >= 0x7FF:
        return from_bits(sign | 0x7FF0000000000000)
    if exp_field <= 0:
        # Only reachable if m < 2**52 above; kept as a defensive check.
        return from_bits(sign | (m >> (1 - exp_field)))
    return from_bits(sign | (exp_field << 52) | (m - (1 << 52)))


def format_word(x: float) -> str:
    """Stable 16-hex-digit serialisation of a float's bit pattern."""
    return f"{bits(x):016x}"


def parse_word(word: str) -> float:
    """Inverse of :func:`format_word`; accepts optional ``0x`` prefix."""
    w = word.strip().lower()
    if w.startswith("0x"):
        w = w[2:]
    if len(w) != 16:
        raise ValueError(f"expected 16 hex digits, got {word!r}")
    return from_bits(int(w, 16))


def describe(x: float) -> dict:
    """JSON-friendly classification used in run records."""
    if is_nan(x):
        kind = "nan"
    elif x == POS_INF:
        kind = "posinf"
    elif x == NEG_INF:
        kind = "neginf"
    else:
        kind = "finite"
    return {"bits": format_word(x), "kind": kind, "negative_zero": negative_zero(x)}




__all__ = [
    "SIGN",
    "POS_INF",
    "NEG_INF",
    "NAN",
    "bits",
    "from_bits",
    "is_nan",
    "is_inf",
    "is_finite",
    "canonicalize",
    "negative_zero",
    "decompose",
    "round_to_binary64",
    "format_word",
    "parse_word",
    "describe",
]
