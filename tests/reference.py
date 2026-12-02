"""Shared exact references and helpers for the test suite.

Nothing here is used by the library; these are independent oracles.
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

from reprosum import binary64 as b64

MAX_FINITE = b64.from_bits(0x7FEFFFFFFFFFFFFF)
MIN_SUB = b64.from_bits(1)


def round_fraction_to_binary64(exact: Fraction) -> float:
    """Nearest-even binary64 of an exact rational, without OverflowError traps.

    ``float(Fraction)`` raises on overflow instead of returning infinity, so
    the overflow region is decided explicitly against the overflow midpoint.
    """
    if exact == 0:
        return 0.0
    sign = -1.0 if exact < 0 else 1.0
    a = abs(exact)
    mid = Fraction(2) ** 1024 - Fraction(2) ** 970
    if a > mid:
        return math.copysign(math.inf, sign)
    if a == mid:
        # The overflow midpoint; max finite is odd, infinity is the even side.
        return math.copysign(math.inf, sign)
    with localcontext() as ctx:
        ctx.prec = 1200
        ctx.Emax = 999999
        ctx.Emin = -999999
        d = Decimal(a.numerator) / Decimal(a.denominator)
        try:
            cand = float(d)
        except OverflowError:  # pragma: no cover - a <= mid above
            cand = MAX_FINITE
    fc = Fraction(cand)
    if fc == a:
        return math.copysign(cand, sign)
    other = math.nextafter(cand, 0.0 if a < fc else math.inf)
    if Fraction(other) == a:
        return math.copysign(other, sign)
    d_cand, d_other = abs(fc - a), abs(Fraction(other) - a)
    if d_other < d_cand or (d_other == d_cand and (b64.bits(other) & 1) == 0):
        return math.copysign(other, sign)
    return math.copysign(cand, sign)


def exact_sum(values) -> Fraction:
    return sum((Fraction(v) for v in values), Fraction(0))


def reference_result(values) -> float:
    """bit-exact contract reference, built from exact rationals."""
    fins = [v for v in values if b64.is_finite(v)]
    has_nan = any(b64.is_nan(v) for v in values)
    has_posinf = any(v == b64.POS_INF for v in values)
    has_neginf = any(v == b64.NEG_INF for v in values)
    if has_nan or (has_posinf and has_neginf):
        return b64.NAN
    if has_posinf:
        return b64.POS_INF
    if has_neginf:
        return b64.NEG_INF
    exact = exact_sum(fins)
    result = round_fraction_to_binary64(exact)
    if result == 0.0 and fins and all(b64.negative_zero(v) for v in fins):
        result = -0.0
    return result


def same_bits(a: float, b: float) -> bool:
    """Bit equality, treating all NaNs as equal (canonical form expected)."""
    if b64.is_nan(a) and b64.is_nan(b):
        return True
    return b64.bits(a) == b64.bits(b)
