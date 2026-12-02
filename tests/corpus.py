"""Exact small-sample reference corpus with hand-derivable expectations.

Each case fixes an input list and the expected result bit pattern.  The
expectations were derived from IEEE-754 rules and exact rational arithmetic
(see ``why``), not by running this implementation; several classic traps are
included.  ``test_reference_corpus`` checks them under both modes, flat and
merely-sharded, and after a lopsided merge.

Notation in ``why``: "ulp" is the subnormal spacing 2**-1074 unless stated.
"""

NAN = "7ff8000000000000"
POS_INF = "7ff0000000000000"
NEG_INF = "fff0000000000000"
POS_ZERO = "0000000000000000"
NEG_ZERO = "8000000000000000"
MAX_FINITE = "7fefffffffffffff"


def case(name, values, expected, why):
    return {"name": name, "values": values, "expected": expected, "why": why}


def bits16(u):
    import struct
    return struct.unpack("<d", struct.pack("<Q", u))[0]


MINS = bits16(1)          # 2**-1074
MINS2 = bits16(2)         # 2**-1073
# NOTE: ``2.0 ** -1075`` is *not* representable; Python rounds it to 0.0.  A
# half ulp can only be expressed as an exact sum, so tie cases are built from
# integer words below rather than from this literal.


CASES = [
    # ---- signed zero -------------------------------------------------
    case("empty input", [], POS_ZERO, "no negative terms"),
    case("single -0.0", [-0.0], NEG_ZERO, "IEEE 6.3: all inputs -0.0"),
    case("two -0.0", [-0.0, -0.0], NEG_ZERO, "all inputs -0.0"),
    case("+0.0 and -0.0", [0.0, -0.0], POS_ZERO, "not all inputs are -0.0"),
    case("1 + -1", [1.0, -1.0], POS_ZERO, "cancellation is +0.0"),

    # ---- basic exactness --------------------------------------------
    case("1+2+3", [1.0, 2.0, 3.0], "4018000000000000", "6.0 = 0x1.8p+2"),
    case("1e16+1+1+1-1e16", [1e16, 1.0, 1.0, 1.0, -1e16],
         "4008000000000000", "exactly 3.0; naive left-to-right gives 0.0"),
    case("2**53 + 1", [float(2 ** 53), 1.0],
         "4340000000000000", "tie 2**53+1 between 2**53 (even) and +2"),
    case("2**53 + 1 + 1", [float(2 ** 53), 1.0, 1.0],
         "4340000000000001", "exact sum 2**53+2 is representable"),

    # 0.1 = 0x1.999999999999ap-4, 0.2 = 0x1.999999999999ap-3,
    # 0.3 = 0x1.3333333333333p-2 (all themselves rounded literals).
    # The exact rational sum of the three literals is
    # 0x1.3333333333332ffff...p-1, whose nearest double is
    # 0x1.3333333333333p-1 = 0x3fe3333333333333 (0.5999999999999999...),
    # NOT the double nearest 0.6 and NOT the naive 0.30000000000000004 path.
    case("0.1+0.2+0.3", [0.1, 0.2, 0.3],
         "3fe3333333333333", "exact rational sum of the three literals"),

    # ---- subnormals and underflow ------------------------------------
    case("minsub + minsub", [MINS, MINS],
         "0000000000000002", "2 * 2**-1074"),
    case("minsub - minsub", [MINS, -MINS], POS_ZERO, "exact cancellation"),
    # Every float is an integer multiple of 2**-1074, so a sum of floats is
    # exactly representable in the subnormal range and can never tie or
    # underflow to zero unless it is exactly zero.
    case("minsub x3", [MINS, MINS, MINS],
         "0000000000000003", "3 * 2**-1074 is exact"),
    case("minsub + 2ulp", [MINS, MINS2],
         "0000000000000003", "3 * 2**-1074 is exact"),
    case("2ulp - minsub", [MINS2, -MINS], "0000000000000001", "2u - u = u"),

    # ---- overflow ----------------------------------------------------
    case("max + max", [bits16(0x7FEFFFFFFFFFFFFF)] * 2, POS_INF,
         "exact sum is above the overflow midpoint"),
    case("-max - max", [bits16(0xFFEFFFFFFFFFFFFF)] * 2, NEG_INF,
         "symmetric to the positive case"),
    case("max + max - max", [bits16(0x7FEFFFFFFFFFFFFF)] * 2
         + [bits16(0xFFEFFFFFFFFFFFFF)], MAX_FINITE,
         "exact sum is max finite, regardless of intermediate overflow"),
    case("1e308 + 1e308 - 1e308 - 1e308", [1e308, 1e308, -1e308, -1e308],
         POS_ZERO, "exact sum zero; needs no intermediate overflow"),
    case("3 * max", [bits16(0x7FEFFFFFFFFFFFFF)] * 3, POS_INF,
         "3x max is far above the overflow midpoint"),

    # ---- non-finite --------------------------------------------------
    case("1 + nan", [1.0, float("nan")], NAN, "NaN propagates"),
    case("nan payload", [bits16(0xFFF8000000000123)], NAN,
         "sign and payload normalise to canonical quiet NaN"),
    case("inf + inf", [float("inf"), float("inf")], POS_INF, "same sign"),
    case("-inf + -inf", [float("-inf"), float("-inf")], NEG_INF, "same sign"),
    case("inf - inf", [float("inf"), float("-inf")], NAN, "indeterminate"),
    case("-inf + 1", [float("-inf"), 1.0], NEG_INF, "single inf propagates"),
    case("nan beats inf", [float("inf"), float("-inf"), float("nan")], NAN,
         "NaN takes precedence over inf-inf"),
]
