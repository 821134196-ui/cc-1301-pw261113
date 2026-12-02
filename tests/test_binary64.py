"""Tests for the binary64 primitives."""

import math
import random
import unittest
from fractions import Fraction

from reprosum import binary64 as b64

MAXF = b64.from_bits(0x7FEFFFFFFFFFFFFF)
MINS = b64.from_bits(1)


def oracle_round(q: int, s: int) -> float:
    """Independent nearest-even reference using exact rationals."""
    f = Fraction(q) * (Fraction(2) ** s if s >= 0 else Fraction(1, 2 ** (-s)))
    sign = 1.0 if f.numerator >= 0 else -1.0
    mid = Fraction(2) ** 1024 - Fraction(2) ** 970
    if abs(f) >= mid:
        return math.copysign(math.inf, sign)  # tie rounds up: max finite is odd
    try:
        return float(f)
    except OverflowError:  # pragma: no cover - handled above
        return math.copysign(MAXF, sign)


class TestBitPatterns(unittest.TestCase):
    def test_roundtrip_all_classes(self):
        for u in (0, 0x8000000000000000, 1, 0x7FEFFFFFFFFFFFFF,
                  0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000):
            self.assertEqual(b64.bits(b64.from_bits(u)), u)

    def test_signed_zero_distinguished(self):
        self.assertNotEqual(b64.bits(0.0), b64.bits(-0.0))
        self.assertTrue(b64.negative_zero(-0.0))
        self.assertFalse(b64.negative_zero(0.0))

    def test_nan_payload_kept_until_canonicalised(self):
        payload = b64.from_bits(0x7FF8000000000123)
        self.assertTrue(b64.is_nan(payload))
        self.assertEqual(b64.bits(b64.canonicalize(payload)),
                         b64.bits(b64.NAN))
        self.assertEqual(b64.bits(b64.canonicalize(-payload)),
                         b64.bits(b64.NAN))

    def test_parse_word_roundtrip(self):
        for u in (0, 0x8000000000000000, 0x7FF8000000000123, 0x3FF0000000000000):
            self.assertEqual(b64.bits(b64.parse_word(b64.format_word(
                b64.from_bits(u)))), u)

    def test_parse_word_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            b64.parse_word("3ff")


class TestDecompose(unittest.TestCase):
    def test_finite_roundtrip(self):
        rng = random.Random(1)
        for _ in range(20000):
            x = b64.from_bits(rng.getrandbits(64))
            if not b64.is_finite(x):
                continue
            q, e = b64.decompose(x)
            self.assertEqual(Fraction(q) * Fraction(2) ** e, Fraction(x))

    def test_subnormal_and_max(self):
        for x in (MINS, b64.from_bits(0x000FFFFFFFFFFFFF), MAXF):
            q, e = b64.decompose(x)
            self.assertEqual(Fraction(q) * Fraction(2) ** e, Fraction(x))


class TestRounding(unittest.TestCase):
    def test_identity_on_every_finite_class(self):
        rng = random.Random(2)
        cases = [MAXF, -MAXF, MINS, -MINS, b64.from_bits(0x0010000000000000),
                 b64.from_bits(0x000FFFFFFFFFFFFF), 0.0, -0.0, 1.0, -1.0]
        for _ in range(30000):
            x = b64.from_bits(rng.getrandbits(64))
            if b64.is_finite(x):
                cases.append(x)
        for x in cases:
            q, e = b64.decompose(x)
            got = b64.round_to_binary64(q, e, negative_zero=b64.negative_zero(x))
            self.assertEqual(b64.bits(got), b64.bits(x),
                             f"roundtrip failed for {x.hex()}")

    def test_against_rational_oracle(self):
        rng = random.Random(3)
        cases = [(1, -1075), (3, -1076), (1, -1076), (3, -1075),
                 (2 ** 53 - 1, 971), (2 ** 54 - 1, 970), (2 ** 54, 970),
                 (2 ** 53, 972)]
        for _ in range(8000):
            cases.append((rng.getrandbits(rng.randint(1, 120))
                          * rng.choice([1, -1]), rng.randint(-1200, 1000)))
        for q, s in cases:
            got = b64.round_to_binary64(q, s)
            want = oracle_round(q, s)
            self.assertEqual(b64.bits(got), b64.bits(want), f"{q} * 2**{s}")

    def test_overflow_tie_goes_to_infinity(self):
        # Exact overflow midpoint (2**54 - 1) * 2**970 rounds up to infinity.
        self.assertTrue(math.isinf(b64.round_to_binary64(2 ** 54 - 1, 970)))
        # The largest finite value is (2**54 - 2) * 2**970; one ulp below is
        # (2**54 - 4).  (2**54 - 3) is an exact tie, and nearest-even picks
        # the even low neighbour.
        self.assertEqual(b64.round_to_binary64(2 ** 54 - 2, 970), MAXF)
        self.assertEqual(b64.round_to_binary64(2 ** 54 - 3, 970),
                         b64.from_bits(0x7FEFFFFFFFFFFFFE))
        self.assertEqual(b64.round_to_binary64(2 ** 54 - 4, 970),
                         b64.from_bits(0x7FEFFFFFFFFFFFFE))

    def test_underflow_ties(self):
        self.assertEqual(b64.bits(b64.round_to_binary64(1, -1075)), 0)  # tie -> 0
        self.assertEqual(b64.round_to_binary64(3, -1076), MINS)
        self.assertEqual(b64.round_to_binary64(3, -1075), 2 * MINS)  # tie -> even

    def test_negative_zero_flag(self):
        self.assertTrue(b64.negative_zero(
            b64.round_to_binary64(0, 0, negative_zero=True)))
        self.assertFalse(b64.negative_zero(b64.round_to_binary64(0, 0)))

    def test_overflow_saturates_to_signed_infinity(self):
        self.assertEqual(b64.round_to_binary64(10 ** 400, 0), b64.POS_INF)
        self.assertEqual(b64.round_to_binary64(-(10 ** 400), 0), b64.NEG_INF)


class TestClassify(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(b64.describe(b64.NAN)["kind"], "nan")
        self.assertEqual(b64.describe(b64.POS_INF)["kind"], "posinf")
        self.assertEqual(b64.describe(b64.NEG_INF)["kind"], "neginf")
        self.assertEqual(b64.describe(1.0)["kind"], "finite")
        self.assertTrue(b64.describe(-0.0)["negative_zero"])


if __name__ == "__main__":
    unittest.main()
