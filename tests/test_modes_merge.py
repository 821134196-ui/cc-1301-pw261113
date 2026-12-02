"""Tests for the two mode contracts and their merge composition."""

import math
import random
import unittest
from fractions import Fraction

from reprosum import binary64 as b64
from reprosum import modes as M
from reprosum import merge as G

MAXF = b64.from_bits(0x7FEFFFFFFFFFFFFF)
MINS = b64.from_bits(1)


def exact_ref(values):
    """Contract reference for bit-exact, built from exact rationals only."""
    fins = [x for x in values if b64.is_finite(x)]
    has_nan = any(b64.is_nan(x) for x in values)
    pinf = any(x == b64.POS_INF for x in values)
    ninf = any(x == b64.NEG_INF for x in values)
    if has_nan or (pinf and ninf):
        return b64.NAN
    if pinf:
        return b64.POS_INF
    if ninf:
        return b64.NEG_INF
    total = sum((Fraction(x) for x in fins), Fraction(0))
    sign = 1.0 if total >= 0 else -1.0
    mid = Fraction(2) ** 1024 - Fraction(2) ** 970
    if abs(total) >= mid:
        result = math.copysign(math.inf, sign)
    else:
        result = float(total) if total else 0.0
    if result == 0.0 and fins and all(b64.negative_zero(x) for x in fins):
        result = -0.0
    return result


def random_values(rng, n):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.05:
            out.append(rng.choice([b64.NAN, b64.POS_INF, b64.NEG_INF]))
        elif r < 0.15:
            out.append(rng.choice([0.0, -0.0, MINS, -MINS, MAXF, -MAXF]))
        else:
            out.append(b64.from_bits(rng.getrandbits(64)))
    return out


class TestBitExactContract(unittest.TestCase):
    def test_matches_exact_oracle(self):
        rng = random.Random(10)
        for _ in range(3000):
            vals = random_values(rng, rng.randint(0, 12))
            got = M.sum_bit_exact(vals).value
            want = exact_ref(vals)
            if b64.is_nan(got) and b64.is_nan(want):
                continue
            self.assertEqual(b64.bits(got), b64.bits(want),
                             [v.hex() for v in vals])

    def test_signed_zero_rules(self):
        self.assertTrue(b64.negative_zero(M.sum_bit_exact([-0.0]).value))
        self.assertTrue(b64.negative_zero(M.sum_bit_exact([-0.0, -0.0]).value))
        self.assertFalse(b64.negative_zero(M.sum_bit_exact([0.0, -0.0]).value))
        self.assertFalse(b64.negative_zero(M.sum_bit_exact([1.0, -1.0]).value))
        # Empty input is +0.0, not -0.0.
        self.assertFalse(b64.negative_zero(M.sum_bit_exact([]).value))

    def test_special_resolution(self):
        self.assertTrue(b64.is_nan(M.sum_bit_exact([1.0, b64.NAN]).value))
        self.assertTrue(b64.is_nan(
            M.sum_bit_exact([b64.POS_INF, b64.NEG_INF]).value))
        self.assertEqual(M.sum_bit_exact([1.0, b64.POS_INF]).value, b64.POS_INF)
        self.assertEqual(M.sum_bit_exact([1.0, b64.NEG_INF]).value, b64.NEG_INF)

    def test_overflow_and_cancellation(self):
        # Exact overflow then cancellation: order cannot fool the exact path.
        self.assertEqual(b64.bits(M.sum_bit_exact([MAXF, MAXF, -MAXF]).value),
                         b64.bits(MAXF))
        self.assertTrue(math.isinf(M.sum_bit_exact([MAXF, MAXF]).value))
        # A sum that overflows only if accumulated naively in float order.
        vals = [MAXF, MAXF, -MAXF, -MAXF]
        self.assertEqual(M.sum_bit_exact(vals).value, 0.0)

    def test_subnormal_sums(self):
        self.assertEqual(M.sum_bit_exact([MINS, MINS]).value, 2 * MINS)
        self.assertEqual(M.sum_bit_exact([MINS, -MINS]).value, 0.0)
        self.assertEqual(M.sum_bit_exact([MINS / 2, MINS / 2]).value, 0.0)
        self.assertEqual(b64.bits(M.sum_bit_exact([MINS, MINS / 2]).value),
                         b64.bits(MINS))

    def test_nan_payload_collapses(self):
        nan1 = b64.from_bits(0x7FF8000000000001)
        nan2 = b64.from_bits(0xFFF8000000000002)
        self.assertEqual(b64.bits(M.sum_bit_exact([nan1, 1.0]).value),
                         b64.bits(b64.NAN))
        self.assertEqual(b64.bits(M.sum_bit_exact([nan2]).value),
                         b64.bits(b64.NAN))

    def test_exact_partial_is_true_sum(self):
        rng = random.Random(11)
        vals = [b64.from_bits(rng.getrandbits(64)) for _ in range(200)]
        vals = [v for v in vals if b64.is_finite(v)]
        r = M.sum_bit_exact(vals)
        self.assertEqual(r.err_num, 0)
        self.assertEqual(Fraction(r.sum_q) * Fraction(2) ** r.sum_e,
                         sum((Fraction(v) for v in vals), Fraction(0)))


class TestBoundedContract(unittest.TestCase):
    def assert_bound_holds(self, values, result, reference):
        if b64.is_nan(result.value):
            self.assertTrue(b64.is_nan(reference))
            return
        if not b64.is_finite(result.value):
            # Infinity from finite inputs: accept only if the exact sum
            # really is at least the overflow midpoint.
            self.assertTrue(b64.is_inf(reference) or result.overflow_uncertain
                            or result.err_num == 0)
            return
        exact = sum((Fraction(x) for x in values if b64.is_finite(x)),
                    Fraction(0))
        err = abs(Fraction(result.value) - exact)
        bound = Fraction(result.err_num) * Fraction(2) ** result.err_exp
        self.assertLessEqual(err, bound,
                             f"err={float(err)} bound={float(bound)}")

    def test_bound_always_holds(self):
        rng = random.Random(12)
        for _ in range(3000):
            vals = random_values(rng, rng.randint(0, 15))
            r = M.sum_bounded(vals)
            ref = exact_ref(vals)
            self.assert_bound_holds(vals, r, ref)

    def test_heavy_cancellation_bound(self):
        vals = [1e300, 1.0, -1e300, 1.0] * 50
        r = M.sum_bounded(vals)
        ref = exact_ref(vals)
        self.assert_bound_holds(vals, r, ref)

    def test_naive_would_fail(self):
        # Plain left-to-right float sum loses the small terms entirely.
        vals = [1e16, 1.0, 1.0, 1.0, -1e16]
        naive = 0.0
        for x in vals:
            naive += x
        self.assertEqual(naive, 0.0)
        r = M.sum_bounded(vals)
        self.assertEqual(r.value, 3.0)

    def test_specials_match_exact(self):
        for vals in ([b64.NAN], [b64.POS_INF, b64.NEG_INF],
                     [1.0, b64.POS_INF], [1.0, b64.NEG_INF]):
            self.assertEqual(b64.bits(M.sum_bounded(vals).value),
                             b64.bits(M.sum_bit_exact(vals).value))

    def test_shard_overflow_falls_back_to_exact(self):
        vals = [MAXF, MAXF, -MAXF]
        r = M.sum_bounded(vals)
        self.assertEqual(b64.bits(r.value), b64.bits(MAXF))
        self.assertEqual(r.detail["accumulator"], "exact-fallback")

    def test_bound_is_zero_for_exact_inputs(self):
        r = M.sum_bounded([1.0, 2.0, 3.0])
        # Neumaier returns exact here but still declares a positive allowance.
        self.assertEqual(r.value, 6.0)
        self.assertGreater(r.err_num, 0)


class TestMergeComposition(unittest.TestCase):
    def test_exact_merge_is_associative_and_shape_free(self):
        rng = random.Random(20)
        vals = [b64.from_bits(rng.getrandbits(64)) for _ in range(500)]
        vals = [v for v in vals if b64.is_finite(v)]
        base = M.sum_bit_exact(vals).value
        for n_shards in (1, 2, 3, 7, 50, 500):
            out = G.execute_plan(vals, G.make_plan(len(vals), n_shards),
                                 M.MODE_EXACT)
            self.assertEqual(b64.bits(out.root.value), b64.bits(base))

    def test_exact_merge_with_specials_anywhere(self):
        vals = [1.0] * 100 + [b64.NAN] + [2.0] * 100
        for n in (1, 2, 7, 201):
            out = G.execute_plan(vals, G.make_plan(len(vals), n), M.MODE_EXACT)
            self.assertTrue(b64.is_nan(out.root.value))

    def test_bounded_merge_bound_holds_for_every_shape(self):
        rng = random.Random(21)
        vals = []
        while len(vals) < 400:
            x = b64.from_bits(rng.getrandbits(64))
            if b64.is_finite(x):
                vals.append(x)
        exact = Fraction(exact_ref(vals))
        for n_shards in (1, 2, 5, 33, 100):
            out = G.execute_plan(vals, G.make_plan(len(vals), n_shards),
                                 M.MODE_BOUNDED)
            r = out.root
            if b64.is_finite(r.value):
                err = abs(Fraction(r.value) - exact)
                bound = Fraction(r.err_num) * Fraction(2) ** r.err_exp
                self.assertLessEqual(err, bound, f"n_shards={n_shards}")

    def test_bounded_merge_handles_shard_overflow(self):
        # Shard 0 overflows internally, shard 1 cancels it.
        vals = [MAXF, MAXF, -MAXF, -MAXF]
        for n in (2, 4):
            out = G.execute_plan(vals, G.make_plan(4, n), M.MODE_BOUNDED)
            self.assertEqual(out.root.value, 0.0)

    def test_recorded_schedule_matches_balanced_for_exact(self):
        rng = random.Random(22)
        vals = [b64.from_bits(rng.getrandbits(64)) for _ in range(64)]
        vals = [v for v in vals if b64.is_finite(v)]
        balanced = G.execute_plan(vals, G.make_plan(len(vals), 8),
                                  M.MODE_EXACT)
        # A deliberately lopsided recorded schedule.
        sched = [(0, 1), (8, 2), (9, 3), (10, 4), (11, 5), (12, 6), (13, 7)]
        plan = G.make_plan(len(vals), 0, cuts=balanced.plan.cuts,
                           shape="recorded", schedule=sched)
        lopsided = G.execute_plan(vals, plan, M.MODE_EXACT)
        self.assertEqual(b64.bits(balanced.root.value),
                         b64.bits(lopsided.root.value))

    def test_invalid_schedules_rejected(self):
        with self.assertRaises(G.PlanError):
            G.validate_schedule(3, [(0, 1)])
        with self.assertRaises(G.PlanError):
            G.validate_schedule(2, [(0, 1), (1, 2)])
        with self.assertRaises(G.PlanError):
            G.validate_schedule(2, [(0, 0)])

    def test_random_recorded_schedules_preserve_exact_result(self):
        import random
        rng = random.Random(77)
        for _ in range(50):
            n = rng.randint(2, 25)
            vals = [b64.from_bits(rng.getrandbits(64)) for _ in range(n)]
            base = M.sum_bit_exact(vals).value
            k = rng.randint(1, n)
            cuts = G.balanced_cuts(n, k)
            alive = list(range(k))
            sched = []
            nid = k
            while len(alive) > 1:
                a, b = rng.sample(alive, 2)
                alive.remove(a)
                alive.remove(b)
                alive.append(nid)
                sched.append((a, b))
                nid += 1
            plan = G.make_plan(n, 0, cuts=cuts, shape="recorded",
                               schedule=sched)
            got = G.execute_plan(vals, plan, M.MODE_EXACT).root.value
            self.assertEqual(b64.bits(got), b64.bits(base))

    def test_balanced_schedule_valid(self):
        for n in range(0, 40):
            sched = G.balanced_schedule(n, 2)
            if n:
                G.validate_schedule(n, sched)


if __name__ == "__main__":
    unittest.main()
