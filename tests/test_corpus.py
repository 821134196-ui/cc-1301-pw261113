"""Runs the exact small-sample corpus through every execution path."""

import unittest

from reprosum import binary64 as b64
from reprosum import merge as G
from reprosum import modes as M
from tests import corpus as C


def _run_all_shapes(values, mode):
    """Yield (label, result_bits) for flat and several merge shapes."""
    yield "flat", M.contribute(values, mode).value
    n = len(values)
    for n_shards in (1, 2, 3, max(1, n)):
        plan = G.make_plan(n, n_shards)
        yield f"balanced/{n_shards}", G.execute_plan(values, plan, mode).root.value
    if n >= 2:
        # A maximally lopsided recorded schedule: merge 0+1, then that node
        # with 2, then with 3, ... Node ids n, n+1, ... are produced in order.
        sched = [(0, 1)]
        for i in range(2, n):
            sched.append((n + i - 2, i))
        plan = G.make_plan(n, 0, cuts=G.balanced_cuts(n, n),
                           shape="recorded", schedule=sched)
        yield "lopsided", G.execute_plan(values, plan, mode).root.value


class TestReferenceCorpus(unittest.TestCase):
    def test_corpus_well_formed(self):
        self.assertGreaterEqual(len(C.CASES), 20)
        names = [c["name"] for c in C.CASES]
        self.assertEqual(len(names), len(set(names)))
        for c in C.CASES:
            self.assertEqual(len(c["expected"]), 16, c["name"])

    def test_bit_exact_every_shape(self):
        for case in C.CASES:
            want = b64.parse_word(case["expected"])
            for label, got in _run_all_shapes(case["values"], M.MODE_EXACT):
                ok = (b64.is_nan(got) and b64.is_nan(want)) or \
                    b64.bits(got) == b64.bits(want)
                self.assertTrue(
                    ok, f"{case['name']} [{label}]: got {b64.format_word(got)} "
                        f"want {case['expected']} ({case['why']})")

    def test_bounded_agrees_on_specials_and_small_cases(self):
        for case in C.CASES:
            want = b64.parse_word(case["expected"])
            for label, got in _run_all_shapes(case["values"], M.MODE_BOUNDED):
                if b64.is_nan(want):
                    self.assertTrue(b64.is_nan(got), f"{case['name']} [{label}]")
                elif b64.is_inf(want):
                    self.assertEqual(b64.bits(got), b64.bits(want),
                                     f"{case['name']} [{label}]")
                elif not b64.is_finite(got):
                    self.fail(f"{case['name']} [{label}]: bounded overflowed "
                              f"on finite-input case")

    def test_bounded_matches_exact_on_reference_cases(self):
        # The corpus is small enough that compensated summation is exact or
        # within one ulp; require the value to equal the reference exactly
        # except where cancellation makes the last bit genuinely sensitive.
        for case in C.CASES:
            want = b64.parse_word(case["expected"])
            if not b64.is_finite(want) or b64.is_nan(want):
                continue
            got = M.sum_bounded(case["values"]).value
            if b64.bits(got) != b64.bits(want):
                # Check it is within the declared bound instead.
                diff = M.pair_add(
                    (b64.decompose(got)[0], b64.decompose(got)[1]),
                    (-b64.decompose(want)[0], -b64.decompose(want)[1]))
                r = M.sum_bounded(case["values"])
                self.assertLessEqual(
                    abs(diff[0]) * 2.0 ** diff[1],
                    r.error_abs(), f"{case['name']}")


if __name__ == "__main__":
    unittest.main()
