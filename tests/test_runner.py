"""Tests for manifests, replay, verification, and the concurrency layer."""

import copy
import json
import unittest

from reprosum import binary64 as b64
from reprosum import concurrent as C
from reprosum import inputs as si
from reprosum import merge as G
from reprosum import modes as M
from reprosum import runner as R


def spec(dist="wide", count=2000, seed=1):
    return si.make_generated_spec(dist, count, seed)


class TestInputs(unittest.TestCase):
    def test_generator_is_stable(self):
        a = si.generate("mixed", 200, 99)
        b = si.generate("mixed", 200, 99)
        self.assertEqual([b64.bits(x) for x in a], [b64.bits(x) for x in b])

    def test_generator_differs_by_seed(self):
        a = si.generate("wide", 100, 1)
        b = si.generate("wide", 100, 2)
        self.assertNotEqual([b64.bits(x) for x in a], [b64.bits(x) for x in b])

    def test_nan_payloads_survive_explicit_roundtrip(self):
        vals = [b64.from_bits(0xFFF8000000000007), b64.from_bits(0x7FF0000000000001),
                -0.0, 0.0, b64.from_bits(1)]
        for compact in (False, True):
            s = si.make_explicit_spec(vals, compact=compact)
            back, _ = si.materialize(s)
            self.assertEqual([b64.bits(x) for x in vals],
                             [b64.bits(x) for x in back])

    def test_digest_mismatch_rejected(self):
        s = si.make_generated_spec("wide", 50, 3)
        s = dict(s, digest="sha256:" + "0" * 64)
        with self.assertRaises(si.InputError):
            si.materialize(s)

    def test_unknown_distribution(self):
        with self.assertRaises(si.InputError):
            si.generate("nope", 1, 0)

    def test_extreme_distribution_hits_boundaries(self):
        vals = si.generate("extreme", 400, 5)
        bits = {b64.bits(x) & b64.SIGN for x in vals}
        self.assertEqual(bits, {0, b64.SIGN})  # both signs present

    def test_extreme_and_wide_are_all_finite(self):
        # The exponent field is drawn mod 0x7FF, so 0x7FF (inf/NaN) is never
        # produced.  These distributions are documented as finite.
        for dist in ("extreme", "wide"):
            for seed in range(8):
                vals = si.generate(dist, 1000, seed)
                self.assertTrue(all(b64.is_finite(v) for v in vals),
                                f"{dist} seed {seed} produced a non-finite")

    def test_extreme_covers_the_full_finite_exponent_range(self):
        vals = si.generate("extreme", 2000, 7)
        exps = {(b64.bits(v) >> 52) & 0x7FF for v in vals}
        self.assertEqual(min(exps), 0)        # subnormal exponent field
        self.assertEqual(max(exps), 0x7FE)    # largest finite exponent field


class TestRunner(unittest.TestCase):
    def _manifest(self, mode, n_shards, dist="wide", count=500, seed=2):
        s = spec(dist, count, seed)
        vals, _ = si.materialize(s)
        plan = G.make_plan(len(vals), n_shards)
        return R.make_manifest(input_spec=s, mode=mode, plan=plan,
                               description=f"{mode}/{n_shards}")

    def test_replay_is_bit_exact(self):
        for mode in M.VALID_MODES:
            rec = R.run_manifest(self._manifest(mode, 8)).record
            R.replay(rec)  # raises on any mismatch

    def test_record_is_json_serialisable_and_stable(self):
        rec = R.run_manifest(self._manifest(M.MODE_EXACT, 4)).record
        s1 = json.dumps(rec, sort_keys=True)
        rec2 = R.run_manifest(self._manifest(M.MODE_EXACT, 4)).record
        s2 = json.dumps(rec2, sort_keys=True)
        self.assertEqual(s1, s2)

    def test_tampered_record_rejected(self):
        rec = R.run_manifest(self._manifest(M.MODE_EXACT, 4)).record
        bad = copy.deepcopy(rec)
        bad["result"]["value_bits"] = "3ff0000000000000"
        with self.assertRaises(R.ReplayError):
            R.replay(bad)

    def test_tampered_input_digest_rejected(self):
        rec = R.run_manifest(self._manifest(M.MODE_EXACT, 4)).record
        bad = copy.deepcopy(rec)
        bad["manifest"]["input"]["digest"] = "sha256:" + "f" * 64
        with self.assertRaises((R.ReplayError, si.InputError)):
            R.replay(bad)

    def test_verify_contract(self):
        for mode in M.VALID_MODES:
            report = R.verify(R.run_manifest(self._manifest(mode, 16)).record)
            self.assertTrue(report["ok"], report["reasons"])

    def test_verify_checks_literal_bound_not_rounded_reference(self):
        # A tampered record whose declared bound is too small must be rejected
        # even though its `value` still rounds to the reference.  This is the
        # difference between the literal invariant |true_sum - rep| <= err and
        # the weaker |rep - round(true_sum)| <= err.
        vals = [1.0, 2.0 ** -60, 2.0 ** -60, -1.0]  # exact = 2**-59
        spec = si.make_explicit_spec(vals)
        rec = R.run_manifest(R.make_manifest(
            input_spec=spec, mode=M.MODE_BOUNDED,
            plan=G.make_plan(len(vals), 2))).record
        fins = [v for v in vals if b64.is_finite(v)]
        self.assertTrue(R._check_bound(rec, fins)[0])
        bad = copy.deepcopy(rec)
        bad["result"]["err_num"] = "0"
        ok, reasons = R._check_bound(bad, fins)
        self.assertFalse(ok, reasons)

    def test_verify_rejects_value_not_matching_representative(self):
        vals = [1.0, 2.0 ** -60, 2.0 ** -60, -1.0]
        spec = si.make_explicit_spec(vals)
        rec = R.run_manifest(R.make_manifest(
            input_spec=spec, mode=M.MODE_BOUNDED,
            plan=G.make_plan(len(vals), 2))).record
        fins = [v for v in vals if b64.is_finite(v)]
        bad = copy.deepcopy(rec)
        bad["result"]["value_bits"] = "3ff0000000000000"  # 1.0, not the rounding
        ok, reasons = R._check_bound(bad, fins)
        self.assertFalse(ok, reasons)

    def test_verify_handles_overflow_and_nonfinite(self):
        maxf = b64.from_bits(0x7FEFFFFFFFFFFFFF)
        for vals in ([maxf, maxf], [maxf, -maxf, 1.0],
                     [float("inf"), 1.0], [float("nan"), 1.0],
                     [b64.from_bits(1)] * 3, [-0.0, -0.0]):
            for n_shards in (1, 3):
                spec = si.make_explicit_spec(vals)
                rec = R.run_manifest(R.make_manifest(
                    input_spec=spec, mode=M.MODE_BOUNDED,
                    plan=G.make_plan(len(vals), n_shards))).record
                report = R.verify(rec)
                self.assertTrue(report["ok"], (vals, n_shards, report["reasons"]))

    def test_exact_is_bit_invariant_across_shard_counts(self):
        s = spec("mixed", 1500, 4)
        vals, _ = si.materialize(s)
        bits = set()
        for n in (1, 2, 3, 17, 128):
            plan = G.make_plan(len(vals), n)
            rec = R.run_manifest(R.make_manifest(
                input_spec=s, mode=M.MODE_EXACT, plan=plan)).record
            bits.add(rec["result"]["value_bits"])
        self.assertEqual(len(bits), 1, bits)

    def test_compare_reports_reference_match(self):
        s = spec("wide", 800, 9)
        vals, _ = si.materialize(s)
        manifests = [
            R.make_manifest(input_spec=s, mode=M.MODE_EXACT,
                            plan=G.make_plan(len(vals), n), description=f"{n}")
            for n in (1, 4, 32)
        ]
        report = R.compare(manifests)
        self.assertTrue(all(e["matches_reference_bits"] for e in report["entries"]))

    def test_bounded_actual_error_within_declared_bound(self):
        s = spec("wide", 800, 9)
        vals, _ = si.materialize(s)
        manifests = [
            R.make_manifest(input_spec=s, mode=M.MODE_BOUNDED,
                            plan=G.make_plan(len(vals), n), description=f"{n}")
            for n in (1, 4, 32)
        ]
        report = R.compare(manifests)
        for e in report["entries"]:
            declared = e["error_ulps"]
            actual = e["actual_err_ulps"]
            if declared != "uncertified" and actual is not None:
                self.assertLessEqual(actual, int(declared) + 1)


class TestConcurrency(unittest.TestCase):
    def setUp(self):
        self.spec = spec("wide", 4000, 6)
        self.vals, _ = si.materialize(self.spec)

    def test_strategies_agree_bit_for_bit_in_exact_mode(self):
        out = C.run_strategies(self.vals, mode=M.MODE_EXACT, n_shards=8,
                               seed=1, max_splits=5)
        fixed = out["fixed"].root.value
        pre = out["preemptive"].root.value
        self.assertEqual(b64.bits(fixed), b64.bits(pre))

    def test_preemptive_schedule_replays(self):
        for mode in M.VALID_MODES:
            out = C.run_strategies(self.vals, mode=mode, n_shards=8,
                                   seed=2, max_splits=4)
            for name, outcome in out.items():
                plan = C.schedule_plan(outcome.cuts, outcome.schedule,
                                       len(self.vals), name)
                man = R.make_manifest(input_spec=self.spec, mode=mode,
                                      plan=plan, description=name)
                rec = R.run_manifest(man).record
                self.assertEqual(rec["result"]["value_bits"],
                                 b64.format_word(outcome.root.value))
                R.replay(rec)

    def test_bounded_preemptive_bound_holds(self):
        out = C.run_strategies(self.vals, mode=M.MODE_BOUNDED, n_shards=8,
                               seed=3, max_splits=5)
        report = R.verify(R.run_manifest(R.make_manifest(
            input_spec=self.spec, mode=M.MODE_BOUNDED,
            plan=C.schedule_plan(out["preemptive"].cuts,
                                 out["preemptive"].schedule,
                                 len(self.vals), "pre"))).record)
        self.assertTrue(report["ok"], report["reasons"])

    def test_split_cuts_deterministic_and_valid(self):
        cuts = G.balanced_cuts(1000, 10)
        a, sa = C.split_cuts(cuts, seed=7, max_splits=4)
        b, sb = C.split_cuts(cuts, seed=7, max_splits=4)
        self.assertEqual(a, b)
        self.assertEqual(sa, sb)
        self.assertEqual(a[0], 0)
        self.assertEqual(a[-1], 1000)
        self.assertEqual(list(a), sorted(set(a)))

    def test_arrival_order_is_permutation(self):
        order = C.arrival_order(50, seed=4)
        self.assertEqual(sorted(order), list(range(50)))

    def test_skewed_cuts_shape(self):
        cuts = C.skewed_cuts(100, 5, hot_fraction=0.6)
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], 100)
        self.assertEqual(list(cuts), sorted(set(cuts)))
        self.assertGreater(cuts[1] - cuts[0], 100 // 5)

    def test_largest_split_targets_hot_shard(self):
        cuts = C.skewed_cuts(100, 5)
        new, split_at = C.split_cuts(cuts, seed=0, max_splits=2,
                                     strategy="largest")
        self.assertEqual(list(new), sorted(set(new)))
        self.assertEqual(new[0], 0)
        self.assertEqual(new[-1], 100)
        self.assertEqual(split_at[0], 0)  # the hot shard is index 0

    def test_skewed_run_bit_exact_still_matches(self):
        out = C.run_strategies_overlapped(
            self.vals[:3000], mode=M.MODE_EXACT, n_shards=8, seed=1,
            max_splits=4, base="skewed", split_strategy="largest")
        fixed = out["fixed"].root.value
        pre = out["preemptive"].root.value
        self.assertEqual(b64.bits(fixed), b64.bits(pre))
        reference = M.sum_bit_exact(self.vals[:3000]).value
        self.assertEqual(b64.bits(fixed), b64.bits(reference))

    def test_merge_preemptive_small(self):
        vals = [1.0, 2.0, 3.0, 4.0]
        shards = [M.contribute([v], M.MODE_EXACT) for v in vals]
        res = C.merge_preemptive(shards, M.MODE_EXACT, [3, 1, 0, 2])
        self.assertEqual(res.out.root.value, 10.0)


if __name__ == "__main__":
    unittest.main()
