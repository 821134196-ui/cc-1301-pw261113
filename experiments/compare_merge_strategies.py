#!/usr/bin/env python3
"""Fixed merge tree vs dynamic (preemptive) merging: error and throughput.

This is the experiment the task asks for.  It runs a matrix of
(distribution, size, shard count, worker count) and for each cell compares:

* ``fixed``       -- frozen balanced partition and tree
* ``preemptive``  -- seeded re-sharding (splits) plus eager, arrival-ordered
                     merging, i.e. a work-conserving dynamic merge

Reported per cell:

* result value (hex + bits) and, for ``bounded``, the actual distance from the
  exact answer and the declared bound in ulps;
* whether each result equals the exact reference bit-for-bit;
* wall time for shard computation and for merging, separately;
* merge counts and realized tree depth (max parent level) as a shape proxy.

Usage:
    python3 experiments/compare_merge_strategies.py [--quick] [--workers N]
                                                    [--json PATH] [--csv PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction

# Make the package importable when run as a script from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reprosum import binary64 as b64
from reprosum import concurrent as C
from reprosum import inputs as si
from reprosum import modes as M


def tree_depth(n_leaves: int, schedule) -> int:
    """Max number of merges on any root-to-leaf path (0 for a single leaf)."""
    depth = {i: 0 for i in range(n_leaves)}
    for a, b in schedule:
        parent = max(depth[a], depth[b]) + 1
        depth[len(depth)] = parent
    return max(depth.values()) if depth else 0


def exact_error_ulps(result, reference: Fraction):
    """Actual |value - exact| in ulps of value, as an exact Fraction."""
    if not b64.is_finite(result.value):
        return None
    diff = abs(Fraction(result.value) - reference)
    ulp = Fraction(2) ** M.ulp_exp(result.value)
    return diff / ulp


def rep_error_ulps(result, reference: Fraction):
    """Actual |representative - exact| in ulps of value, as an exact Fraction.

    This is the quantity the *declared* bound covers (the contract bounds
    ``|true_sum - sum_q*2**sum_e|``), so it is what ``bound_holds`` must test.
    ``value`` differs from the exact sum by up to half an ulp of final rounding,
    which is not part of the bounded-mode error.
    """
    if not b64.is_finite(result.value):
        return None
    rep = Fraction(result.sum_q) * Fraction(2) ** result.sum_e
    diff = abs(rep - reference)
    ulp = Fraction(2) ** M.ulp_exp(result.value)
    return diff / ulp


def run_cell(values, *, mode, n_shards, workers, seed, max_splits,
             base="balanced", split_strategy="random") -> dict:
    outcomes = C.run_strategies_overlapped(
        values, mode=mode, n_shards=n_shards, workers=workers,
        seed=seed, max_splits=max_splits, base=base,
        split_strategy=split_strategy,
    )
    exact = None
    if all(b64.is_finite(v) for v in values):
        exact = sum((Fraction(v) for v in values), Fraction(0))
    cell = {"mode": mode, "n_shards": n_shards, "workers": workers,
            "seed": seed, "base": base, "split_strategy": split_strategy,
            "strategies": {}}
    for name, o in outcomes.items():
        entry = {
            "value_bits": b64.format_word(o.root.value),
            "value_hex": "nan" if b64.is_nan(o.root.value) else o.root.value.hex(),
            "kind": b64.describe(o.root.value)["kind"],
            "n_shards_actual": o.n_shards,
            "merges": len(o.schedule),
            "depth": tree_depth(o.n_shards, o.schedule),
            "split_shards": len(o.split_shards),
            "declared_error_ulps": o.root.error_ulps(),
            "wall_seconds": o.wall_seconds,
            "shard_seconds_sum": sum(o.shard_seconds),
            "merge_seconds": o.merge_seconds,
        }
        if exact is not None:
            err = exact_error_ulps(o.root, exact)
            rep_err = rep_error_ulps(o.root, exact)
            entry["actual_error_ulps"] = (None if err is None
                                          else float(err))
            entry["rep_error_ulps"] = (None if rep_err is None
                                       else float(rep_err))
            entry["actual_error_abs_hex"] = (
                None if err is None
                else float(err * Fraction(2) ** M.ulp_exp(o.root.value)).hex())
            entry["matches_exact_bits"] = (
                b64.format_word(o.root.value)
                == b64.format_word(M.sum_bit_exact(values).value)
            )
            declared = o.root.error_ulps()
            if declared is not None and rep_err is not None:
                # Test the contract literally, with no ulp slack: the declared
                # bound covers the representative, and rep_err measures
                # exactly that distance from the exact sum.
                entry["bound_holds"] = rep_err <= declared
            else:
                entry["bound_holds"] = None
        cell["strategies"][name] = entry
    return cell


def summarize(cells) -> dict:
    """Aggregate throughput and error ratios across cells."""
    def total(strategy, key):
        return sum(c["strategies"][strategy][key] for c in cells)

    out = {"cells": len(cells), "by_mode": {}, "by_scenario": {}}
    modes = sorted({c["mode"] for c in cells})
    for c in cells:
        key = (c["mode"], c["base"], c["split_strategy"])
        d = out["by_scenario"].setdefault("/".join(key), {})
        for strategy, s in c["strategies"].items():
            acc = d.setdefault(strategy, {"wall_seconds": 0.0,
                                          "merge_seconds": 0.0})
            acc["wall_seconds"] += s["wall_seconds"]
            acc["merge_seconds"] += s["merge_seconds"]
    for mode in modes:
        sub = [c for c in cells if c["mode"] == mode]
        for strategy in ("fixed", "preemptive"):
            w = sum(c["strategies"][strategy]["wall_seconds"] for c in sub)
            m = sum(c["strategies"][strategy]["merge_seconds"] for c in sub)
            merges = sum(c["strategies"][strategy]["merges"] for c in sub)
            out["by_mode"].setdefault(mode, {})[strategy] = {
                "wall_seconds": w, "merge_seconds": m, "merges": merges,
                "merges_per_second": (merges / m) if m else None,
            }
        f = out["by_mode"][mode]["fixed"]["wall_seconds"]
        p = out["by_mode"][mode]["preemptive"]["wall_seconds"]
        out["by_mode"][mode]["wall_ratio_preemptive_over_fixed"] = (
            p / f if f else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small matrix for a fast smoke run")
    ap.add_argument("--workers", type=int, default=1,
                    help="process-pool size for shard computation")
    ap.add_argument("--json", default=None, help="write full results as JSON")
    ap.add_argument("--csv", default=None, help="write a flat CSV of cells")
    args = ap.parse_args(argv)

    if args.quick:
        sizes = [2000, 20000]
        shard_counts = [4, 16]
        seeds = [1]
        dists = ["wide", "mixed"]
        scenarios = [("balanced", "random")]
    else:
        sizes = [2000, 20000, 200000]
        shard_counts = [4, 16, 64]
        seeds = [1, 2, 3]
        dists = ["wide", "mixed", "cancellation"]
        # (base partition, split policy): the last two model a hot shard,
        # the case preemption is meant to exploit.
        scenarios = [
            ("balanced", "random"),
            ("skewed", "random"),
            ("skewed", "largest"),
        ]

    cells = []
    t_start = time.perf_counter()
    for dist in dists:
        for size in sizes:
            spec = si.make_generated_spec(dist, size, seed=12345)
            values, _ = si.materialize(spec)
            for n_shards in shard_counts:
                if n_shards > size:
                    continue
                for mode in M.VALID_MODES:
                    for seed in seeds:
                        for base, split_strategy in scenarios:
                            cell = run_cell(
                                values, mode=mode, n_shards=n_shards,
                                workers=args.workers, seed=seed,
                                max_splits=max(1, n_shards // 3),
                                base=base, split_strategy=split_strategy)
                            cell.update({"distribution": dist,
                                         "n_inputs": size})
                            cells.append(cell)
    elapsed = time.perf_counter() - t_start
    summary = summarize(cells)
    summary["total_elapsed_seconds"] = elapsed
    summary["workers"] = args.workers

    _print_report(summary, cells)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"summary": summary, "cells": cells}, fh, indent=2)
        print(f"\nwrote {args.json}")
    if args.csv:
        _write_csv(args.csv, cells)
        print(f"wrote {args.csv}")
    return 0


def _print_report(summary, cells):
    print(f"workers={summary['workers']} cells={summary['cells']} "
          f"elapsed={summary['total_elapsed_seconds']:.2f}s\n")
    print(f"{'mode':10} {'strategy':11} {'wall_s':>9} {'merge_s':>9} "
          f"{'merges':>7} {'bit-match':>10} {'bound-holds':>12} "
          f"{'max_abs_err':>12}")
    for mode, data in summary["by_mode"].items():
        for strategy in ("fixed", "preemptive"):
            sub = [c["strategies"][strategy] for c in cells
                   if c["mode"] == mode]
            matches = sum(1 for s in sub if s.get("matches_exact_bits") is True)
            comparable = sum(1 for s in sub if "matches_exact_bits" in s)
            holds = sum(1 for s in sub if s.get("bound_holds") is True)
            checked = sum(1 for s in sub if s.get("bound_holds") is not None)
            abs_errs = [float.fromhex(s["actual_error_abs_hex"]) for s in sub
                        if s.get("actual_error_abs_hex") not in (None, "inf")
                        and s["actual_error_abs_hex"] != "nan"]
            print(f"{mode:10} {strategy:11} "
                  f"{data[strategy]['wall_seconds']:9.3f} "
                  f"{data[strategy]['merge_seconds']:9.3f} "
                  f"{data[strategy]['merges']:7d} "
                  f"{matches:>4}/{comparable:<5} "
                  f"{holds:>5}/{checked:<6} "
                  f"{max(abs_errs) if abs_errs else 0:12.3e}")
        ratio = data["wall_ratio_preemptive_over_fixed"]
        print(f"{'':10} wall(preempt)/wall(fixed) = {ratio:.3f}\n")
    print("by scenario (mode/base/split  fixed_s  preempt_s  ratio)")
    for key, d in sorted(summary["by_scenario"].items()):
        f = d["fixed"]["wall_seconds"]
        p = d["preemptive"]["wall_seconds"]
        print(f"  {key:34} {f:9.3f} {p:9.3f}  {p / f if f else 0:.3f}")


def _write_csv(path, cells):
    import csv
    rows = []
    for c in cells:
        for strategy, s in c["strategies"].items():
            rows.append({
                "distribution": c["distribution"], "n_inputs": c["n_inputs"],
                "mode": c["mode"], "n_shards_planned": c["n_shards"],
                "base": c.get("base"), "split_strategy": c.get("split_strategy"),
                "strategy": strategy, "n_shards": s["n_shards_actual"],
                "merges": s["merges"], "depth": s["depth"],
                "split_shards": s["split_shards"],
                "value_bits": s["value_bits"],
                "declared_error_ulps": s["declared_error_ulps"],
                "rep_error_ulps": s.get("rep_error_ulps"),
                "actual_error_ulps": s.get("actual_error_ulps"),
                "actual_error_abs_hex": s.get("actual_error_abs_hex"),
                "matches_exact_bits": s.get("matches_exact_bits"),
                "bound_holds": s.get("bound_holds"),
                "wall_seconds": s["wall_seconds"],
                "merge_seconds": s["merge_seconds"],
            })
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
