#!/usr/bin/env python3
"""Command-line interface for reprosum.

    python3 -m reprosum run --mode bit-exact --dist wide --count 1000 --shards 8
    python3 -m reprosum run --mode bounded --values 0x1p0,0x1p-1 --shards 2
    python3 -m reprosum verify record.json
    python3 -m reprosum replay record.json
    python3 -m reprosum compare record1.json record2.json
"""

from __future__ import annotations

import argparse
import json
import sys

from . import binary64 as b64
from . import inputs as si
from . import merge as G
from . import modes as m
from . import runner as R


def _input_spec(args):
    if args.values:
        raw = [s.strip() for s in args.values.split(",") if s.strip()]
        vals = []
        for s in raw:
            try:
                vals.append(float(s))
            except ValueError:
                vals.append(b64.parse_word(s))
        return si.make_explicit_spec(vals, compact=True)
    dist = args.dist
    return si.make_generated_spec(dist, args.count, args.seed)


def _add_run_args(p):
    p.add_argument("--mode", required=True, choices=m.VALID_MODES)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--values", help="comma-separated decimal or 16-hex words")
    g.add_argument("--dist", choices=si.DISTRIBUTIONS)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shape", choices=["balanced"], default="balanced")
    p.add_argument("--fan-in", type=int, default=2)
    p.add_argument("--out", default=None, help="write the record JSON here")


def cmd_run(args):
    spec = _input_spec(args)
    values, _ = si.materialize(spec)
    plan = G.make_plan(len(values), args.shards, shape=args.shape,
                       fan_in=args.fan_in)
    manifest = R.make_manifest(input_spec=spec, mode=args.mode, plan=plan)
    rec = R.run_manifest(manifest).record
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rec, fh, indent=2)
    _print_record(rec)
    return 0


def cmd_verify(args):
    rec = _load(args.record)
    report = R.verify(rec)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["ok"] else 1


def cmd_replay(args):
    rec = _load(args.record)
    R.replay(rec)
    print("replay: exact match")
    return 0


def cmd_compare(args):
    recs = [_load(p) for p in args.records]
    manifests = [r["manifest"] for r in recs]
    report = R.compare(manifests)
    print(json.dumps(report, indent=2, default=str))
    return 0


def _load(path):
    with open(path) as fh:
        return json.load(fh)


def _print_record(rec):
    r = rec["result"]
    print(f"mode:      {rec['manifest']['mode']}")
    print(f"inputs:    {rec['n_inputs']}")
    print(f"shards:    {rec['n_shards']}  merges: {rec['merges']}")
    print(f"value:     {r['value_hex']}  ({r['kind']})")
    print(f"bits:      {r['value_bits']}")
    print(f"exact:     {r['exact']}  error_ulps: {r['error_ulps']}")
    print(f"record:    {rec['record_digest']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reprosum")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run a fresh summation")
    _add_run_args(p)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("verify", help="replay and check the contract")
    p.add_argument("record")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("replay", help="replay a record exactly")
    p.add_argument("record")
    p.set_defaults(func=cmd_replay)
    p = sub.add_parser("compare", help="compare several records")
    p.add_argument("records", nargs="+")
    p.set_defaults(func=cmd_compare)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
