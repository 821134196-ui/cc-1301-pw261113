"""Concurrent shard execution with two merge strategies.

Strategies
----------
``fixed``
    All shard cuts are chosen up front and frozen.  Shards are computed by a
    worker pool and merged in the deterministic balanced tree from
    :mod:`reprosum.merge`; completion order is ignored.

``preemptive``
    Shards may be *preempted*: some shards are split into two while the run is
    planned, modelling work stealing / re-sharding under load.  Results are
    merged eagerly, in arrival order, so the realized merge tree depends on
    which shard finished first.  The realized order is a seeded permutation,
    so the schedule is reproducible and can be recorded for exact replay.

Both strategies produce bit-identical ``bit-exact`` results (the mode is
partition invariant).  For ``bounded`` they may differ within their declared
bounds; the experiment reports the actual distance from the exact answer and
the declared bound for each.

Shard summation is CPU-bound, so real parallelism uses processes, not threads:
CPython's GIL makes a thread pool measure nothing.  Wall-clock numbers are
reported as measurements and never stored in a replayable record.
"""

from __future__ import annotations

import concurrent.futures as cf
import heapq
import multiprocessing as mp
import time
from dataclasses import dataclass

from . import merge as G
from . import modes as M
from .inputs import _SplitMix64
from .modes import SumResult


# --------------------------------------------------------------------------
# Real parallel shard computation
# --------------------------------------------------------------------------

def _shard_task(payload):
    values, mode = payload
    t0 = time.perf_counter()
    result = M.contribute(values, mode)
    return result, time.perf_counter() - t0


def _mp_context(workers: int):
    methods = mp.get_all_start_methods()
    method = "fork" if "fork" in methods else "spawn"
    return mp.get_context(method)


def compute_shards(values, cuts, mode: str, *, workers: int = 1,
                   pool: cf.ProcessPoolExecutor | None = None
                   ) -> tuple[list[SumResult], list[float]]:
    """Sum each shard; returns ``(results, per_shard_seconds)``.

    Shard *i* always corresponds to ``cuts[i]:cuts[i+1]``.  Arrival order is a
    separate, seeded concept; this function returns results in cut order.
    """
    chunks = [values[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)]
    if not chunks:
        return [], []
    if workers <= 1 and pool is None:
        results, durations = [], []
        for chunk in chunks:
            r, d = _shard_task((chunk, mode))
            results.append(r)
            durations.append(d)
        return results, durations

    own = pool is None
    if own:
        pool = cf.ProcessPoolExecutor(max_workers=max(1, workers),
                                      mp_context=_mp_context(workers))
    try:
        futs = [pool.submit(_shard_task, (chunk, mode)) for chunk in chunks]
        results = [f.result() for f in futs]
        return [r for r, _ in results], [d for _, d in results]
    finally:
        if own:
            pool.shutdown()


# --------------------------------------------------------------------------
# Merge scheduling
# --------------------------------------------------------------------------

@dataclass
class ScheduleResult:
    out: G.RunOutput
    merge_seconds: float
    schedule: tuple[tuple[int, int], ...]


def merge_fixed(shards: list[SumResult], cuts, n_inputs: int,
                mode: str) -> ScheduleResult:
    """Balanced tree; ignores arrival order entirely."""
    t0 = time.perf_counter()
    plan = G.Plan(cuts=tuple(cuts), n_inputs=n_inputs, shape="balanced")
    out = G._reduce_shards(shards, plan, mode)
    return ScheduleResult(out, time.perf_counter() - t0, out.schedule)


def merge_preemptive(shards: list[SumResult], mode: str,
                     arrival_order: list[int], *,
                     cuts: tuple[int, ...] | None = None,
                     n_inputs: int | None = None) -> ScheduleResult:
    """Eagerly merge the two earliest-ready nodes (Huffman-style).

    Leaves become ready at their arrival rank.  A merged node becomes ready
    just after its second child.  Ties break on node id.  Because the process
    only ever merges nodes that are already ready, the result is exactly what
    an opportunistic merger would do for that arrival order.
    """
    n = len(shards)
    if n == 0:
        t0 = time.perf_counter()
        out = G.reduce_with_schedule([], (), mode,
                                     G.Plan(cuts=(), n_inputs=0,
                                            shape="recorded"))
        return ScheduleResult(out, time.perf_counter() - t0, ())
    if n == 1:
        t0 = time.perf_counter()
        total = sum(r.n_inputs for r in shards)
        plan = G.Plan(cuts=cut_array(shards, cuts, total),
                      n_inputs=total, shape="recorded")
        out = G.reduce_with_schedule(shards, (), mode, plan)
        return ScheduleResult(out, time.perf_counter() - t0, ())

    if sorted(arrival_order) != list(range(n)):
        raise ValueError("arrival_order must be a permutation of shard indices")

    t0 = time.perf_counter()
    ready_at = {leaf: float(rank) for rank, leaf in enumerate(arrival_order)}
    heap = [(ready_at[i], 1, i, i) for i in range(n)]  # (time, is_leaf, tie, id)
    heapq.heapify(heap)
    nodes = list(shards)
    schedule: list[tuple[int, int]] = []
    next_id = n
    while len(heap) > 1:
        ta, _, _, a = heapq.heappop(heap)
        tb, _, _, b = heapq.heappop(heap)
        u, v = (a, b) if a < b else (b, a)
        schedule.append((u, v))
        new_id = next_id
        next_id += 1
        nodes.append(G.merge_pair(nodes[u], nodes[v], mode))
        heapq.heappush(heap, (max(ta, tb) + 1e-12, 0, new_id, new_id))
    schedule_t = tuple(schedule)
    G.validate_schedule(n, schedule_t)
    root = nodes[heap[0][3]]
    total = n_inputs if n_inputs is not None else root.n_inputs
    plan = G.Plan(cuts=cut_array(shards, cuts, total), n_inputs=total,
                  shape="recorded", schedule=schedule_t, label="preemptive")
    return ScheduleResult(
        G.RunOutput(root, shards, schedule_t, plan),
        time.perf_counter() - t0, schedule_t,
    )


def cut_array(shards, cuts, total: int) -> tuple[int, ...]:
    """Cuts implied by shard input counts, or the given cuts if consistent."""
    derived = [0]
    for r in shards:
        derived.append(derived[-1] + r.n_inputs)
    if derived[-1] != total:
        raise ValueError("shard input counts do not sum to n_inputs")
    if cuts is not None and tuple(cuts) != tuple(derived):
        raise ValueError("supplied cuts disagree with shard input counts")
    return tuple(derived)


# --------------------------------------------------------------------------
# Perturbations
# --------------------------------------------------------------------------

def split_cuts(cuts, *, seed: int, max_splits: int, min_size: int = 1,
               strategy: str = "random"):
    """Split some shards in two, deterministically.

    Returns ``(new_cuts, split_shard_indices)``.  A shard is split only when it
    can leave both halves at least ``min_size`` inputs.  With
    ``strategy="largest"`` the biggest splittable shard is halved on each step
    (a work-stealing policy); otherwise shards are split at random.
    """
    if strategy == "largest":
        return _split_largest(cuts, max_splits=max_splits, min_size=min_size)
    if strategy != "random":
        raise ValueError(f"unknown split strategy {strategy!r}")
    rng = _SplitMix64(seed)
    out = [cuts[0]]
    split_at: list[int] = []
    left = max_splits
    for i in range(len(cuts) - 1):
        lo, hi = cuts[i], cuts[i + 1]
        if left > 0 and (hi - lo) >= 2 * min_size and rng.next() % 2 == 0:
            span = (hi - lo) - 2 * min_size + 1
            out.append(lo + min_size + (rng.next() % span))
            split_at.append(i)
            left -= 1
        out.append(hi)
    return tuple(out), split_at


def _split_largest(cuts, *, max_splits: int, min_size: int):
    out = list(cuts)
    split_at: list[int] = []
    while len(split_at) < max_splits:
        best_i, best_size = -1, 0
        for i in range(len(out) - 1):
            size = out[i + 1] - out[i]
            if size >= 2 * min_size and size > best_size:
                best_i, best_size = i, size
        if best_i < 0:
            break
        lo, hi = out[best_i], out[best_i + 1]
        out.insert(best_i + 1, (lo + hi) // 2)
        split_at.append(best_i)
    return tuple(out), split_at


def skewed_cuts(n: int, n_shards: int, *, hot_fraction: float = 0.6):
    """Partition with one oversized shard and many small ones.

    Models a workload where one key range is hot.  ``hot_fraction`` of the
    inputs go to the first shard; the rest are split evenly among the others.
    """
    if not 0.0 < hot_fraction < 1.0:
        raise ValueError("hot_fraction must be strictly between 0 and 1")
    if n_shards < 2 or n == 0:
        return balanced_cuts(n, n_shards)
    n_shards = min(n_shards, n)
    hot = max(1, int(round(n * hot_fraction)))
    hot = min(hot, n - (n_shards - 1))
    rest = n - hot
    base, rem = divmod(rest, n_shards - 1)
    cuts = [0, hot]
    for i in range(n_shards - 1):
        cuts.append(cuts[-1] + base + (1 if i < rem else 0))
    return tuple(cuts)


def arrival_order(n: int, *, seed: int) -> list[int]:
    """Seeded permutation of ``0..n-1``, modelling completion order."""
    rng = _SplitMix64(seed)
    keys = [(rng.next(), i) for i in range(n)]
    keys.sort()
    return [i for _, i in keys]


# --------------------------------------------------------------------------
# Paired experiment
# --------------------------------------------------------------------------

@dataclass
class StrategyOutcome:
    strategy: str
    root: SumResult
    schedule: tuple[tuple[int, int], ...]
    shard_results: list[SumResult]
    cuts: tuple[int, ...]
    split_shards: list[int]
    wall_seconds: float
    shard_seconds: float
    merge_seconds: float

    @property
    def n_shards(self) -> int:
        return len(self.shard_results)


def run_strategies(values, *, mode: str, n_shards: int, workers: int = 1,
                   seed: int = 0, max_splits: int = 0, pool=None
                   ) -> dict[str, StrategyOutcome]:
    """Run ``fixed`` and ``preemptive`` over the same inputs.

    ``preemptive`` adds a seeded re-shard perturbation, then merges in seeded
    arrival order; ``fixed`` keeps the balanced partition and tree.
    """
    if mode not in M.VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    n = len(values)
    base_cuts = G.balanced_cuts(n, n_shards)
    outcomes: dict[str, StrategyOutcome] = {}

    t0 = time.perf_counter()
    fixed_shards, fixed_dur = compute_shards(values, base_cuts, mode,
                                             workers=workers, pool=pool)
    fixed = merge_fixed(fixed_shards, base_cuts, n, mode)
    outcomes["fixed"] = StrategyOutcome(
        strategy="fixed", root=fixed.out.root, schedule=fixed.schedule,
        shard_results=fixed_shards, cuts=base_cuts, split_shards=[],
        wall_seconds=time.perf_counter() - t0,
        shard_seconds=fixed_dur, merge_seconds=fixed.merge_seconds,
    )

    if max_splits:
        pre_cuts, split_at = split_cuts(base_cuts, seed=seed,
                                        max_splits=max_splits)
    else:
        pre_cuts, split_at = base_cuts, []
    t0 = time.perf_counter()
    pre_shards, pre_dur = compute_shards(values, pre_cuts, mode,
                                         workers=workers, pool=pool)
    order = arrival_order(len(pre_shards), seed=seed)
    pre = merge_preemptive(pre_shards, mode, order, cuts=pre_cuts,
                           n_inputs=n)
    outcomes["preemptive"] = StrategyOutcome(
        strategy="preemptive", root=pre.out.root, schedule=pre.schedule,
        shard_results=pre_shards, cuts=pre_cuts, split_shards=split_at,
        wall_seconds=time.perf_counter() - t0,
        shard_seconds=pre_dur, merge_seconds=pre.merge_seconds,
    )
    return outcomes


def schedule_plan(cuts, schedule, n_inputs: int, label: str) -> G.Plan:
    """Replayable plan from an observed concurrent schedule."""
    return G.Plan(cuts=tuple(cuts), n_inputs=n_inputs, shape="recorded",
                  schedule=tuple(tuple(p) for p in schedule), label=label)


# --------------------------------------------------------------------------
# Overlapped execution
# --------------------------------------------------------------------------

def run_strategies_overlapped(values, *, mode: str, n_shards: int,
                              workers: int = 1, seed: int = 0,
                              max_splits: int = 0,
                              pool=None, base: str = "balanced",
                              hot_fraction: float = 0.6,
                              split_strategy: str = "random",
                              ) -> dict[str, StrategyOutcome]:
    """Like :func:`run_strategies`, but merge work overlaps shard work.

    ``fixed`` waits for every shard and then merges the balanced tree;
    ``preemptive`` merges each pair as soon as both members have *arrived*,
    while other shards are still running.  With ``workers > 1`` this is real
    overlap; with ``workers == 1`` arrival order is submission order and the
    comparison isolates re-sharding and merge-shape effects.

    ``base="skewed"`` gives the fixed plan one oversized (hot) shard, which is
    the case where preemptive splitting is expected to help.  ``fixed`` still
    uses the skewed partition unchanged; ``preemptive`` may split it.

    The shard durations returned are wall-clock measurements only.  For
    replay, use the resulting schedule through :func:`schedule_plan`; the
    deterministic ``run_strategies`` reproduces the same tree from the seed.
    """
    if mode not in M.VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    n = len(values)
    if base == "balanced":
        base_cuts = G.balanced_cuts(n, n_shards)
    elif base == "skewed":
        base_cuts = skewed_cuts(n, n_shards, hot_fraction=hot_fraction)
    else:
        raise ValueError(f"unknown base partition {base!r}")
    outcomes: dict[str, StrategyOutcome] = {}

    # ---- fixed: barrier, then balanced merge --------------------------
    t0 = time.perf_counter()
    fixed_shards, fixed_dur = compute_shards(values, base_cuts, mode,
                                             workers=workers, pool=pool)
    fixed = merge_fixed(fixed_shards, base_cuts, n, mode)
    outcomes["fixed"] = StrategyOutcome(
        strategy="fixed", root=fixed.out.root, schedule=fixed.schedule,
        shard_results=fixed_shards, cuts=base_cuts, split_shards=[],
        wall_seconds=time.perf_counter() - t0,
        shard_seconds=fixed_dur, merge_seconds=fixed.merge_seconds,
    )

    # ---- preemptive: merge as results arrive --------------------------
    if max_splits:
        pre_cuts, split_at = split_cuts(base_cuts, seed=seed,
                                        max_splits=max_splits,
                                        strategy=split_strategy)
    else:
        pre_cuts, split_at = base_cuts, []
    chunks = [values[pre_cuts[i]:pre_cuts[i + 1]]
              for i in range(len(pre_cuts) - 1)]
    m = len(chunks)
    t0 = time.perf_counter()
    merge_seconds = 0.0
    shard_durations: list[float] = []
    if m == 0:
        root_out = G.reduce_with_schedule([], (), mode,
                                          G.Plan(cuts=(), n_inputs=n,
                                                 shape="recorded"))
        pre_shards, schedule = [], ()
    elif workers <= 1:
        # Sequential: arrival order == cut order, merge greedily as we go.
        nodes: dict[int, SumResult] = {}
        heap: list[tuple[float, int, int]] = []
        schedule = []
        next_id = m
        for i, chunk in enumerate(chunks):
            ts = time.perf_counter()
            nodes[i] = M.contribute(chunk, mode)
            shard_durations.append(time.perf_counter() - ts)
            heapq.heappush(heap, (float(i), i, i))
            while len(heap) >= 2:
                ta, _, a = heapq.heappop(heap)
                tb, _, b = heapq.heappop(heap)
                u, v = (a, b) if a < b else (b, a)
                tm = time.perf_counter()
                nodes[next_id] = G.merge_pair(nodes[u], nodes[v], mode)
                merge_seconds += time.perf_counter() - tm
                schedule.append((u, v))
                heapq.heappush(heap, (tb + 1e-12, next_id, next_id))
                next_id += 1
        schedule = tuple(schedule)
        G.validate_schedule(m, schedule)
        pre_shards = [nodes[i] for i in range(m)]
        root_out = G.RunOutput(nodes[heap[0][2]], pre_shards, schedule,
                               schedule_plan(pre_cuts, schedule, n,
                                             "preemptive"))
    else:
        own = pool is None
        if own:
            pool = cf.ProcessPoolExecutor(max_workers=max(1, workers),
                                          mp_context=_mp_context(workers))
        try:
            futs = {pool.submit(_shard_task, (chunk, mode)): i
                    for i, chunk in enumerate(chunks)}
            nodes: dict[int, SumResult | None] = {}
            heap = []
            schedule = []
            next_id = m
            arrived = 0.0
            while futs:
                done, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
                for f in done:
                    i = futs.pop(f)
                    nodes[i], d = f.result()
                    shard_durations.append(d)
                    arrived += 1.0
                    heapq.heappush(heap, (arrived, i, i))
                # Eagerly merge whatever is ready while other shards run.
                while len(heap) >= 2:
                    ta, _, a = heapq.heappop(heap)
                    tb, _, b = heapq.heappop(heap)
                    u, v = (a, b) if a < b else (b, a)
                    tm = time.perf_counter()
                    nodes[next_id] = G.merge_pair(nodes[u], nodes[v], mode)
                    merge_seconds += time.perf_counter() - tm
                    schedule.append((u, v))
                    heapq.heappush(heap, (tb + 1e-12, next_id, next_id))
                    next_id += 1
            schedule = tuple(schedule)
            G.validate_schedule(m, schedule)
            pre_shards = [nodes[i] for i in range(m)]
            root_out = G.RunOutput(nodes[heap[0][2]], pre_shards, schedule,
                                   schedule_plan(pre_cuts, schedule, n,
                                                 "preemptive"))
        finally:
            if own:
                pool.shutdown()

    outcomes["preemptive"] = StrategyOutcome(
        strategy="preemptive", root=root_out.root, schedule=root_out.schedule,
        shard_results=pre_shards, cuts=pre_cuts, split_shards=split_at,
        wall_seconds=time.perf_counter() - t0,
        shard_seconds=shard_durations, merge_seconds=merge_seconds,
    )
    return outcomes


__all__ = [
    "compute_shards", "merge_fixed", "merge_preemptive", "split_cuts",
    "arrival_order", "run_strategies", "run_strategies_overlapped",
    "StrategyOutcome", "schedule_plan", "ScheduleResult",
]
