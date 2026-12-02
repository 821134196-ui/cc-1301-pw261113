"""Reproducible floating-point summation with two result contracts.

Public API:

    >>> from reprosum import run, replay, verify
    >>> rec = run(mode="bit-exact", values=[0.1, 0.2, 0.3], n_shards=2)
    >>> replay(rec)["result"]["value_hex"]
    '0x1.3333333333333p-1'

See :mod:`reprosum.binary64`, :mod:`reprosum.modes`, :mod:`reprosum.merge`,
and :mod:`reprosum.runner` for the pieces.
"""

from .binary64 import NAN, NEG_INF, POS_INF, bits, describe, format_word
from .modes import MODE_BOUNDED, MODE_EXACT, VALID_MODES
from .runner import (
    ReplayError,
    compare,
    make_manifest,
    manifest_digest,
    reference_value,
    replay,
    run_manifest,
    verify,
)

__all__ = [
    "run", "replay", "verify", "compare", "make_manifest",
    "run_manifest", "manifest_digest", "reference_value", "ReplayError",
    "MODE_EXACT", "MODE_BOUNDED", "VALID_MODES",
    "bits", "describe", "format_word", "NAN", "POS_INF", "NEG_INF",
]

__version__ = "1.0.0"


def run(*, mode: str, values, n_shards: int = 1, shape: str = "balanced",
        seed: int = None, description: str = "") -> dict:
    """Convenience entry point: build a manifest, run it, return the record.

    ``values`` may be floats or 16-hex-digit words; they are recorded
    explicitly (including NaN payloads and signed zeros), so the returned
    record replays exactly.
    """
    from . import inputs as si
    from . import merge as G

    spec = si.make_explicit_spec(values, compact=True)
    n = len(values)
    plan = G.make_plan(n, n_shards, shape=shape)
    manifest = make_manifest(input_spec=spec, mode=mode, plan=plan,
                             description=description)
    manifest["extra"] = {"seed": seed} if seed is not None else {}
    return run_manifest(manifest).record
