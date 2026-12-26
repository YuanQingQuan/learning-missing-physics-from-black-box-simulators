"""Shared evaluation protocol: seeding, construction order, model selection.

Why this module exists
----------------------
The v2 experiments compared "DeltaMech" against a data-driven baseline, but the
two arms differed in three ways that have nothing to do with the methods:

1. **RNG entanglement.**  In exp1/2/3/4/5 the baseline is constructed *after*
   ``train_corrector`` has consumed a large but history-dependent number of
   random draws, and ``train_blackbox`` only calls ``set_seed`` inside itself --
   i.e. after the weights already exist.  Measured: the same seed produced
   ``w[0,:3] = [-0.621, -0.390]`` on a clean stream and ``[0.620, -0.206]``
   after 100 unrelated draws (max |dw| = 1.09).  Any edit to the corrector's
   training therefore silently changed the baseline.  v1 vs v2 exp1 blackbox
   went 0.111 -> 0.335 on the same seed for exactly this reason.

2. **Model selection.**  ``train_corrector`` selected a curriculum snapshot on
   the evaluation-horizon objective; ``train_blackbox`` rolled back to a single
   global minimum, which in practice always came from the 1-step stage.
   Measured with a matched initialisation on exp1: 1.777 vs 0.461 mean 200-step
   rel-L2, a factor 3.9 in favour of "ours".  Both now call the same
   ``_select_snapshot``.

3. **Reporting.**  Seed-level values were averaged into a single mean; exp3's
   blackbox mean is 4.4e7 purely because one seed diverged to 1.3e8.  This
   module writes per-seed records and a robust summary (median + IQR + count of
   non-finite/diverged arms) so a single blow-up cannot masquerade as a mean.

Usage
-----
    from dmech.protocol import Arm, run_arms, summarize

    arms = [Arm("base", kind="frozen"), Arm("bb", kind="blackbox"), Arm("ours", kind="corrector")]
    run_arms(arms, train_fn, eval_fn)          # train_fn(arm, seed) -> model
    summarize(path)

Each arm gets ``set_seed(arm_seed)`` called *before* the model is constructed,
where ``arm_seed`` is derived from (seed, arm name) only -- never from the
number of random draws some earlier arm happened to make.
"""
from __future__ import annotations

import json
import math
import os
import zlib
from dataclasses import dataclass, field

import numpy as np

from .core import set_seed


def arm_seed(seed: int, name: str, salt: int = 0) -> int:
    """Deterministic per-arm seed, independent of execution order.

    ``zlib.crc32`` is used instead of ``hash`` because the latter is salted per
    process for strings and would make runs non-reproducible across launches.
    """
    return (int(seed) * 1000003 + zlib.crc32(name.encode()) + salt) % (2 ** 31 - 1)


@dataclass
class Arm:
    """One experimental arm: a named model plus how it is to be built."""

    name: str
    kind: str                       # "frozen" | "blackbox" | "corrector" | "reinjected"
    meta: dict = field(default_factory=dict)


def seed_for(arm: Arm, seed: int) -> int:
    """Seed used both for construction and for training of ``arm``."""
    return arm_seed(seed, arm.name)


def robust_stats(values):
    """Median / IQR / divergence count -- safe against a single blown-up seed."""
    v = np.asarray(list(values), dtype=float)
    finite = np.isfinite(v)
    out = dict(n=len(v), n_finite=int(finite.sum()),
               n_nonfinite=int((~finite).sum()), median=None, iqr=None,
               mean_finite=None, max_finite=None)
    if finite.any():
        f = v[finite]
        out["median"] = float(np.median(f))
        q1, q3 = np.percentile(f, [25, 75])
        out["iqr"] = float(q3 - q1)
        out["mean_finite"] = float(f.mean())
        out["max_finite"] = float(f.max())
    return out


def summarize(records, keys, group=None):
    """Group records and report robust per-group statistics for ``keys``."""
    groups = {}
    for r in records:
        g = "all" if group is None else str(r.get(group))
        groups.setdefault(g, []).append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        out[g] = {k: robust_stats([r.get(k, math.nan) for r in rs]) for k in keys}
    return out


def dump(path, records, summary_keys=(), group=None):
    """Write per-seed records AND the robust summary into one JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(records=list(records),
                   summary=summarize(records, summary_keys, group) if summary_keys else None,
                   protocol="dmech.protocol: per-arm construction seed, shared "
                            "curriculum selector, per-seed records")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return payload


def load_records(path):
    """Read either the new dict payload or a legacy list of records."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and "records" in d:
        return d["records"], d.get("summary")
    return d, None
