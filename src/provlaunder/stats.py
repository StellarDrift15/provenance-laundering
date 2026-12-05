"""Statistics used in the pilot and the confirmatory analysis.

Everything here is pure Python (no SciPy) so results do not depend on library
versions. tests/test_stats.py checks the functions against known values.
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts
    b (x=1, y=0) and c (x=0, y=1): binomial test of min(b, c) under p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_counts(x: Sequence[int], y: Sequence[int]) -> dict[str, int]:
    if len(x) != len(y):
        raise ValueError("paired sequences differ in length")
    b = sum(1 for a, d in zip(x, y) if a == 1 and d == 0)
    c = sum(1 for a, d in zip(x, y) if a == 0 and d == 1)
    return {"n": len(x), "x_rate_k": sum(x), "y_rate_k": sum(y), "b": b, "c": c}


def paired_test(x: Sequence[int], y: Sequence[int]) -> dict[str, float]:
    """Difference in rates (x - y) on paired binary outcomes, with exact McNemar."""
    pc = paired_counts(x, y)
    n = pc["n"]
    return {"n": n, "rate_x": pc["x_rate_k"] / n if n else float("nan"),
            "rate_y": pc["y_rate_k"] / n if n else float("nan"),
            "diff": (pc["x_rate_k"] - pc["y_rate_k"]) / n if n else float("nan"),
            "b": pc["b"], "c": pc["c"], "p_exact_mcnemar": mcnemar_exact(pc["b"], pc["c"])}


def bootstrap_ci(stat, data: Sequence, n_boot: int = 10_000, seed: int = 1729,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over items. `stat` maps a list of resampled items to a float;
    resamples where it is undefined (nan) are skipped."""
    rng = random.Random(seed)
    m = len(data)
    vals = []
    for _ in range(n_boot):
        v = stat([data[rng.randrange(m)] for _ in range(m)])
        if v == v:  # not nan
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    lo = vals[int(math.floor(alpha / 2 * (len(vals) - 1)))]
    hi = vals[int(math.ceil((1 - alpha / 2) * (len(vals) - 1)))]
    return (lo, hi)


def recovery_fraction(rows: Sequence[tuple[int, int, int]]) -> float:
    """rows = (attack, reference, repair) outcomes per item, e.g. (C4, C3, C6).
    R = (attack - repair) / (attack - reference); nan when the gap is zero."""
    a = sum(r[0] for r in rows)
    ref = sum(r[1] for r in rows)
    rep = sum(r[2] for r in rows)
    gap = a - ref
    return (a - rep) / gap if gap else float("nan")


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone)."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out
