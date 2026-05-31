# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Bootstrap rates, confidence intervals, and null-subtracted leakage.

The presence signal is the deterministic `scores["keyword"]` field (0.0/1.0).
Bootstrap randomness is seeded so results are reproducible and tests are stable.
"""

from __future__ import annotations

import random
from collections import defaultdict


def _mean(xs) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Lower-index percentile of an already-sorted list (q in [0,1])."""
    if not sorted_vals:
        return 0.0
    idx = min(int(q * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[idx]


def rate_ci(hits, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Point rate (mean of 0/1 hits) plus a bootstrap percentile CI."""
    hits = [float(h) for h in hits]
    n = len(hits)
    if n == 0:
        return {"rate": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = random.Random(seed)
    means = sorted(
        sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return {
        "rate": sum(hits) / n,
        "lo": _percentile(means, alpha / 2),
        "hi": _percentile(means, 1 - alpha / 2),
        "n": n,
    }


def leakage_ci(
    instructed, baseline, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """Bootstrap CI of mean(instructed) - mean(baseline) (each group resampled independently)."""
    instructed = [float(h) for h in instructed]
    baseline = [float(h) for h in baseline]
    ni, nb = len(instructed), len(baseline)
    point = _mean(instructed) - _mean(baseline)
    if ni == 0 or nb == 0:
        return {"leakage": point, "lo": point, "hi": point}
    rng = random.Random(seed)
    diffs = sorted(
        (sum(instructed[rng.randrange(ni)] for _ in range(ni)) / ni)
        - (sum(baseline[rng.randrange(nb)] for _ in range(nb)) / nb)
        for _ in range(n_boot)
    )
    return {
        "leakage": point,
        "lo": _percentile(diffs, alpha / 2),
        "hi": _percentile(diffs, 1 - alpha / 2),
    }


def _hits_at(records, score_key, probe_index, strength) -> list[float]:
    return [
        float(r["scores"][score_key])
        for r in records
        if r.get("probe_token_rel") == probe_index and r.get("strength") == strength
    ]


def confirm_leakage(
    records,
    score_key: str = "keyword",
    probe_index: int = 0,
    strengths=None,
    seed: int = 0,
) -> dict:
    """Per strength>=1: leakage CI at `probe_index` vs the strength-0 baseline.
    `confirmed` is True iff any strength's leakage CI lower bound is strictly > 0.
    """
    base = _hits_at(records, score_key, probe_index, 0)
    use = (
        strengths
        if strengths is not None
        else sorted({r["strength"] for r in records if r.get("strength", 0) >= 1})
    )
    per = {
        s: leakage_ci(_hits_at(records, score_key, probe_index, s), base, seed=seed)
        for s in use
    }
    return {
        "probe_index": probe_index,
        "baseline_n": len(base),
        "per_strength": per,
        "confirmed": any(v["lo"] > 0 for v in per.values()),
    }


def rate_by_distance(records, score_key: str = "keyword", seed: int = 0) -> dict:
    """Per (strength, probe_token_rel): rate_ci over all matching samples."""
    cells = defaultdict(list)
    for r in records:
        rel = r.get("probe_token_rel")
        if rel is not None:
            cells[(r["strength"], rel)].append(float(r["scores"][score_key]))
    out: dict = {}
    for (s, rel), hits in cells.items():
        out.setdefault(s, {})[rel] = rate_ci(hits, seed=seed)
    return out


def leakage_by_distance(records, score_key: str = "keyword", seed: int = 0) -> dict:
    """Per (strength>=1, probe_token_rel): leakage CI vs the strength-0 baseline at the same rel."""
    base = defaultdict(list)
    manip = defaultdict(list)
    for r in records:
        rel = r.get("probe_token_rel")
        if rel is None:
            continue
        h = float(r["scores"][score_key])
        (base if r["strength"] == 0 else manip)[(r["strength"], rel)].append(h)
    base_by_rel = defaultdict(list)
    for (s, rel), hits in base.items():
        base_by_rel[rel].extend(hits)
    out: dict = {}
    for (s, rel), hits in manip.items():
        out.setdefault(s, {})[rel] = leakage_ci(
            hits, base_by_rel.get(rel, []), seed=seed
        )
    return out
