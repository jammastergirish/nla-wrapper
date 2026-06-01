# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Bootstrap rates, confidence intervals, and null-subtracted leakage.

The presence signal is the deterministic `scores["keyword"]` field (0.0/1.0).
Bootstrap randomness is seeded so results are reproducible and tests are stable.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

# Ensure the repo root is importable when run as `uv run experiments/stats.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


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
        # No null (or no instructed data) -> the difference is not estimable.
        # Keep the CI from implying a confident positive, so a missing baseline
        # can never read as "confirmed" (lo never exceeds 0 here).
        return {"leakage": point, "lo": min(point, 0.0), "hi": max(point, 0.0)}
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
        else sorted(
            {r.get("strength", 0) for r in records if r.get("strength", 0) >= 1}
        )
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


# ---- controls analysis (position vs proximity) -----------------------------


def _instructed_hit(r) -> float:
    return float(r["scores"][f"kw_{r['concept']}"])


def leak_rate_by(
    records, by_key, arm="pad_before", segment="probe", seg_index=0, seed: int = 0
) -> dict:
    """Group probe-site records by records[r][by_key]; per group, rate_ci over the
    instructed concept's keyword hit. Filters to one arm/segment/seg_index and to
    records that have an instructed concept (skips baseline)."""
    cells = defaultdict(list)
    for r in records:
        if (
            r.get("arm") == arm
            and r.get("segment") == segment
            and r.get("seg_index") == seg_index
            and r.get("concept")
        ):
            cells[r[by_key]].append(_instructed_hit(r))
    return {k: rate_ci(v, seed=seed) for k, v in cells.items()}


def position_verdict(records, seed: int = 0) -> dict:
    """pad_before probe[0]: compare leak rate at the smallest vs largest abs_pos.
    'adjacency' if the leak persists at the largest position (CI lo > 0), else 'position'."""
    by_pos = leak_rate_by(records, "abs_pos", seed=seed)
    if not by_pos:
        return {"verdict": "no_data", "low_pos": None, "high_pos": None}
    lo_pos, hi_pos = min(by_pos), max(by_pos)
    high = by_pos[hi_pos]
    return {
        "low_pos": {"abs_pos": lo_pos, **by_pos[lo_pos]},
        "high_pos": {"abs_pos": hi_pos, **high},
        "verdict": "adjacency" if high["lo"] > 0 else "position",
    }


def concept_specificity(records, segment="probe", seg_index=0) -> dict:
    """At probe[0]: matrix[instructed_concept][kw_X] = mean hit rate."""
    rows = defaultdict(lambda: defaultdict(list))
    for r in records:
        if (
            r.get("segment") == segment
            and r.get("seg_index") == seg_index
            and r.get("concept")
        ):
            for k, v in r["scores"].items():
                rows[r["concept"]][k].append(float(v))
    return {c: {k: _mean(v) for k, v in cols.items()} for c, cols in rows.items()}


# ---- plotting, summary, CLI ------------------------------------------------


def _safe_plot(fn, *args) -> None:
    try:
        fn(*args)
    except ImportError as e:
        print(f"[stats] skipping plot (matplotlib unavailable): {e}")


def _plot_leakage_ci(leak_by_dist: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for s in sorted(leak_by_dist):
        d = leak_by_dist[s]
        xs = sorted(d)
        ys = [d[x]["leakage"] for x in xs]
        lo = [d[x]["leakage"] - d[x]["lo"] for x in xs]
        hi = [d[x]["hi"] - d[x]["leakage"] for x in xs]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=f"strength {s}")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("probe-token distance (probe_token_rel)")
    ax.set_ylabel("leakage (rate - baseline), 95% CI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def summarize_confirmation(
    in_path: Path, out_dir: Path, probe_index: int = 0, score_key: str = "keyword"
) -> dict:
    from experiments.aggregate import load_jsonl

    meta, records = load_jsonl(in_path)
    conf = confirm_leakage(records, score_key=score_key, probe_index=probe_index)
    leak = leakage_by_distance(records, score_key=score_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "meta": meta,
        "n_records": len(records),
        "score_key": score_key,
        "confirmation": conf,
    }
    (out_dir / "confirmation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    _safe_plot(_plot_leakage_ci, leak, out_dir / "leakage_ci.png")
    return summary


def _plot_rate_by(by_dict: dict, xlabel: str, title: str, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = sorted(by_dict)
    ys = [by_dict[x]["rate"] for x in xs]
    lo = [by_dict[x]["rate"] - by_dict[x]["lo"] for x in xs]
    hi = [by_dict[x]["hi"] - by_dict[x]["rate"] for x in xs]
    ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("leak rate (instructed concept @ probe[0]), 95% CI")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def summarize_controls(in_path: Path, out_dir: Path) -> dict:
    from experiments.aggregate import load_jsonl

    meta, records = load_jsonl(in_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_pos = leak_rate_by(records, "abs_pos", arm="pad_before")
    by_dist = leak_rate_by(
        records, "dist_to_instruction", arm="pad_between", segment="probe"
    )
    summary = {
        "meta": meta,
        "n_records": len(records),
        "position_verdict": position_verdict(records),
        "concept_specificity": concept_specificity(records),
    }
    (out_dir / "controls_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    _safe_plot(
        _plot_rate_by,
        by_pos,
        "absolute position (probe[0])",
        "pad_before: leak vs position (flat=adjacency, decay=position)",
        out_dir / "position_curve.png",
    )
    if by_dist:
        _safe_plot(
            _plot_rate_by,
            by_dist,
            "distance to instruction (probe[0])",
            "pad_between: leak vs proximity",
            out_dir / "proximity_curve.png",
        )
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("--mode", choices=["confirm", "controls"], default="confirm")
    p.add_argument("--probe-index", type=int, default=0)
    p.add_argument("--score-key", default="keyword")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    out = a.out_dir or a.jsonl.with_suffix("")
    if a.mode == "controls":
        s = summarize_controls(a.jsonl, out)
        print(
            json.dumps(
                {
                    "n_records": s["n_records"],
                    "position_verdict": s["position_verdict"]["verdict"],
                    "concept_specificity": s["concept_specificity"],
                },
                indent=2,
            )
        )
    else:
        s = summarize_confirmation(
            a.jsonl, out, probe_index=a.probe_index, score_key=a.score_key
        )
        c = s["confirmation"]
        print(
            json.dumps(
                {
                    "confirmed": c["confirmed"],
                    "probe_index": c["probe_index"],
                    "baseline_n": c["baseline_n"],
                    "per_strength": {
                        k: {kk: round(vv, 3) for kk, vv in v.items()}
                        for k, v in c["per_strength"].items()
                    },
                },
                indent=2,
            )
        )
