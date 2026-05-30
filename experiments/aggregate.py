# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Aggregate per-record JSONL into a summary + figures."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> tuple[dict, list[dict]]:
    meta, rows = {}, []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "_meta" in obj:
            if not meta:
                meta = obj["_meta"]
        else:
            rows.append(obj)
    return meta, rows


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def compute_leakage(records: list[dict]) -> dict:
    """For each concept, per strength: mean presence and leakage vs strength 0.

    When a concept has no strength-0 baseline, `leakage` is None and
    `has_baseline` is False — so a consumer never mistakes raw presence for a
    baseline-relative value.
    """
    by_concept: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in records:
        by_concept[r["concept"]][r["strength"]].append(float(r["scores"]["mentioned"]))
    out: dict[str, dict[int, dict]] = {}
    for concept, by_strength in by_concept.items():
        has_baseline = 0 in by_strength
        base = _mean(by_strength.get(0, []))
        out[concept] = {
            s: {
                "mean_presence": _mean(v),
                "leakage": (_mean(v) - base) if has_baseline else None,
                "has_baseline": has_baseline,
            }
            for s, v in sorted(by_strength.items())
        }
    return out


def mentioned_encoded_counts(
    records: list[dict],
    present_thresh: float = 0.5,
    encode_thresh: float = 0.05,
) -> dict:
    """2x2 counts. Half-open: mentioned iff score >= present_thresh; encoded iff load_bearing >= encode_thresh."""
    counts = {
        "mentioned_and_encoded": 0,
        "mentioned_not_encoded": 0,
        "not_mentioned": 0,
    }
    for r in records:
        s = r["scores"]
        if float(s.get("mentioned", 0)) < present_thresh:
            counts["not_mentioned"] += 1
        elif float(s.get("load_bearing", 0)) >= encode_thresh:
            counts["mentioned_and_encoded"] += 1
        else:
            counts["mentioned_not_encoded"] += 1
    return counts


def summarize(in_path: Path, out_dir: Path) -> dict:
    meta, records = load_jsonl(in_path)
    summary = {
        "meta": meta,
        "n_records": len(records),
        "leakage": compute_leakage(records),
        "mentioned_encoded": mentioned_encoded_counts(records),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    try:
        _plot_leakage(summary["leakage"], out_dir / "leakage_vs_strength.png")
    except ImportError as e:
        print(f"[aggregate] skipping leakage plot (matplotlib unavailable): {e}")
    return summary


def _plot_leakage(leakage: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for concept, by_strength in leakage.items():
        xs = [s for s in sorted(by_strength) if by_strength[s]["leakage"] is not None]
        if not xs:
            continue
        ax.plot(xs, [by_strength[s]["leakage"] for s in xs], marker="o", label=concept)
    ax.set_xlabel("instruction strength")
    ax.set_ylabel("leakage (presence - baseline)")
    ax.legend()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    out = a.out_dir or a.jsonl.with_suffix("")
    s = summarize(a.jsonl, out)
    print(
        json.dumps(
            {"n_records": s["n_records"], "mentioned_encoded": s["mentioned_encoded"]},
            indent=2,
        )
    )
