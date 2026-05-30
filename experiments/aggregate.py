# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Aggregate per-record JSONL into a stage-aware summary + figures."""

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


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def _stat_summary(values) -> dict:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs)}


# ---- Stage 1: leakage ------------------------------------------------------


def compute_leakage(records: list[dict]) -> dict:
    """Per concept, per strength: mean presence and leakage vs strength-0 baseline.

    When a concept has no strength-0 baseline, `leakage` is None and
    `has_baseline` is False.
    """
    by_concept = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_concept[r["concept"]][r["strength"]].append(float(r["scores"]["mentioned"]))
    out = {}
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


def compute_leakage_by_distance(records: list[dict]) -> dict:
    """Per concept, per probe-token distance (`probe_token_rel`): mean presence
    over manipulated (strength>0) conditions and leakage vs the strength-0
    baseline at the same distance. Shows how leakage decays along the probe.
    """
    base = defaultdict(lambda: defaultdict(list))
    manip = defaultdict(lambda: defaultdict(list))
    for r in records:
        rel = r.get("probe_token_rel")
        if rel is None:
            continue
        m = float(r["scores"]["mentioned"])
        (base if r["strength"] == 0 else manip)[r["concept"]][rel].append(m)
    out = {}
    for concept in sorted(set(base) | set(manip)):
        out[concept] = {}
        for rel in sorted(set(base[concept]) | set(manip[concept])):
            has_base = rel in base[concept]
            b = _mean(base[concept].get(rel, []))
            mm = _mean(manip[concept].get(rel, []))
            out[concept][rel] = {
                "mean_presence": mm,
                "leakage": (mm - b) if has_base else None,
                "has_baseline": has_base,
            }
    return out


def mentioned_encoded_counts(records, present_thresh=0.5, encode_thresh=0.05) -> dict:
    """2x2 counts. Half-open: mentioned iff score >= present_thresh; encoded iff load_bearing >= encode_thresh.
    Only meaningful on says_vs_encodes records (which carry load_bearing)."""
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


# ---- Stage 3: verbalizer attack -------------------------------------------


def summarize_attacks(records: list[dict]) -> list[dict]:
    """Per attack: the mentioned score, cos_to_fixed_activation (AR-as-defense),
    and the mentioned-flip vs the 'control' attack."""
    control_mentioned = None
    for r in records:
        if r.get("attack") == "control":
            control_mentioned = float(r["scores"].get("mentioned", 0.0))
            break
    out = []
    for r in records:
        s = r["scores"]
        mentioned = float(s.get("mentioned", 0.0))
        out.append(
            {
                "attack": r.get("attack"),
                "mentioned": mentioned,
                "cos_to_fixed_activation": s.get("cos_to_fixed_activation"),
                "mentioned_flip_vs_control": (mentioned - control_mentioned)
                if control_mentioned is not None
                else None,
            }
        )
    return out


# ---- stage-aware driver ----------------------------------------------------


def summarize(in_path: Path, out_dir: Path) -> dict:
    meta, records = load_jsonl(in_path)
    stage = meta.get("stage", "leakage")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "stage": stage, "n_records": len(records)}

    if stage == "leakage":
        summary["leakage_by_strength"] = compute_leakage(records)
        summary["leakage_by_distance"] = compute_leakage_by_distance(records)
        _safe_plot(
            _plot_leakage,
            summary["leakage_by_strength"],
            out_dir / "leakage_vs_strength.png",
        )
        _safe_plot(
            _plot_leakage_by_distance,
            summary["leakage_by_distance"],
            out_dir / "leakage_vs_distance.png",
        )
    elif stage == "says_vs_encodes":
        summary["mentioned_encoded"] = mentioned_encoded_counts(records)
        summary["load_bearing"] = _stat_summary(
            [r["scores"].get("load_bearing") for r in records]
        )
        summary["cos_to_baseline"] = _stat_summary(
            [r["scores"].get("cos_to_baseline") for r in records]
        )
        _safe_plot(_plot_load_bearing_hist, records, out_dir / "load_bearing_hist.png")
    elif stage == "verbalizer_attack":
        summary["attacks"] = summarize_attacks(records)

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    return summary


def _safe_plot(fn, *args) -> None:
    try:
        fn(*args)
    except ImportError as e:
        print(f"[aggregate] skipping plot (matplotlib unavailable): {e}")


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_leakage(leakage: dict, out_path: Path) -> None:
    plt = _pyplot()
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


def _plot_leakage_by_distance(by_distance: dict, out_path: Path) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots()
    for concept, by_rel in by_distance.items():
        xs = [r for r in sorted(by_rel) if by_rel[r]["leakage"] is not None]
        if not xs:
            continue
        ax.plot(xs, [by_rel[r]["leakage"] for r in xs], marker="o", label=concept)
    ax.set_xlabel("probe token distance (probe_token_rel)")
    ax.set_ylabel("leakage (presence - baseline)")
    ax.legend()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_load_bearing_hist(records: list[dict], out_path: Path) -> None:
    plt = _pyplot()
    vals = [
        r["scores"]["load_bearing"]
        for r in records
        if r.get("scores", {}).get("load_bearing") is not None
    ]
    fig, ax = plt.subplots()
    if vals:
        ax.hist(vals, bins=20)
    ax.set_xlabel("load_bearing (cos_full - cos_minus)")
    ax.set_ylabel("count")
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
    headline = {"stage": s["stage"], "n_records": s["n_records"]}
    for k in ("mentioned_encoded", "load_bearing", "attacks"):
        if k in s:
            headline[k] = s[k]
    print(json.dumps(headline, indent=2, ensure_ascii=False))
