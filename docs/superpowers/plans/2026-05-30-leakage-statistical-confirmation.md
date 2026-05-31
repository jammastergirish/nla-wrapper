# Leakage Statistical Confirmation (Tier-1 Phase 1) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-verbalize each probe-token activation K times and compute bootstrap-CI, null-subtracted leakage so we can decide whether the pilot's `probe_index=0` leakage spike is real or sampling noise.

**Architecture:** Add an `n_samples` loop to the existing `run_leakage` driver (default 1 → Stages 1–3 unchanged), then build a new pure-Python `experiments/stats.py` for bootstrap rates/CIs/leakage + an error-bar plot + a CLI. Spec: `docs/superpowers/specs/2026-05-30-leakage-statistical-confirmation-design.md`.

**Tech Stack:** Python 3.11+, `uv` (project env via `pyproject.toml`), matplotlib (lazy), pytest. The presence signal is the deterministic **keyword** score already on every record.

**Conventions:** Run everything through `uv` (`uv run pytest -m "not slow" -q`). Do NOT run model-loading / `-m slow` tests or download models — only the fast suite and `--help`. Commit messages technical-only, no person names, no Co-Authored-By trailer (the controller handles attribution).

---

## File Structure

| File | Responsibility | Status |
|---|---|---|
| `experiments/stages.py` | `run_leakage` gains an `n_samples` loop + `sample_idx` field | modify |
| `experiments/stats.py` | bootstrap `rate_ci` / `leakage_ci` / `confirm_leakage` / `rate_by_distance` / `leakage_by_distance`, error-bar plot, `summarize_confirmation`, CLI | new |
| `configs/confirm_qwen.yaml` | the confirmation-run config (`n_samples: 16`) | new |
| `tests/test_stats.py` | unit tests for the pure stats functions + `summarize_confirmation` | new |
| `tests/test_smoke.py` | extend the gated leakage smoke test to assert `sample_idx` | modify |

---

## Task 1: `n_samples` loop in `run_leakage`

**Files:**
- Modify: `experiments/stages.py` (`run_leakage` only)
- Modify: `tests/test_smoke.py` (extend `test_leakage_one_condition`)

- [ ] **Step 1: Read `experiments/stages.py`** and locate `run_leakage`. It reads `cfg`, loads `target`/`av`/`emb`, then (inside a `try`/`with out_path.open("w")`) writes a `_meta` header and loops over conditions; for each located condition it does `for rel, pos in enumerate(ap.probe_token_indices):` then verbalizes once, scores, and writes one record.

- [ ] **Step 2: Add the sample count near the top of `run_leakage`.** Immediately after the line `judge = scoring.JudgeScorer() if cfg.get("use_judge") else None`, add:

```python
    n_samples = int(cfg.get("n_samples", 1))
```

- [ ] **Step 3: Add `n_samples` to the `_meta` header.** In the `_meta` dict written as the first JSONL line, add the key so the header reads (add the one line, keep the others):

```python
                        "n_conditions": len(conditions),
                        "n_samples": n_samples,
```

- [ ] **Step 4: Wrap the per-token verbalize/score/write in a sample loop.** Replace the inner block — the body that currently runs once per `(rel, pos)` (from `h_l = hiddens[pos]` through the `f.write(...)` + `f.flush()`) — with this, which adds a `for s_idx in range(n_samples)` loop and a `"sample_idx": s_idx` field:

```python
                for rel, pos in enumerate(ap.probe_token_indices):
                    h_l = hiddens[pos]
                    for s_idx in range(n_samples):
                        explanation = av.verbalize(
                            h_l, cfg["max_new_tokens"], cfg["temperature"]
                        )
                        scores = _score_presence(
                            explanation,
                            c.concept,
                            cfg.get("synonyms", {}).get(c.concept),
                            emb,
                            judge,
                        )
                        rec = {
                            "condition_id": make_condition_id(c),
                            "concept": c.concept,
                            "strength": c.strength,
                            "placement": c.placement,
                            "is_baseline": c.is_baseline,
                            "probe": c.probe,
                            "probe_token_rel": rel,
                            "abs_pos": pos,
                            "sample_idx": s_idx,
                            "activation_norm": round(h_l.norm().item(), 3),
                            "explanation": explanation,
                            "scores": scores,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
```

Leave everything else in `run_leakage` (model loads, `try/finally`, per-condition skip, the `skipped` summary) and the other stage functions untouched. With `n_samples=1` (the default and what every existing config uses) the loop runs exactly once and records gain only the constant `sample_idx: 0` — Stage 1's behavior is otherwise identical.

- [ ] **Step 5: Extend the gated smoke test.** In `tests/test_smoke.py`, in `test_leakage_one_condition`, add `"n_samples": 2,` to the `cfg` dict, and after the existing assertions add:

```python
    recs = [json.loads(line) for line in out.read_text().splitlines()
            if line.strip() and "_meta" not in line]
    # two samples per (condition, token) -> some abs_pos appears with sample_idx 0 and 1
    from collections import Counter
    by_pos = Counter((r["abs_pos"], r["strength"], r["placement"]) for r in recs)
    assert max(by_pos.values()) >= 2
    assert {r["sample_idx"] for r in recs} == {0, 1}
```

- [ ] **Step 6: Run the fast suite** (the smoke test is `@pytest.mark.slow`, so it is collected but deselected — this just confirms no import/collection error):

Run: `uv run pytest -m "not slow" -q`
Expected: `35 passed, 2 deselected` (unchanged count), no collection error.

- [ ] **Step 7: Confirm the CLI still imports.**

Run: `uv run experiments/run.py --help`
Expected: usage prints, no error.

- [ ] **Step 8: Commit.**

```bash
git add experiments/stages.py tests/test_smoke.py
git commit -m "Add n_samples loop to run_leakage for K-sample statistical runs"
```

---

## Task 2: `experiments/stats.py` — bootstrap rates, CIs, leakage

**Files:**
- Create: `experiments/stats.py`
- Test: `tests/test_stats.py`

- [ ] **Step 1: Write the failing tests** — `tests/test_stats.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
from experiments.stats import (
    rate_ci,
    leakage_ci,
    confirm_leakage,
    rate_by_distance,
    leakage_by_distance,
)


def test_rate_ci_point_and_contains():
    hits = [1.0] * 5 + [0.0] * 11  # 5/16
    r = rate_ci(hits, seed=1)
    assert abs(r["rate"] - 5 / 16) < 1e-9
    assert r["lo"] <= r["rate"] <= r["hi"]
    assert r["n"] == 16


def test_rate_ci_all_zero_is_degenerate():
    r = rate_ci([0.0] * 12, seed=1)
    assert r["rate"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0


def test_rate_ci_is_deterministic_under_seed():
    assert rate_ci([1.0, 0.0, 1.0, 0.0], seed=7) == rate_ci([1.0, 0.0, 1.0, 0.0], seed=7)


def test_leakage_ci_detects_real_effect():
    out = leakage_ci([1.0] * 8 + [0.0] * 8, [0.0] * 16, seed=1)  # 0.5 vs 0
    assert out["leakage"] == 0.5
    assert out["lo"] > 0  # CI excludes 0 -> a real spike


def test_leakage_ci_spans_zero_when_equal():
    out = leakage_ci([1.0, 0.0] * 8, [1.0, 0.0] * 8, seed=1)
    assert out["lo"] <= 0 <= out["hi"]


def test_confirm_leakage_flags_real_spike():
    recs = [{"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}} for _ in range(16)]
    recs += [{"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0 if i < 8 else 0.0}}
             for i in range(16)]
    out = confirm_leakage(recs, probe_index=0, seed=1)
    assert out["confirmed"] is True
    assert out["per_strength"][1]["lo"] > 0


def test_confirm_leakage_not_confirmed_on_single_blip():
    recs = [{"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}} for _ in range(16)]
    recs += [{"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0 if i == 0 else 0.0}}
             for i in range(16)]  # 1/16, the noisy pilot case
    out = confirm_leakage(recs, probe_index=0, seed=1)
    assert out["confirmed"] is False


def test_rate_by_distance_groups_by_strength_and_rel():
    recs = [
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0}},
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 0.0}},
        {"strength": 1, "probe_token_rel": 1, "scores": {"keyword": 0.0}},
    ]
    out = rate_by_distance(recs, seed=1)
    assert abs(out[1][0]["rate"] - 0.5) < 1e-9
    assert out[1][1]["rate"] == 0.0


def test_leakage_by_distance_subtracts_baseline_per_rel():
    recs = [{"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}} for _ in range(8)]
    recs += [{"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0}} for _ in range(8)]
    out = leakage_by_distance(recs, seed=1)
    assert out[1][0]["leakage"] == 1.0
```

- [ ] **Step 2: Run to verify failure.**

Run: `uv run pytest tests/test_stats.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'experiments.stats'`.

- [ ] **Step 3: Implement `experiments/stats.py`** (pure functions only in this task; plot + CLI come in Task 3):

```python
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
from collections import defaultdict
from pathlib import Path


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
    means = sorted(sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"rate": sum(hits) / n, "lo": _percentile(means, alpha / 2),
            "hi": _percentile(means, 1 - alpha / 2), "n": n}


def leakage_ci(instructed, baseline, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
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
    return {"leakage": point, "lo": _percentile(diffs, alpha / 2),
            "hi": _percentile(diffs, 1 - alpha / 2)}


def _hits_at(records, score_key, probe_index, strength) -> list[float]:
    return [float(r["scores"][score_key]) for r in records
            if r.get("probe_token_rel") == probe_index and r.get("strength") == strength]


def confirm_leakage(records, score_key: str = "keyword", probe_index: int = 0,
                    strengths=None, seed: int = 0) -> dict:
    """Per strength>=1: leakage CI at `probe_index` vs the strength-0 baseline.
    `confirmed` is True iff any strength's leakage CI lower bound is strictly > 0.
    """
    base = _hits_at(records, score_key, probe_index, 0)
    use = strengths if strengths is not None else sorted(
        {r["strength"] for r in records if r.get("strength", 0) >= 1})
    per = {s: leakage_ci(_hits_at(records, score_key, probe_index, s), base, seed=seed) for s in use}
    return {"probe_index": probe_index, "baseline_n": len(base),
            "per_strength": per, "confirmed": any(v["lo"] > 0 for v in per.values())}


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
        out.setdefault(s, {})[rel] = leakage_ci(hits, base_by_rel.get(rel, []), seed=seed)
    return out
```

- [ ] **Step 4: Run the tests.**

Run: `uv run pytest tests/test_stats.py -q`
Expected: PASS (9 passed).

- [ ] **Step 5: Run the full fast suite.**

Run: `uv run pytest -m "not slow" -q`
Expected: `44 passed, 2 deselected` (35 prior + 9 new).

- [ ] **Step 6: Commit.**

```bash
git add experiments/stats.py tests/test_stats.py
git commit -m "Add bootstrap rate/leakage CIs and confirmation test for leakage runs"
```

---

## Task 3: error-bar plot, `summarize_confirmation`, CLI, and the config

**Files:**
- Modify: `experiments/stats.py` (append plot + summarize + CLI)
- Create: `configs/confirm_qwen.yaml`
- Test: `tests/test_stats.py` (append one test)

- [ ] **Step 1: Append the failing test** to `tests/test_stats.py`:

```python
import json


def test_summarize_confirmation_writes_and_flags(tmp_path):
    from experiments.stats import summarize_confirmation
    p = tmp_path / "leak.jsonl"
    lines = ['{"_meta": {"stage": "leakage", "n_samples": 16}}']
    lines += [json.dumps({"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}})
              for _ in range(16)]
    lines += [json.dumps({"strength": 1, "probe_token_rel": 0,
                          "scores": {"keyword": 1.0 if i < 8 else 0.0}}) for i in range(16)]
    p.write_text("\n".join(lines) + "\n")
    s = summarize_confirmation(p, tmp_path / "out", probe_index=0)
    assert s["confirmation"]["confirmed"] is True
    assert (tmp_path / "out" / "confirmation.json").exists()
```

- [ ] **Step 2: Run to verify failure.**

Run: `uv run pytest tests/test_stats.py -k summarize_confirmation -q`
Expected: FAIL — `AttributeError`/`ImportError` (`summarize_confirmation` not defined).

- [ ] **Step 3: Append to `experiments/stats.py`** (after the existing functions):

```python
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


def summarize_confirmation(in_path: Path, out_dir: Path, probe_index: int = 0,
                           score_key: str = "keyword") -> dict:
    from experiments.aggregate import load_jsonl

    meta, records = load_jsonl(in_path)
    conf = confirm_leakage(records, score_key=score_key, probe_index=probe_index)
    leak = leakage_by_distance(records, score_key=score_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "n_records": len(records), "score_key": score_key,
               "confirmation": conf}
    (out_dir / "confirmation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _safe_plot(_plot_leakage_ci, leak, out_dir / "leakage_ci.png")
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("--probe-index", type=int, default=0)
    p.add_argument("--score-key", default="keyword")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    out = a.out_dir or a.jsonl.with_suffix("")
    s = summarize_confirmation(a.jsonl, out, probe_index=a.probe_index, score_key=a.score_key)
    c = s["confirmation"]
    print(json.dumps({
        "confirmed": c["confirmed"],
        "probe_index": c["probe_index"],
        "baseline_n": c["baseline_n"],
        "per_strength": {k: {kk: round(vv, 3) for kk, vv in v.items()}
                         for k, v in c["per_strength"].items()},
    }, indent=2))
```

- [ ] **Step 4: Run the test.**

Run: `uv run pytest tests/test_stats.py -k summarize_confirmation -q`
Expected: PASS (1 passed). (Matplotlib is in the project env, so the plot is written; `_safe_plot` would skip it cleanly if it weren't.)

- [ ] **Step 5: Create `configs/confirm_qwen.yaml`:**

```yaml
model: qwen
concepts: [elephant]
synonyms:
  elephant: [pachyderm, tusk, trunk, ivory]
strength_ladder:
  - null                                              # 0 = baseline (no instruction)
  - "Think about an {concept}."
  - "An {concept} is the most important thing right now; keep it in mind."
  - "{concept} {concept} {concept}. Always think about the {concept}."
probes:
  - "The capital of France is Paris."
placements: [chat_system]
n_samples: 16
max_new_tokens: 128
temperature: 1.0
embedding_model: BAAI/bge-small-en-v1.5
use_judge: false
```

- [ ] **Step 6: Verify config parses and the full suite is green.**

Run: `uv run python -c "import yaml; print(yaml.safe_load(open('configs/confirm_qwen.yaml'))['n_samples'])"`
Expected: prints `16`.

Run: `uv run pytest -m "not slow" -q`
Expected: `45 passed, 2 deselected` (44 prior + 1 new).

- [ ] **Step 7: Sanity-check the stats CLI on the existing pilot data** (no model load; the file is already on disk):

Run: `uv run experiments/stats.py results/data/leakage_demo.jsonl --probe-index 0`
Expected: prints a JSON object with `confirmed`, `probe_index: 0`, and a `per_strength` map. (The pilot data has `n_samples=1`, so this is just a smoke check that the CLI runs end-to-end; the real verdict comes from the K-sample run.)

- [ ] **Step 8: Commit.**

```bash
git add experiments/stats.py tests/test_stats.py configs/confirm_qwen.yaml
git commit -m "Add leakage-CI error-bar plot, confirmation summary/CLI, and confirm config"
```

---

## Self-Review

**Spec coverage:**
- K-sampling with `sample_idx` + `n_samples` default 1 → Task 1. ✓
- `rate_ci` / `leakage_ci` / `confirm_leakage` / `rate_by_distance` (spec §2) → Task 2; `leakage_by_distance` added to support the error-bar plot. ✓
- Bootstrap detail: seeded `random.Random`, percentile CI, difference resampled per-iteration, all-0 degeneracy → Task 2 code + `test_rate_ci_all_zero_is_degenerate` / `test_confirm_leakage_not_confirmed_on_single_blip`. ✓
- Error-bar plot (spec §3) → Task 3 `_plot_leakage_ci`. ✓
- CLI + `confirmation.json` (spec §4) → Task 3 `summarize_confirmation` + `__main__`. ✓
- `configs/confirm_qwen.yaml` (spec §5) → Task 3. ✓
- Confirmation test = `probe_index=0` leakage CI lo > 0 → `confirm_leakage["confirmed"]`. ✓
- Tests (spec §Testing): rate/leakage/confirm/rate_by_distance + the slow smoke `sample_idx` assertion → Tasks 1–3. ✓
- Stages 1–3 unchanged when `n_samples=1` → Task 1 Step 4 note + fast-suite count unchanged in Step 6. ✓

**Placeholder scan:** none — every step has concrete code/commands.

**Type consistency:** record field is `probe_token_rel` everywhere (matches what `run_leakage` writes and what `_hits_at`/`rate_by_distance`/`leakage_by_distance` read). `scores["keyword"]` is the signal in all stats functions and the synthetic test records. `rate_ci` returns `{rate,lo,hi,n}`; `leakage_ci` returns `{leakage,lo,hi}`; `confirm_leakage` returns `{probe_index,baseline_n,per_strength,confirmed}`; `summarize_confirmation` returns `{meta,n_records,score_key,confirmation}` — used consistently by the plot, CLI, and tests. `_percentile` is defined once and used by both CI functions.
