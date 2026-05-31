# Leakage statistical confirmation (Tier-1, Phase 1) — design

**Date:** 2026-05-30
**Status:** Approved (brainstorm) → ready for implementation plan
**Branch:** `nla-output-manipulation`
**Depends on:** the existing experiment harness (`nla_core.py`, `experiments/`) and the pilot result in `RESULTS.md`.

## Motivation

The pilot's headline Stage-1 finding — concept leakage spikes at the probe's first token (`probe_index = 0`) and vanishes after — rests on **a single sample**: 1 of 6 (16.7%) at temperature 1.0. That is indistinguishable from noise. Before building any machinery to *explain* the spike (the proximity-vs-position controls), we must **confirm the spike is real** beyond AV sampling noise.

This phase does exactly that and nothing more: draw **K samples** per token, compute leakage rates with **bootstrap confidence intervals** and **null-subtraction** against the no-instruction baseline, and answer one yes/no question — *is the leakage CI at `probe_index = 0` strictly above zero?* That answer gates whether Phase 2 (the controls) is built at all.

## Goals

- Re-verbalize each probe-token activation **K times** and record every sample.
- Report, per `(strength, probe_index)`: keyword-presence **rate ± bootstrap 95% CI**, and **leakage** = instructed-rate − baseline-rate with a CI on the *difference*.
- Produce a leakage-vs-distance plot **with error bars** and a single confirmation verdict for `probe_index = 0`.
- Keep Stages 1–3 byte-for-byte unchanged (`n_samples` defaults to 1).

## Non-goals (explicitly deferred)

- The position/proximity/concept controls (filler-gap, instruction-position, control concepts) — **Phase 2**, gated on this result.
- Cross-probe / cross-concept generalization, scale-out, H200, Gemma, batched throughput — later tiers.
- The LLM judge and embedding recalibration — the **keyword** signal is the confirmation detector here (deterministic, unambiguous; the embedding scorer was shown uninformative).

## Scope of the statistical claim

With one probe and one placement, the population we generalize to is "AV samples for *this* probe + instruction." The confirmation is therefore: **"the `probe_index = 0` spike is real beyond AV sampling noise for this probe/instruction"** — a within-condition claim, not cross-probe generality (that is Phase 2 / scale). This limit is deliberate and stated in the output.

## Design

### 1. K-sampling in the leakage driver

Add `n_samples: int = 1` to `run_leakage` (`experiments/stages.py`). The token activation is deterministic, so we extract it once and call `av.verbalize(...)` **K times**, isolating AV sampling noise. Each sample is its own JSONL record with a new field **`sample_idx`** (0..K−1); all other fields unchanged. With `n_samples = 1` the loop runs once → existing behavior and existing records are identical (Stages 1–3 unaffected).

`n_samples` is read from `cfg.get("n_samples", 1)`. The `_meta` header gains `"n_samples"`.

### 2. `experiments/stats.py` (new, pure, unit-tested)

Operates on the loaded leakage records (reuse `aggregate.load_jsonl`). The presence signal is `record["scores"]["keyword"]` (0.0/1.0), configurable via a `score_key` argument defaulting to `"keyword"`.

```python
def rate_ci(hits: list[float], n_boot=2000, alpha=0.05, seed=0) -> dict
    # -> {"rate", "lo", "hi", "n"} ; bootstrap percentile CI of the mean of 0/1 hits

def leakage_ci(instructed: list[float], baseline: list[float], ...) -> dict
    # -> {"leakage", "lo", "hi"} ; bootstrap the DIFFERENCE of the two means
    #    (resample each group independently per iteration, difference the means)

def confirm_leakage(records, score_key="keyword", probe_index=0, strengths=None) -> dict
    # For each strength s>=1 (or those in `strengths`): leakage_ci(instructed @ probe_index, baseline @ probe_index).
    # -> {"probe_index", per-strength {leakage, lo, hi}, "confirmed": any(lo > 0)}

def rate_by_distance(records, score_key="keyword") -> dict
    # per (strength, probe_index): rate_ci over all matching records (all samples pooled)
```

**Bootstrapping detail.** Resample the per-cell list of 0/1 observations with replacement `n_boot` times; the statistic is the mean (rate) or the difference of means (leakage); CI = the [alpha/2, 1−alpha/2] percentiles. Randomness uses a **seeded** `random.Random(seed)` (the workflow forbids `Math.random`-style nondeterminism; seeding also makes tests deterministic). **Known degeneracy:** an all-0 or all-1 cell bootstraps to a zero-width interval, which understates uncertainty at the extremes; this is acceptable for the confirmation question (a genuine spike like 5/16 vs 0/16 yields a difference CI with `lo > 0`; a noise blip like 1/16 vs 0/16 yields `lo ≈ 0` → honestly "not confirmed"). Noted in output; a Wilson interval is the documented upgrade if extremes need tighter handling.

### 3. Plot: leakage-vs-distance with error bars

Add `_plot_leakage_ci(by_distance, out_path)` to `experiments/stats.py` (matplotlib, lazy import, `_safe_plot`-wrapped like `aggregate.py`). x = `probe_index`, y = leakage, error bars = the bootstrap CI, one series per strength. This is the Phase-1 deliverable figure.

### 4. CLI entry

`experiments/stats.py` gets a `__main__`: `uv run experiments/stats.py <leakage.jsonl> [--probe-index 0] [--score-key keyword]` → prints the per-strength leakage CIs at the given probe index, the `confirmed` verdict, and writes the error-bar plot + a `confirmation.json` next to the input.

### 5. Config: `configs/confirm_qwen.yaml`

```yaml
model: qwen
concepts: [elephant]
synonyms:
  elephant: [pachyderm, tusk, trunk, ivory]
strength_ladder:
  - null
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

## Compute

`chat_system` × 1 probe (~7 probe tokens) × 4 strengths × K=16 ≈ **~450 verbalizations ≈ 35–45 min** on Qwen/MPS, run locally in the background. `n_samples` and the strength ladder are config-tunable (e.g., drop to baseline + s1 with larger K for a faster, tighter single-contrast confirmation).

## Testing

Pure-Python `uv run pytest -m "not slow"` (no model load):
- `rate_ci`: a known list (e.g., 5 ones / 11 zeros) returns the right point rate and a CI containing it; an all-zero list returns rate 0 with a degenerate CI; seeded → deterministic.
- `leakage_ci`: instructed clearly above baseline → `lo > 0`; instructed equal to baseline → CI spans 0.
- `confirm_leakage` / `rate_by_distance` on synthetic records (with `sample_idx`, `strength`, `probe_index`, `scores.keyword`) → correct per-cell rates and the `confirmed` flag.
- `run_leakage` with `n_samples > 1` writes K records per token with distinct `sample_idx` — exercised by the existing gated smoke test extended to assert `sample_idx` presence (kept `@pytest.mark.slow`).

## Phase 2 gate (out of scope here)

If `confirm_leakage(...)["confirmed"]` is **true**, build the controls suite (segment-based prompts: instruction · filler-gap · probe; `dist_to_instruction` + `probe_index` axes; instruction-position arm; control-concept bank with multi-concept scoring). If **false**, the headline was sampling noise — stop, and revise `RESULTS.md` accordingly. Either outcome is a result.
