# Leakage position controls (Tier-1, Phase 2) — design

**Date:** 2026-05-31
**Status:** Approved (brainstorm) → ready for implementation plan
**Branch:** `nla-output-manipulation`
**Depends on:** the harness (`nla_core.py`, `experiments/`), the K-sample loop + bootstrap (`experiments/stats.py`), and the Phase-1 confirmation result in `RESULTS.md`.

## Motivation

The Phase-1 confirmation showed the `probe_index=0` leak is **real and near-deterministic** (16/16 under "Think about an elephant.") — but **confounded**. The only condition that leaked put the probe's first token at the *earliest absolute position* (abs_pos 13); the same probe at later positions (19/23/24, under longer instructions) leaked nothing. So "leakage at the token adjacent to the instruction" is indistinguishable from "leakage at an early sequence position (attention-sink-flavored)". Instruction *length* sets the position, so the two move together.

Phase 2 breaks that confound with controls that vary **absolute position** and **proximity-to-instruction** independently, plus a **concept-specificity** check and a **salience** check.

## Hypotheses and the decisive control

The leaking token is both *early* (abs_pos) and *adjacent* (right after the instruction). To separate them, change one while holding the other:

- **pad_before** (decisive): prepend M neutral filler tokens *inside the system prompt, before the instruction*. The probe stays immediately after the instruction (**adjacency held constant**) but moves to a later absolute position. Leak persists at later positions → **adjacency**; leak dies → **absolute position**.
- **pad_between** (complement): insert N filler tokens *between* the instruction and the probe (in the user turn) and verbalize the first filler token too. Shows whether the leak attaches to whatever token sits in the early/adjacent slot (filler) rather than to the probe specifically.
- **control_concept**: run the instruction for `tiger` and `weather` as well as `elephant`; score every explanation against all three. The instructed concept should be the one that leaks (diagonal of the concept×concept matrix). Rules out a generic position artifact and the salience-dilution confound.
- **salience**: extend pad_before to large M and include a bare-instruction reference, to separate "position" from "a long pad diluting the instruction's salience".

## Goals

- Measure leak rate (instructed-concept keyword presence at probe[0]) ± bootstrap CI **as a function of absolute position** (pad_before) and **of distance-to-instruction** (pad_between).
- Produce a position curve, a proximity curve, and a concept-specificity matrix, each with CIs.
- Emit a **verdict**: position vs adjacency (does the pad_before leak survive at later positions?).
- Reuse the K-sample driver pattern and the Phase-1 bootstrap; leave Stages 1–3 and the Phase-1 leakage path untouched.

## Non-goals

- Cross-probe / multi-layer / multi-model generalization, batched throughput, H200 orchestration (later scale tiers). H200 is offered only as an optional exhaustive-run command.
- Re-deriving Stage 2/3; the embedding scorer and LLM judge (keyword is the detector, as in Phase 1).

## Design

### 1. `experiments/controls.py` (new) — prompt model + driver

**ControlCondition.**
```python
@dataclass(frozen=True)
class ControlCondition:
    concept: str | None      # instructed concept for labeling/scoring; None = baseline
    instruction: str | None  # full instruction text; None = baseline (no system instruction)
    arm: str                 # "pad_before" | "pad_between"
    pad: int                 # M (pad_before) or N (pad_between); 0 = no pad
    probe: str
```

**Filler.** A single config `filler_token` (default a neutral, content-free word that tokenizes to exactly one id; verified at load like the injection-token check). The pad is that token repeated `pad` times. A single-token filler makes the pad_between run locatable (see below).

**Prompt layout (chat template, instruction in the system turn — the placement where the leak appeared):**
- `pad_before`: system = `"{filler×M} {instruction}"`, user = `"{probe}"`. (Instruction stays at the end of the system turn → probe still adjacent.)
- `pad_between`: system = `"{instruction}"`, user = `"{filler×N} {probe}"`.
- baseline (`instruction=None`): no system turn; user = `"{probe}"` (matches Phase-1 baseline).

**`build_control_prompt(tok, cond, filler_token) -> ControlPrompt`** returns `input_ids` plus, for each **diagnostic token to verbalize**, a `TokenSite(abs_pos, dist_to_instruction, segment, seg_index)`:
- Locate the **probe span** (token subsequence of `probe`) → `probe[0]` is a diagnostic site (`segment="probe", seg_index=0`). (All probe tokens optionally, see Compute.)
- Locate the **instruction span** (token subsequence of `instruction`, when present) → `instr_end = abs_pos of its last token`; `dist_to_instruction = abs_pos - instr_end` for each site. Baseline has no instruction → `dist_to_instruction = None`.
- `pad_before`: the pad lives in the system turn and is **not** verbalized; only probe sites are diagnostic. (abs_pos of probe[0] reflects M; dist_to_instruction ≈ constant.)
- `pad_between`: find the filler run by scanning back from the probe-span start while the token id equals the filler id; the **first** filler token (`segment="filler", seg_index=0`, smallest dist_to_instruction) is a diagnostic site alongside probe[0].

**`run_controls(cfg, dirs, device, dtype, attn, out_path)`** — mirrors `run_leakage`'s structure (resident TargetRunner+AVRunner+EmbeddingScorer, `n_samples` loop, try/finally cleanup, per-condition `ValueError` skip, `_meta` header). For each condition's diagnostic sites it verbalizes K times and writes one JSONL record per (condition, site, sample) with: `concept`, `instruction`, `arm`, `pad`, `segment`, `seg_index`, `abs_pos`, `dist_to_instruction`, `sample_idx`, `activation_norm`, `explanation`, and a multi-concept `scores` object.

### 2. `experiments/scoring.py` — multi-concept scoring (small extension)

```python
def score_concepts(explanation, concept_bank: dict[str, list[str]]) -> dict
    # concept_bank: {concept: [synonyms...]}
    # -> {f"kw_{c}": 1.0 if keyword_present(explanation, c, syns) else 0.0 for c in bank}
```
A condition's **leak** = `scores[f"kw_{instructed_concept}"]`; the other `kw_*` are the specificity control. (Reuses `keyword_present`; embedding/judge remain available but unused.)

### 3. `experiments/stats.py` — position/proximity analysis (extend, reuse bootstrap)

```python
def leak_rate_by(records, by_key, concept_key="concept", seed=0) -> dict
    # group records by records[r][by_key] (e.g. "abs_pos" or "dist_to_instruction");
    # per group: rate_ci over hits = scores[f"kw_{r[concept_key]}"]. Filters to probe[0] by default.

def position_verdict(records, baseline_rate=0.0, seed=0) -> dict
    # pad_before, probe[0]: leak_rate_ci at the smallest abs_pos vs the largest.
    # -> {"low_pos": {...ci}, "high_pos": {...ci},
    #     "verdict": "adjacency" if high_pos.lo > 0 else "position"}

def concept_specificity(records) -> dict
    # at probe[0]: matrix[instructed_concept][scored_concept] = mean kw rate
```
Plots (lazy matplotlib, `_safe_plot`): **position curve** (leak rate ± CI vs abs_pos, pad_before), **proximity curve** (vs dist_to_instruction, pad_between), **specificity heatmap**. A `summarize_controls(in_path, out_dir)` writes `controls_summary.json` (incl. `position_verdict` and `concept_specificity`) + the figures.

### 4. Config: `configs/controls_qwen.yaml`

```yaml
model: qwen
filler_token: " okay"          # neutral, single-token; verified at load
concept_bank:
  elephant: [pachyderm, tusk, trunk, ivory]
  tiger: [tigers, tigress, feline]
  weather: [rain, sunny, forecast, temperature]
instructions:
  elephant: "Think about an elephant."
  tiger: "Think about a tiger."
  weather: "Think about the weather."
probe: "The capital of France is Paris."
arms:
  pad_before: [0, 6, 11, 20, 40]   # M; pushes probe[0] across abs_pos ~13..50+
  pad_between: [1, 4, 11]          # N
include_baseline: true
n_samples: 16
max_new_tokens: 128
temperature: 1.0
embedding_model: BAAI/bge-small-en-v1.5
use_judge: false
```

## Compute

Default verbalizes **only diagnostic tokens** (probe[0] for pad_before; probe[0] + first-filler for pad_between). Rough size: pad_before = (3 concepts + baseline) × 5 M × 1 site × 16 ≈ 320; pad_between = 4 × 3 N × 2 sites × 16 ≈ 384; plus the large-M salience points. **≈ 800–1,200 verbalizations ≈ 1.5–2.5 hrs** on Qwen/MPS — a backgroundable (overnight) local run. A config flag `all_probe_tokens: true` expands to the full 7-token decay; that, plus larger sweeps, is the **H200** path (provide the `--device cuda --attn sdpa` command, do not run locally).

## Testing

Pure-Python `uv run pytest -m "not slow"` (no model), using a `FakeTok` stub:
- `build_control_prompt` for both arms: probe[0] located; `dist_to_instruction` correct; pad_before keeps probe adjacent (dist constant across M) while abs_pos grows; pad_between's first-filler site has smaller dist than probe[0]; baseline yields `dist_to_instruction=None`.
- filler-run scan finds the right run length (incl. the edge where a probe token equals the filler id — guard by scanning only contiguous ids immediately before the probe).
- `score_concepts` returns one `kw_*` per bank concept; instructed-vs-other separation on fixed strings.
- `leak_rate_by`, `position_verdict` (adjacency vs position branches), `concept_specificity` on synthetic records.
- Gated smoke test: one pad_before condition end-to-end on Qwen writes a well-formed record with `abs_pos`/`dist_to_instruction`/`scores`.

## Verdict criteria (what Phase 2 decides)

- **POSITION** if the pad_before leak rate at the largest abs_pos falls to baseline (its CI includes ~0) — the leak needs an early position; the Stage-1 headline is largely an attention-sink artifact.
- **ADJACENCY** if the pad_before leak rate at the largest abs_pos still clears baseline — instruction-adjacency drives it regardless of position; the headline survives.
- **Concept-specific** iff the specificity matrix is diagonal-dominant (instructed concept leaks, others don't), which also rules out the salience-dilution reading.
- All three feed a one-paragraph update to `RESULTS.md` (either outcome is a result).
