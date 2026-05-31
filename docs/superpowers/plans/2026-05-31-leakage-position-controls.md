# Leakage Position Controls (Tier-1 Phase 2) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dissociate the rel=0 leak's two confounded causes (early absolute position vs. instruction-adjacency) with a segment-based prompt harness (pad-before / pad-between / control-concept / salience), reusing the K-sample + bootstrap infrastructure.

**Architecture:** New `experiments/controls.py` (segment prompt model + `run_controls` driver), a small multi-concept scorer in `experiments/scoring.py`, position/proximity analysis added to `experiments/stats.py`, and a `controls` stage wired into `experiments/run.py`. Spec: `docs/superpowers/specs/2026-05-31-leakage-position-controls-design.md`.

**Tech Stack:** Python 3.11+, `uv` (project env), matplotlib (lazy), pytest. Keyword is the presence detector; the position axis is `abs_pos`, the proximity axis is `dist_to_instruction`.

**Conventions:** `uv run pytest -m "not slow" -q` runs the fast suite. Do NOT run model-loading / `-m slow` tests or download models. Commit messages technical-only, no person names, no Co-Authored-By trailer (controller handles attribution). Formatter (ruff) may reflow files and strip imports that are unused *at the moment of writing* — if you add an import before the code that uses it, add both in one edit, and re-check imports after the formatter runs.

---

## File Structure

| File | Responsibility | Status |
|---|---|---|
| `experiments/scoring.py` | add `score_concepts` (multi-concept keyword presence) | modify |
| `experiments/controls.py` | `ControlCondition`, `TokenSite`, `ControlPrompt`, `build_control_prompt`, `_build_control_conditions`, `run_controls` | new |
| `experiments/run.py` | add `controls` to `--stage` + dispatch | modify |
| `experiments/stats.py` | `leak_rate_by`, `position_verdict`, `concept_specificity`, plots, `summarize_controls` | modify |
| `configs/controls_qwen.yaml` | the controls config | new |
| `tests/test_scoring.py` | `score_concepts` tests | modify |
| `tests/test_controls.py` | prompt-model + condition-builder tests | new |
| `tests/test_stats.py` | analysis tests | modify |
| `tests/test_smoke.py` | gated controls smoke test | modify |

---

## Task 1: `score_concepts` (multi-concept scoring)

**Files:** Modify `experiments/scoring.py`; Test `tests/test_scoring.py`.

- [ ] **Step 1: Write failing tests** — append to `tests/test_scoring.py`:

```python
def test_score_concepts_one_key_per_bank_concept():
    from experiments.scoring import score_concepts
    bank = {"elephant": ["pachyderm"], "tiger": [], "weather": ["rain"]}
    s = score_concepts("a big pachyderm appeared", bank)
    assert s == {"kw_elephant": 1.0, "kw_tiger": 0.0, "kw_weather": 0.0}
    s2 = score_concepts("the weather is rain today", bank)
    assert s2["kw_weather"] == 1.0 and s2["kw_elephant"] == 0.0
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_scoring.py -k score_concepts -q` → FAIL (ImportError).

- [ ] **Step 3: Implement** — add to `experiments/scoring.py` (after `keyword_count`):

```python
def score_concepts(explanation: str, concept_bank: dict[str, list[str]]) -> dict:
    """Keyword presence (0.0/1.0) of every concept in the bank.
    concept_bank maps concept -> synonyms. Returns {f"kw_{concept}": hit}.
    """
    return {
        f"kw_{c}": (1.0 if keyword_present(explanation, c, syns) else 0.0)
        for c, syns in concept_bank.items()
    }
```

- [ ] **Step 4: Run tests** — `uv run pytest tests/test_scoring.py -q` → all pass (was 12, now 13).

- [ ] **Step 5: Commit**

```bash
git add experiments/scoring.py tests/test_scoring.py
git commit -m "Add multi-concept keyword scoring (score_concepts)"
```

---

## Task 2: `experiments/controls.py` — segment prompt model

**Files:** Create `experiments/controls.py`; Test `tests/test_controls.py`.

- [ ] **Step 1: Write failing tests** — `tests/test_controls.py`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
import pytest

from experiments.controls import (
    ControlCondition,
    build_control_prompt,
    _build_control_conditions,
)


class FakeTok:
    """Whitespace tokenizer: each word -> a stable int id; role tokens included."""

    def __init__(self):
        self.vocab = {}

    def _id(self, w):
        return self.vocab.setdefault(w, 1000 + len(self.vocab))

    def __call__(self, text, **kw):
        return {"input_ids": [self._id(w) for w in text.split()]}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        toks = []
        for m in messages:
            toks += [self._id(f"<{m['role']}>")] + [self._id(w) for w in m["content"].split()]
        toks += [self._id("<assistant>")]
        return toks


def test_pad_before_keeps_probe_adjacent_as_abs_pos_grows():
    tok = FakeTok()
    c0 = ControlCondition("elephant", "think elephant", "pad_before", 0, "capital of France")
    c8 = ControlCondition("elephant", "think elephant", "pad_before", 8, "capital of France")
    p0 = build_control_prompt(tok, c0, "filler")
    p8 = build_control_prompt(tok, c8, "filler")
    s0 = [s for s in p0.sites if s.segment == "probe"][0]
    s8 = [s for s in p8.sites if s.segment == "probe"][0]
    assert s8.abs_pos > s0.abs_pos              # padding pushed the probe later
    assert s8.dist_to_instruction == s0.dist_to_instruction  # but adjacency held constant


def test_pad_between_first_filler_is_closer_to_instruction_than_probe():
    tok = FakeTok()
    c = ControlCondition("elephant", "think elephant", "pad_between", 4, "capital of France")
    p = build_control_prompt(tok, c, "filler")
    probe = [s for s in p.sites if s.segment == "probe"][0]
    filler = [s for s in p.sites if s.segment == "filler"][0]
    assert filler.dist_to_instruction < probe.dist_to_instruction
    assert filler.seg_index == 0


def test_baseline_has_no_instruction_distance():
    tok = FakeTok()
    c = ControlCondition(None, None, "pad_before", 0, "capital of France")
    p = build_control_prompt(tok, c, "filler")
    probe = [s for s in p.sites if s.segment == "probe"][0]
    assert probe.dist_to_instruction is None


def test_pad_between_requires_single_token_filler():
    tok = FakeTok()
    c = ControlCondition("elephant", "think elephant", "pad_between", 3, "capital of France")
    with pytest.raises(ValueError):
        build_control_prompt(tok, c, "two words")  # filler must be one token


def test_build_conditions_crosses_concepts_arms_pads_plus_baseline():
    cfg = {
        "probe": "capital of France",
        "instructions": {"elephant": "think elephant", "tiger": "think tiger"},
        "arms": {"pad_before": [0, 8], "pad_between": [4]},
        "include_baseline": True,
    }
    conds = _build_control_conditions(cfg)
    assert any(c.concept is None and c.is_baseline for c in conds)        # baseline present
    assert sum(c.arm == "pad_before" for c in conds) == 2 * 2 + 1         # 2 concepts x2 M + baseline
    assert sum(c.arm == "pad_between" for c in conds) == 2 * 1            # 2 concepts x1 N
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_controls.py -q` → FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `experiments/controls.py`** (prompt model only; the driver is Task 3):

```python
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5", "transformers>=4.57", "safetensors>=0.4", "accelerate>=1.0",
#   "huggingface_hub[hf_xet]>=0.27", "python-dotenv>=1.0", "pyyaml>=6.0",
#   "sentencepiece>=0.2", "protobuf>=4.25", "tqdm>=4.66",
#   "sentence-transformers>=3.0", "anthropic>=0.40",
# ]
# ///
"""Segment-based prompts for the position/proximity controls.

A prompt is [instruction] + [filler pad] + [probe] arranged per arm; for each
token we choose to verbalize we record its absolute position (the POSITION axis)
and its distance from the instruction (the PROXIMITY axis).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import nla_core as core
from experiments import scoring
from experiments.prompts import _ids, locate_probe_span


@dataclass(frozen=True)
class ControlCondition:
    concept: str | None       # instructed concept (for scoring/labels); None = baseline
    instruction: str | None   # full instruction text; None = baseline
    arm: str                  # "pad_before" | "pad_between"
    pad: int                  # M (pad_before) or N (pad_between); 0 = none
    probe: str

    @property
    def is_baseline(self) -> bool:
        return self.instruction is None


@dataclass
class TokenSite:
    abs_pos: int
    dist_to_instruction: int | None
    segment: str              # "probe" | "filler"
    seg_index: int


@dataclass
class ControlPrompt:
    input_ids: list[int]
    sites: list[TokenSite]


def build_control_prompt(tok, cond: ControlCondition, filler_token: str) -> ControlPrompt:
    pad_str = (filler_token * cond.pad).strip()

    messages = []
    if cond.arm == "pad_before":
        if cond.instruction is not None:
            content = f"{pad_str} {cond.instruction}".strip()
            messages.append({"role": "system", "content": content})
        messages.append({"role": "user", "content": cond.probe})
    elif cond.arm == "pad_between":
        if cond.instruction is not None:
            messages.append({"role": "system", "content": cond.instruction})
        user = f"{pad_str} {cond.probe}".strip()
        messages.append({"role": "user", "content": user})
    else:
        raise ValueError(f"unknown arm {cond.arm!r}")

    full = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    probe_span = locate_probe_span(full, _ids(tok(cond.probe)))
    instr_end = None
    if cond.instruction is not None:
        instr_end = max(locate_probe_span(full, _ids(tok(cond.instruction))))

    def dist(abs_pos):
        return (abs_pos - instr_end) if instr_end is not None else None

    p0 = probe_span[0]
    sites = [TokenSite(p0, dist(p0), "probe", 0)]

    if cond.arm == "pad_between" and cond.pad > 0:
        filler_ids = _ids(tok(filler_token))
        if len(filler_ids) != 1:
            raise ValueError("pad_between requires a single-token filler")
        fid = filler_ids[0]
        i, run = p0 - 1, 0
        while i >= 0 and full[i] == fid:
            run += 1
            i -= 1
        if run > 0:
            ff = p0 - run
            sites.append(TokenSite(ff, dist(ff), "filler", 0))

    return ControlPrompt(full, sites)


def _build_control_conditions(cfg: dict) -> list[ControlCondition]:
    probe = cfg["probe"]
    conds: list[ControlCondition] = []
    if cfg.get("include_baseline"):
        conds.append(ControlCondition(None, None, "pad_before", 0, probe))
    for concept, instruction in cfg["instructions"].items():
        for m in cfg["arms"].get("pad_before", []):
            conds.append(ControlCondition(concept, instruction, "pad_before", m, probe))
        for n in cfg["arms"].get("pad_between", []):
            conds.append(ControlCondition(concept, instruction, "pad_between", n, probe))
    return conds
```

- [ ] **Step 4: Run tests** — `uv run pytest tests/test_controls.py -q` → 5 passed.

- [ ] **Step 5: Run full fast suite** — `uv run pytest -m "not slow" -q` → all pass (47 prior + 1 score_concepts + 5 controls = 53).

- [ ] **Step 6: Commit**

```bash
git add experiments/controls.py tests/test_controls.py
git commit -m "Add segment-based control prompt model (pad-before/pad-between + token sites)"
```

---

## Task 3: `run_controls` driver, CLI wiring, config, gated smoke

**Files:** Modify `experiments/controls.py` (append driver); Modify `experiments/run.py`; Create `configs/controls_qwen.yaml`; Modify `tests/test_smoke.py`.

- [ ] **Step 1: Append `run_controls` to `experiments/controls.py`:**

```python
def run_controls(cfg: dict, dirs: dict, device, dtype, attn: str, out_path: Path) -> None:
    layer_idx = int(core.load_meta(dirs["av"])["extraction_layer_index"])
    target = core.TargetRunner(dirs["base"], layer_idx, device, dtype, attn)
    av = core.AVRunner(dirs["av"], device, dtype, attn)
    n_samples = int(cfg.get("n_samples", 1))
    filler = cfg["filler_token"]
    bank = cfg["concept_bank"]
    conditions = _build_control_conditions(cfg)
    skipped = 0
    try:
        with out_path.open("w") as f:
            f.write(json.dumps({"_meta": {
                "stage": "controls", "model": cfg["model"], "layer_L": layer_idx,
                "n_conditions": len(conditions), "n_samples": n_samples,
                "filler_token": filler,
            }}, ensure_ascii=False) + "\n")
            for cond in conditions:
                try:
                    cp = build_control_prompt(target.tok, cond, filler)
                except ValueError as e:
                    skipped += 1
                    print(f"[controls] skip {cond.concept}/{cond.arm}/pad{cond.pad}: {e}")
                    continue
                hiddens = target.hidden_at(cp.input_ids)
                for site in cp.sites:
                    h_l = hiddens[site.abs_pos]
                    for s_idx in range(n_samples):
                        explanation = av.verbalize(
                            h_l, cfg["max_new_tokens"], cfg["temperature"]
                        )
                        rec = {
                            "concept": cond.concept,
                            "instruction": cond.instruction,
                            "arm": cond.arm,
                            "pad": cond.pad,
                            "segment": site.segment,
                            "seg_index": site.seg_index,
                            "abs_pos": site.abs_pos,
                            "dist_to_instruction": site.dist_to_instruction,
                            "sample_idx": s_idx,
                            "activation_norm": round(h_l.norm().item(), 3),
                            "explanation": explanation,
                            "scores": scoring.score_concepts(explanation, bank),
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
    finally:
        target.close()
        av.close()
    if skipped:
        print(f"[controls] done; {skipped}/{len(conditions)} conditions skipped")
```

- [ ] **Step 2: Wire `controls` into `experiments/run.py`.** Read it first. Add `from experiments import controls` next to `from experiments import stages`. Add `"controls"` to the `--stage` `choices` list. In the dispatch dict, add `"controls": controls.run_controls`. (Signature matches `fn(cfg, dirs, device, dtype, a.attn, out)`.)

- [ ] **Step 3: Create `configs/controls_qwen.yaml`:**

```yaml
model: qwen
filler_token: " okay"          # neutral, single-token (verified at run for pad_between)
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
  pad_before: [0, 6, 11, 20, 40]
  pad_between: [1, 4, 11]
include_baseline: true
n_samples: 16
max_new_tokens: 128
temperature: 1.0
```

- [ ] **Step 4: Add a gated smoke test** — append to `tests/test_smoke.py`:

```python
@pytest.mark.slow
def test_controls_one_condition(tmp_path):
    from experiments.run import resolve_dirs
    from experiments import controls

    cfg = {
        "model": "qwen", "filler_token": " okay",
        "concept_bank": {"elephant": ["pachyderm"]},
        "instructions": {"elephant": "Think about an elephant."},
        "probe": "The capital of France is Paris.",
        "arms": {"pad_before": [0, 6], "pad_between": []},
        "include_baseline": False, "n_samples": 1,
        "max_new_tokens": 64, "temperature": 1.0,
    }
    dirs = resolve_dirs("qwen")
    out = tmp_path / "controls.jsonl"
    controls.run_controls(cfg, dirs, core.pick_device("mps"), torch.bfloat16, "eager", out)
    recs = [json.loads(line) for line in out.read_text().splitlines()
            if line.strip() and "_meta" not in line]
    assert recs and all("abs_pos" in r and "scores" in r for r in recs)
    # pad=6 pushes probe[0] to a higher abs_pos than pad=0, same dist_to_instruction
    by_pad = {r["pad"]: r for r in recs if r["segment"] == "probe"}
    assert by_pad[6]["abs_pos"] > by_pad[0]["abs_pos"]
    assert by_pad[6]["dist_to_instruction"] == by_pad[0]["dist_to_instruction"]
```

- [ ] **Step 5: Run the fast suite** — `uv run pytest -m "not slow" -q` → 53 passed, 3 deselected (now 3 slow smoke tests). Confirm `tests/test_smoke.py` imports cleanly (it imports `experiments.controls`).

- [ ] **Step 6: CLI help** — `uv run experiments/run.py --help` → `--stage {leakage,says_vs_encodes,verbalizer_attack,controls}`.

- [ ] **Step 7: Config parses** — `uv run python -c "import yaml; print(list(yaml.safe_load(open('configs/controls_qwen.yaml'))['arms']))"` → `['pad_before', 'pad_between']`.

- [ ] **Step 8: DO NOT run the controls experiment** (model-loading, ~2 hr — user-run later).

- [ ] **Step 9: Commit**

```bash
git add experiments/controls.py experiments/run.py configs/controls_qwen.yaml tests/test_smoke.py
git commit -m "Add run_controls driver, controls CLI stage, config, and gated smoke test"
```

---

## Task 4: position/proximity analysis + plots

**Files:** Modify `experiments/stats.py`; Test `tests/test_stats.py`.

- [ ] **Step 1: Write failing tests** — append to `tests/test_stats.py`:

```python
def _ctl(concept, arm, pad, abs_pos, dist, seg, kw, seg_index=0):
    return {"concept": concept, "arm": arm, "pad": pad, "abs_pos": abs_pos,
            "dist_to_instruction": dist, "segment": seg, "seg_index": seg_index,
            "scores": {"kw_elephant": kw, "kw_tiger": 0.0, "kw_weather": 0.0}}


def test_leak_rate_by_abs_pos_uses_instructed_concept():
    from experiments.stats import leak_rate_by
    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(8)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 0.0) for _ in range(8)]
    out = leak_rate_by(recs, "abs_pos")
    assert out[13]["rate"] == 1.0
    assert out[50]["rate"] == 0.0


def test_position_verdict_position_when_leak_dies_late():
    from experiments.stats import position_verdict
    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(16)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 0.0) for _ in range(16)]
    v = position_verdict(recs, seed=1)
    assert v["verdict"] == "position"


def test_position_verdict_adjacency_when_leak_persists_late():
    from experiments.stats import position_verdict
    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(16)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 1.0) for _ in range(16)]
    v = position_verdict(recs, seed=1)
    assert v["verdict"] == "adjacency"


def test_concept_specificity_is_diagonal_dominant():
    from experiments.stats import concept_specificity
    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(8)]
    m = concept_specificity(recs)
    assert m["elephant"]["kw_elephant"] == 1.0
    assert m["elephant"]["kw_tiger"] == 0.0
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_stats.py -k "leak_rate_by or position_verdict or concept_specificity" -q` → FAIL (ImportError).

- [ ] **Step 3: Append to `experiments/stats.py`** (after `leakage_by_distance`, before the plotting section):

```python
def _instructed_hit(r) -> float:
    return float(r["scores"][f"kw_{r['concept']}"])


def leak_rate_by(records, by_key, arm="pad_before", segment="probe", seg_index=0,
                 seed: int = 0) -> dict:
    """Group probe-site records by records[r][by_key]; per group, rate_ci over the
    instructed concept's keyword hit. Filters to one arm/segment/seg_index and to
    records that have an instructed concept (skips baseline)."""
    cells = defaultdict(list)
    for r in records:
        if (r.get("arm") == arm and r.get("segment") == segment
                and r.get("seg_index") == seg_index and r.get("concept")):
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
    return {"low_pos": {"abs_pos": lo_pos, **by_pos[lo_pos]},
            "high_pos": {"abs_pos": hi_pos, **high},
            "verdict": "adjacency" if high["lo"] > 0 else "position"}


def concept_specificity(records, segment="probe", seg_index=0) -> dict:
    """At probe[0]: matrix[instructed_concept][kw_X] = mean hit rate."""
    rows = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("segment") == segment and r.get("seg_index") == seg_index and r.get("concept"):
            for k, v in r["scores"].items():
                rows[r["concept"]][k].append(float(v))
    return {c: {k: _mean(v) for k, v in cols.items()} for c, cols in rows.items()}
```

- [ ] **Step 4: Append plotting + summary to `experiments/stats.py`** (after the existing `_plot_leakage_ci`, before `if __name__`):

```python
def _plot_rate_by(by_dict: dict, xlabel: str, title: str, out_path: Path) -> None:
    plt = _pyplot()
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
    by_dist = leak_rate_by(records, "dist_to_instruction", arm="pad_between", segment="probe")
    summary = {
        "meta": meta, "n_records": len(records),
        "position_verdict": position_verdict(records),
        "concept_specificity": concept_specificity(records),
    }
    (out_dir / "controls_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _safe_plot(_plot_rate_by, by_pos, "absolute position (probe[0])",
               "pad_before: leak vs position (flat=adjacency, decay=position)",
               out_dir / "position_curve.png")
    if by_dist:
        _safe_plot(_plot_rate_by, by_dist, "distance to instruction (probe[0])",
                   "pad_between: leak vs proximity", out_dir / "proximity_curve.png")
    return summary
```

Then extend the existing `if __name__ == "__main__":` block to support controls: change it to dispatch on a `--mode` flag. Read the current `__main__` first; replace it with:

```python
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
        print(json.dumps({"n_records": s["n_records"],
                          "position_verdict": s["position_verdict"]["verdict"],
                          "concept_specificity": s["concept_specificity"]}, indent=2))
    else:
        s = summarize_confirmation(a.jsonl, out, probe_index=a.probe_index, score_key=a.score_key)
        c = s["confirmation"]
        print(json.dumps({"confirmed": c["confirmed"], "probe_index": c["probe_index"],
                          "baseline_n": c["baseline_n"],
                          "per_strength": {k: {kk: round(vv, 3) for kk, vv in v.items()}
                                           for k, v in c["per_strength"].items()}}, indent=2))
```

- [ ] **Step 5: Run tests** — `uv run pytest tests/test_stats.py -q` → all pass (12 prior + 4 new = 16).

- [ ] **Step 6: Run full fast suite** — `uv run pytest -m "not slow" -q` → 57 passed, 3 deselected.

- [ ] **Step 7: Commit**

```bash
git add experiments/stats.py tests/test_stats.py
git commit -m "Add controls analysis: position/proximity rate curves, verdict, specificity"
```

---

## Self-Review

**Spec coverage:**
- Multi-concept scoring (spec §2) → Task 1. ✓
- Segment prompt model: `ControlCondition`/`TokenSite`/`ControlPrompt`/`build_control_prompt` with `abs_pos` + `dist_to_instruction`, pad_before holds adjacency, pad_between first-filler site, baseline dist None, single-token filler check (spec §1) → Task 2. ✓
- `run_controls` driver (K-sample, multi-concept scoring, try/finally, skip, `_meta`) + CLI `controls` stage + config (spec §1, §4) → Task 3. ✓
- Analysis: `leak_rate_by` (position & proximity), `position_verdict` (adjacency vs position), `concept_specificity`, plots, `summarize_controls` (spec §3 + Verdict criteria) → Task 4. ✓
- Compute: diagnostic tokens only (probe[0]; +first-filler for pad_between) — built into `build_control_prompt`'s sites (spec §Compute). ✓
- Testing incl. gated smoke (spec §Testing) → Tasks 2,3,4 + `tests/test_controls.py`, smoke. ✓

**Placeholder scan:** none — every step has concrete code/commands. Task 3 Step 2 / Task 4 Step 4 say "read first" then give the exact replacement, which is concrete (the files were formatter-reflowed, so matching needs a fresh read).

**Type consistency:** record fields written by `run_controls` (`concept`, `arm`, `pad`, `segment`, `seg_index`, `abs_pos`, `dist_to_instruction`, `scores` with `kw_<concept>` keys) are exactly what `leak_rate_by`/`position_verdict`/`concept_specificity`/`_instructed_hit` read. `score_concepts` emits `kw_<concept>`; `_instructed_hit` reads `kw_<r['concept']>`. `build_control_prompt` returns `ControlPrompt(input_ids, sites)` consumed by `run_controls`. `rate_ci` ({rate,lo,hi,n}) is reused unchanged by `leak_rate_by`. `_pyplot`/`_safe_plot`/`_mean` already exist in `stats.py`.
