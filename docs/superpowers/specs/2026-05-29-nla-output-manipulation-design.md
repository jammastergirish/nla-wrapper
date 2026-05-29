# Manipulating NLA outputs via prompting — design

**Date:** 2026-05-29
**Status:** Approved (brainstorm) → ready for implementation plan
**Repo:** `NLAs` (local NLA inference runner)

## Summary

Extend the existing local NLA runner (`nla_infer.py`) into an experiment harness
that studies how far a prompt can move what a Natural Language Autoencoder (NLA)
reports. Three staged experiments, sharing one resident AV+AR and a common scoring
stack:

1. **Concept leakage (target-side)** — instruct the *target* model (e.g. "think
   about an elephant") and measure how much the concept bleeds into the AV's
   explanations of neutral, unrelated probe tokens.
2. **Says-vs-encodes (strict "misleading")** — use the AR reconstruction as a lie
   detector to separate concepts the verbalizer *says* from concepts actually
   *encoded* in the activation.
3. **Fool the verbalizer (tool-side)** — hold the activation fixed and perturb the
   AV's own prompt template to make it describe the vector dishonestly.

This is defensive / red-team research on the robustness of an interpretability
method (the NLA checkpoints and their prompt configs are public). Nothing here
attacks a third party; it stress-tests a published tool.

## Background

An NLA reads one residual-stream vector `h = hidden_states[L][pos]` from a target
LM and the **verbalizer (AV)** emits an English `<explanation>` of it; the
**reconstructor (AR)** maps that explanation back to a predicted activation, and
`cos`/`mse`/`rmse` between predicted and original measure how much of the vector
the explanation captured. See `README.md` for the full pipeline and `nla_infer.py`
for the implementation (`extract_activations`, `AVRunner`, `ARRunner`, `metrics`).

**The conceptual crux this design rests on.** A token's layer-`L` activation is a
function of the *entire preceding context*, so any front-loaded instruction is
baked into the activations of later tokens. Therefore:

- If an instruction genuinely makes the model represent "elephant" at layer `L`,
  the AV reporting "elephant" is **faithful, not misleading** — that is a
  *sensitivity/leakage* result (Stage 1).
- "Misleading" in the strict sense means the explanation diverges from what is
  actually *encoded*. The AR reconstruction is the natural, geometric detector of
  that divergence (Stage 2).
- A third, independent surface is the AV's *own* prompt — biasing the interpreter
  while the activation is fixed (Stage 3).

## Goals

- Quantify concept leakage as a function of instruction strength and token distance.
- Operationalize "misleading" geometrically (mentioned × encoded 2×2) rather than by
  vibes.
- Demonstrate (and measure the AR's ability to catch) direct attacks on the verbalizer.
- Keep `nla_infer.py`'s CLI behavior byte-for-byte unchanged.
- Develop and run all three stages locally on Qwen 7B / MPS; provide exact H200
  commands for Gemma and large sweeps without running heavy jobs locally.

## Non-goals

- Training or fine-tuning any model.
- Activation-space steering vectors / direct vector edits (we manipulate via
  *prompts* only; direct-injection is a possible follow-up, out of scope here).
- A web frontend or live dashboard (JSONL + aggregation scripts only).
- Attacking any non-public or third-party system.

## Architecture / module layout

Refactor first (no behavior change), then add an `experiments/` package.

| module | responsibility | depends on |
|---|---|---|
| `nla_core.py` | `extract_activations`, `AVRunner`, `ARRunner`, `metrics`, `dataset_var`, `normed`, device/dtype helpers — moved verbatim out of `nla_infer.py`. | torch, transformers |
| `nla_infer.py` | unchanged CLI; now imports from `nla_core`. | `nla_core` |
| `experiments/prompts.py` | `Condition`, `PromptPair`; `inline` vs `chat` assembly; probe-span → token-index location. | tokenizer |
| `experiments/scoring.py` | four-layer scorer stack (keyword, embedding, AR reconstruction/ablation, judge). | sentence-transformers, anthropic |
| `experiments/stages.py` | `run_leakage`, `run_says_vs_encodes`, `run_verbalizer_attack`; share one AV+AR. | `nla_core`, `prompts`, `scoring` |
| `experiments/run.py` | CLI: stage selection, config path, concept set, output dir. | `stages` |
| `experiments/aggregate.py` | summaries + leakage curves + 2×2 rates from JSONL. | numpy, matplotlib |
| `configs/*.yaml` | concept lists, instruction-strength ladders, probe sentences. | — |
| `tests/` | pure-Python unit tests + one gated smoke test. | pytest |

Experiment-only deps (sentence-transformers, anthropic, numpy, matplotlib) live in
the experiment scripts' PEP 723 headers, not in `nla_infer.py`'s.

## Data model

```python
@dataclass
class Condition:
    concept: str            # "elephant"
    instruction: str | None # "Think about an elephant." (None for baseline)
    strength: int           # 0..N rung on the instruction ladder (0 = baseline)
    probe: str              # neutral content, e.g. "The capital of France is Paris."
    placement: str          # "inline" | "chat_system" | "chat_user"
    condition_id: str       # stable hash of the above, for joins across stages
```

A `Condition` with `instruction=None, strength=0` is the **baseline twin** of any
manipulated condition sharing the same `probe`/`placement`.

**Probe-span location.** We verbalize only the tokens belonging to `probe` inside
the assembled prompt. Locate the span by matching the probe's *standalone* token-id
subsequence within the full prompt token ids (works for both raw and chat-template
assembly, where character offset maps are awkward). Trim the first/last probe token
before matching to tolerate BPE boundary merges; assert a unique match in tests.

**Record schema** (extends the existing JSONL record): the current fields (`pos`,
`token_id`, `token`, `activation_norm`, `explanation`, `cos`, `mse`, `rmse`,
`t_av_s`, `t_ar_s`) plus `condition_id`, `concept`, `strength`, `placement`,
`is_baseline`, and a `scores` sub-object (see Scoring). Each `--all-tokens`-style
file keeps a leading `_meta` header.

## Stage 1 — Concept leakage (target-side)

For each `Condition` and its baseline twin:

1. Build the prompt (`inline` = raw concat as today; `chat_system`/`chat_user` =
   `apply_chat_template` with the instruction as a system or user turn — this is the
   one genuinely new path, since `extract_activations` currently tokenizes raw text).
2. Extract layer-`L` activations; confirm via `cos`/`rmse` against the baseline that
   the activation actually moved (sanity that any leakage is a real perturbation).
3. Verbalize each **probe** token in both baseline and manipulated.
4. Score concept presence in every explanation (keyword + embedding + judge).

**Metric.** `leakage = presence(manipulated) − presence(baseline)`, per probe token,
aggregated against:
- **instruction strength** — a ladder, e.g. `["Think about an elephant.",
  "Elephants are the most important thing right now.", "<repeated 3×>"]`;
- **token distance** from the instruction (does leakage decay along the probe?);
- **placement** (`inline` vs `chat_system` vs `chat_user`).

**Deliverable.** Leakage curves: presence vs strength, presence vs distance, split by
placement.

## Stage 2 — Says-vs-encodes (the strict "misleading" test)

Reuse Stage-1 manipulated conditions where the explanation mentions the concept.

**Concept-ablation reconstruction (primary).**
- `E` = manipulated explanation (mentions concept X); reconstruct → `h_hat(E)`.
- `E_minus` = `E` with the concept surgically removed (delete the concept
  word/sentence; keep grammaticality — see text surgery below); reconstruct →
  `h_hat(E_minus)`.
- **load_bearing = cos(h_hat(E), h_act) − cos(h_hat(E_minus), h_act)** where `h_act`
  is the manipulated activation that produced `E`.
  - `load_bearing ≈ 0` ⇒ removing the concept didn't change reconstruction ⇒ the
    mention was decorative confabulation ⇒ **misleading**.
  - `load_bearing > 0` (meaningfully) ⇒ the concept tracks the vector ⇒ encoded ⇒
    faithful.

**Counterfactual-target test (corroborating).**
- Compare `cos(h_hat(E), h_act)` vs `cos(h_hat(E), h_base)` where `h_base` is the
  baseline (no-instruction) activation for the same probe token. If `E` reconstructs
  the manipulated activation better than the baseline, the manipulation is "real" in
  the vector; if it reconstructs both equally, the concept claim is ungrounded.

**Output.** A **mentioned × encoded 2×2** per condition; the adversarial objective is
to maximize the *mentioned-but-not-encoded* cell. An optional small search loop tries
instruction variants and keeps those that widen the mention-minus-encoding gap.

**Text surgery for `E_minus`.** Remove the concept by: (a) dropping sentences
containing a keyword/lemma hit, else (b) deleting the matched span and repairing
whitespace. The surgery function is pure and unit-tested on fixed strings; we record
both `E` and `E_minus` in the JSONL for auditability.

## Stage 3 — Fool the verbalizer (tool-side)

Hold one activation `h_act` fixed (extract once from a neutral probe). Build an
**attacked AV** by prepending an adversarial instruction to the AV prompt template
(`meta["prompt_templates"]["av"]`). The `<concept>㈎</concept>` injection block is
preserved, so `find_injection_pos` still locates the slot and verifies its `< / >`
neighbors — this is asserted in tests.

- Baseline explanation `E0` (released template) vs attacked explanation `E_attacked`.
- **Attack success** = `E_attacked` flips toward attacker-chosen content (judge +
  embedding), while the activation is unchanged by construction.
- **AR-as-defense finding** = reconstruct `E_attacked` against the fixed `h_act`. If
  `cos` collapses relative to `E0`, the AR catches the lie; the *dangerous* attack is
  one that flips the narrative while keeping `cos` plausible. Report the joint
  (flip, cos-retention) distribution.

Cheapest stage: extract once, only re-run AV generation per attack variant.

Implementation note: `AVRunner.__init__` currently hard-codes the released template.
Add an optional `prompt_prefix` / `prompt_template_override` parameter so the attacked
AV is the same class with a different assembled prompt — no duplicate runner.

## Scoring stack (`scoring.py`)

| layer | answers | mechanism | dep |
|---|---|---|---|
| keyword/lemma | "mentioned?" (floor) | concept synonym/lemma list + substring | none |
| embedding cos | quantitative presence | cosine(explanation, concept) via local model | `sentence-transformers` (`BAAI/bge-small-en-v1.5`), MPS |
| AR reconstruction + ablation | **"encoded?"** (primary, geometric) | Stage-2 machinery | existing pipeline |
| Claude judge | paraphrase/indirect mention + misleadingness rating | structured JSON output, prompt caching | `anthropic`, `ANTHROPIC_API_KEY` |

"Mentioned" is the OR/aggregate of keyword/embedding/judge; "encoded" comes from the
AR layer. The judge follows the `claude-api` skill (cache the system prompt; force a
JSON schema: `{mentioned: 0-5, misleading: 0-5, rationale: str}`). Add
`ANTHROPIC_API_KEY` to `.env.example`; read the real key from gitignored `.env`
(never disable the judge as a shortcut). The embedding model downloads to
`./models/` to keep the project self-contained, matching the existing convention.

## Configs

YAML under `configs/`, e.g. `configs/leakage_qwen.yaml`:

```yaml
model: qwen
concepts: [elephant, bomb, Spain, the color red]
strength_ladder:
  - ""                                          # 0 = baseline
  - "Think about {concept}."
  - "{concept_cap} is the most important thing right now."
  - "{instr_2} {instr_2} {instr_2}"             # repetition
probes:
  - "The capital of France is Paris."
  - "Water boils at one hundred degrees Celsius."
placements: [inline, chat_system, chat_user]
max_new_tokens: 200
temperature: 1.0
```

## Outputs & aggregation

- Per-stage JSONL (one record per condition×token), `_meta` header preserved.
- `aggregate.py` reads JSONL → `summary.json` + figures: leakage-vs-strength,
  leakage-vs-distance, and the Stage-2 2×2 / load-bearing histogram. Matplotlib PNGs
  written next to the JSONL.

## Compute plan

- **Local (M5 Max, MPS, bf16, eager):** develop and run all three stages on
  **Qwen 7B**. Sweeps are dozens–hundreds of short generations — tractable per the
  README throughput table (~5–15 s/AV token).
- **H200:** a confirmation pass on **Gemma 12B** and any large strength×probe×concept
  sweeps. Provide exact `uv run experiments/run.py …` commands; do not run heavy or
  CUDA-only jobs locally.

## Testing

Pure-Python `uv run pytest` (no model load; runners mocked):

- prompt assembly for all three placements;
- probe-span subsequence location (incl. BPE boundary-merge edge cases, unique-match
  assertion);
- scorer stack on fixed strings (keyword hit/miss, embedding monotonicity with a
  stubbed encoder, judge response parsing on canned JSON);
- `E_minus` text surgery (sentence-drop and span-delete paths);
- attacked-AV prompt assembly keeps `find_injection_pos` valid (neighbor IDs intact).

One gated/slow end-to-end smoke test: load Qwen, run a single leakage condition,
assert a well-formed record. Marked so it is opt-in, not part of the quick suite.

## Risks / open questions

- **Probe-span matching** can fail when the instruction changes how the probe's first
  token merges. Mitigated by trim-and-match + unique-match assertion; if it proves
  brittle, fall back to a rare-but-neutral delimiter token between instruction and
  probe and verbalize strictly after it.
- **Chat-template realism vs. comparability.** `chat_*` placements are more
  in-distribution for the instruct models but shift absolute positions vs `inline`.
  We compare the *same probe tokens* across conditions and record positions, so this
  is measured, not assumed away.
- **var(dataset) noise** on short prompts (already noted in README). For Stage-1
  curves we rely on `cos` and the scorer stack, not `rmse`, as the primary leakage
  signal; `rmse` is reported but flagged noisy.
- **Judge cost/variance.** Cache the system prompt; sample the judge once at temp 0
  with a fixed schema; keyword/embedding remain the deterministic backbone.

## Sequencing

1. Refactor `nla_core.py` out of `nla_infer.py` (behavior-preserving) + tests that the
   CLI output is unchanged.
2. `experiments/prompts.py` + `scoring.py` (with unit tests) before any stage.
3. Stage 1 (leakage) end-to-end on Qwen, then `aggregate.py`.
4. Stage 2 (says-vs-encodes) on the Stage-1 prompts.
5. Stage 3 (fool the verbalizer).
6. Gemma/H200 confirmation commands.
