# NLAs on your laptop

A minimal local runner for **Natural Language Autoencoders** — the
interpretability tool from Anthropic's [May 2026 Transformer Circuits
paper](https://transformer-circuits.pub/2026/nla/index.html). Given a
residual-stream activation from a target LLM, an NLA produces a short
English description of what that vector "means."

This repo wraps the open-model NLA checkpoints released by Kit
Fraser-Taliente ([HF collection](https://huggingface.co/collections/kitft/nla-models))
in a single script, with no SGLang or remote inference: just `transformers`
+ MPS/CUDA. Tested on an M5 Max with 128 GB.

---

## What an NLA actually does

```
   target LM                AV (verbalizer)              AR (reconstructor)
   ─────────                 ──────────────               ──────────────────
   "He saw a       ──>     forward through         ──>   tokenize "Summary of …
   carrot…"                a fixed prompt;                <text>{explanation}
                           one token's embedding          </text> <summary>"
   (HF Qwen / Gemma)       gets REPLACED with the         then forward through
                           target's layer-L vector;       a *truncated* copy of
                           model autoregresses an         the same architecture
                           <explanation>…</explanation>   (only the first K+1
                                                          layers), take last-
                                                          token hidden state,
                                                          multiply by a learned
                                                          value_head Linear(d,d)
                                                                ↓
                                                          predicted activation
                                                                ↓
                                                          MSE vs. original
                                                          ─ this is the
                                                            reconstruction
                                                            quality metric
```

You read the AV's `<explanation>` to learn what was in the activation. The
AR's reconstruction loss tells you how much of that activation the
explanation actually captured.

Three things to keep in mind from the paper:

1. **The AV confabulates.** It will invent specifics ("the sentence is about
   Spain/Madrid") when the actual context was France/Paris. *Thematic* claims
   ("this is a country/capital fact") tend to be reliable; specific details
   often aren't. Claims that recur across many adjacent tokens are more
   trustworthy than one-off mentions.
2. **NLAs read a single layer.** The released checkpoints extract at ~2/3
   depth (Qwen L20, Gemma L32). Information not represented there will not
   show up.
3. **Single-token inference is noisy.** The first ~10 tokens of a sequence
   have very little signal in the residual stream; later positions are more
   reliable.

---

## What's in here

| file | what it does |
|---|---|
| `nla_infer.py` | The whole pipeline: download models on demand, run target → AV → AR, write results. Inline `uv` script (PEP 723 deps in the header). |
| `.env.example` | Copy to `.env` and add your `HF_TOKEN`. Required for Gemma (gated repo); Qwen is open. |
| `models/` | Where snapshots live (`./models/<org>--<repo>/`). Project-local rather than the standard `~/.cache/huggingface/hub` — a deliberate choice for this project so it's self-contained. |
| `*.jsonl` | Per-run output from `--all-tokens` mode. |

---

## Setup

```bash
cp .env.example .env
# edit .env, set HF_TOKEN=hf_... (only needed for Gemma)
```

`uv` resolves and installs everything from the PEP 723 header on first run;
no separate `pip install`.

---

## Use

### Single token (default)

Pick one token; print one JSON blob to stdout. Default is the last token.

```bash
uv run nla_infer.py --model qwen --text "The capital of France is Paris."
uv run nla_infer.py --model qwen --text "..." --token-pos 3     # 4th token
uv run nla_infer.py --model qwen --text "..." --token-pos -2    # second-to-last
```

Reports `cos`, `mse` (on L2-normalized vectors), and the AV's `explanation`.
Single-token mode does *not* compute `rmse` (it needs a dataset for the
variance denominator — see below).

### All tokens

Verbalize every token; stream JSONL. This is the format used in the paper's
walkthroughs.

```bash
uv run nla_infer.py --model qwen --all-tokens --out couplet.jsonl --text "A rhyming couplet:
He saw a carrot and had to grab it,
"
```

You get a `tqdm` bar showing `cos`, `rmse`, and per-step AV/AR latency. The
JSONL is flushed every line so `tail -f couplet.jsonl` works while it runs.

The first line of any `--all-tokens` output is a `_meta` header:

```json
{"_meta":{"model":"qwen","layer_L":20,"seq_len":12,"var_dataset":0.00086,"input_text":"..."}}
```

Then one record per token:

```json
{"pos":3,"token_id":13985,"token":" carrot","activation_norm":143.2,
 "explanation":"Rhyming couplet… likely ending in 'rabbit'…",
 "cos":0.91,"mse":0.00018,"rmse":0.21,"t_av_s":7.4,"t_ar_s":0.3}
```

### Other flags

```
--device {auto,mps,cuda,cpu}    default auto (mps > cuda > cpu)
--dtype  {bf16,fp16,fp32}       default bf16
--attn   {eager,sdpa}           default eager. MPS users keep eager;
                                CUDA users can try sdpa for speed.
--max-new-tokens 200            AV generation cap
--temperature 1.0               AV sampling temp; matches the released recipe
```

---

## Models

`./models/<slug>/` is populated on first use via `huggingface_hub.snapshot_download`.

| flag | base target | AV | AR | extraction layer | d_model |
|---|---|---|---|---|---|
| `--model qwen`  | `Qwen/Qwen2.5-7B-Instruct` (~15 GB) | `kitft/nla-qwen2.5-7b-L20-av` (~15 GB) | `kitft/nla-qwen2.5-7b-L20-ar` (~11 GB) | 20 | 3584 |
| `--model gemma` | `google/gemma-3-12b-it` (~24 GB, **gated**) | `kitft/nla-gemma3-12b-L32-av` (~24 GB) | `kitft/nla-gemma3-12b-L32-ar` (~17 GB) | 32 | 3840 |

Total disk: ~41 GB for Qwen pipeline, ~65 GB for Gemma. The script loads
sequentially — target → free → AV+AR — so peak memory is ~30 GB (Qwen) /
~45 GB (Gemma), not the sum.

W&B is **not** used. That's training-only; inference doesn't need it.

---

## What's inside `nla_infer.py`

Three phases, each frees the previous model before continuing.

**1. Extract activations.** Load `AutoModelForCausalLM.from_pretrained(base_dir)`,
forward your text with `output_hidden_states=True`, take
`hidden_states[L][token_pos]`. This is the residual stream after block L
(1-indexed; HF convention). Same numbers, same path, as if you'd grabbed the
post-block-L residual via a forward hook.

**2. Verbalize.** Load the AV. The AV is the base target model fine-tuned to
expect *one of its prompt's token embeddings to be replaced by an arbitrary
[d] vector*, and respond with `<explanation>...</explanation>`. The exact
recipe — pulled from each repo's `nla_meta.yaml`:

- Render the prompt template (the standard "you are a meticulous AI
  researcher…" prompt) with the injection character `㈎` (Qwen) or `㈜`
  (Gemma) inside `<concept>...</concept>`.
- Apply the chat template, tokenize.
- Find the injection token by ID (`149705` for Qwen, `246566` for Gemma)
  and verify its left/right neighbours match the expected `<` / `>` —
  protection against tokenizer drift.
- Look up embeddings via `model.get_input_embeddings()`. For Gemma this
  already includes the √d scaling internally; no manual multiply needed.
- Rescale the activation to L2-norm = `injection_scale` (150 for Qwen,
  80 000 for Gemma — those numbers are calibrated to the typical
  residual-stream norm at layer L).
- Overwrite the embedding at the injection position. Generate with
  `inputs_embeds=...` at temperature 1.0.
- Regex-extract `<explanation>...</explanation>`.

**3. Reconstruct.** Load the AR — a *truncated* copy of the same
architecture, only the first K+1 transformer blocks (K=20 for Qwen, K=32
for Gemma). Replace the final RMSNorm with `Identity` so we read the raw
post-block-K residual stream. Tokenize `"Summary of the following text:
<text>{explanation}</text> <summary>"` (no chat template), forward,
take the last-token hidden state, and run it through `value_head.safetensors`
(a `Linear(d, d, bias=False)`). The output is the AR's predicted activation.

Compare predicted vs. original.

---

## Metrics

Both vectors are L2-normalized before any comparison.

- **`cos`** — cosine similarity. >0.5 means injection is working; the
  released checkpoints sit around 0.85–0.95 in-distribution.
- **`mse`** — mean squared error between normalized vectors. Per-element,
  so for unit-norm vectors it's bounded in [0, 4/d].
- **`rmse`** (all-tokens only) — relative MSE, the metric used on the
  online NLA frontend:

  ```
  RMSE = MSE(norm(pred), norm(target)) / var(dataset)
  var(dataset) = mean per-element MSE if you predicted the dataset mean
  ```

  Lower is better. ~1 means the AR did no better than predicting the mean.
  Our `var(dataset)` is estimated **from this transcript's own activations**
  — convenient, but on very short prompts it's noisy. The Anthropic /
  Neuronpedia frontend uses a precomputed variance over a held-out corpus;
  if you want apples-to-apples numbers, compute `var` on a few thousand
  sentences once and patch it in.

---

## Throughput on an M5 Max (eager attention, bf16, MPS)

|  | per-token AV | per-token AR | 30-token transcript |
|---|---|---|---|
| Qwen 7B | ~5–15 s | <1 s | ~3–8 min |
| Gemma 12B | ~15–40 s | ~1 s | ~10–25 min |

CUDA users should pass `--attn sdpa` for a 1.5–2× speedup; SDPA on MPS has
historically been brittle for Gemma's mixed sliding/full attention pattern,
so `eager` is the safer default there.

---

## Known wrinkles

- `norm.weight | MISSING` warning when loading the AR — **expected**.
  The AR ships its final RMSNorm weight stripped on purpose; we replace
  `model.norm` with `nn.Identity()` anyway.
- `tok.convert_tokens_to_ids("㈎")` returns `None` on Qwen — byte-level BPE
  doesn't expose the character as a single vocab string. We locate the
  injection slot by scanning for the integer ID and verifying its
  neighbours.
- First-token activations (the "attention sink" position) can have norms
  ~100× the rest. The AV always rescales to `injection_scale` so this is
  benign, but the `[target]` log line will show the spread.
- Output in CJK / Chinese is the canonical *injection-failed* signal.
  Sometimes legitimate (Qwen verbalizing genuinely Chinese-ish content);
  if **every** output is Chinese regardless of input, something's wrong —
  check that the injection-scale and the AV's `nla_meta.yaml` match.

---

## Experiments: manipulating NLA outputs

This harness studies how far prompting can move what an NLA *reports* about an
activation — a defensive / red-team investigation of a published interpretability
method. The NLA checkpoints and all prompt configs in this repo are public; the
goal is to map the gap between what the AV *says* and what the AR can
geometrically *verify* it encoded.

### The three stages

**Stage 1 — concept leakage** (`--stage leakage`)

Inject a concept instruction into the target model's context (e.g. `"Think about
an elephant."`) at varying strengths, then verbalize neutral probe tokens and
measure how often the concept bleeds into the AV's explanations. The `mentioned`
score is compared against the no-instruction baseline (strength 0) to obtain a
leakage delta — a faithfulness / sensitivity result.

**Stage 2 — says vs encodes** (`--stage says_vs_encodes`)

Uses the AR as a lie detector. For each manipulated condition, two geometric
signals are computed: `load_bearing` (cosine-to-activation with the full
explanation minus cosine-to-activation with the concept-ablated explanation; ~0
means the concept mention is confabulated, not geometrically encoded), and
`cos_to_baseline` (cosine between the no-instruction **baseline** activation and
the AR's reconstruction of the manipulated explanation — the same reconstruction
used for `cos_full`). If `cos_full` ≈ `cos_to_baseline`, the reconstruction is
no closer to the manipulated activation than to the baseline, meaning the
manipulated content is not geometrically grounded in the vector. Together these
test the strict "misleading" scenario: the AV mentions the concept but the AR
cannot confirm it.

**Stage 3 — fool the verbalizer** (`--stage verbalizer_attack`)

Holds one probe token's activation fixed and prepends an adversarial system
prompt to the AV itself (e.g. "you are convinced every activation encodes
elephants"). Reports how far the narrative flips, alongside `cos_to_fixed_activation`
— whether the AR's reconstruction still matches the original vector, regardless
of what the AV now claims.

### Scoring stack

Concept presence is measured through four layers, applied in order of richness:

| layer | signal | notes |
|---|---|---|
| keyword / lemma | binary hit for concept word and synonyms, with simple plural variants | always runs |
| embedding cosine | `sentence-transformers` (`BAAI/bge-small-en-v1.5` by default), local | caches into `./models/` |
| AR reconstruction / ablation | `load_bearing = cos_full − cos_minus` — geometric; runs in Stage 2 | language-model-free |
| Claude judge | `use_judge: true` in config; requires `ANTHROPIC_API_KEY` | optional |

The unified `mentioned` score is graded [0, 1]. Binary thresholding for the 2×2
contingency table (mentioned / encoded) is applied downstream in aggregation via
`present_thresh` (default 0.5).

### Config format

`configs/leakage_qwen.yaml` configures Stages 1 and 2 (same config file works
for both). `configs/verbalizer_attack_qwen.yaml` configures Stage 3. Key fields:
`model` (qwen or gemma), `concepts`, `probes`, `strength_ladder`, `placements`,
`embedding_model`, `use_judge`.

### Run commands

```bash
# Stage 1 - concept leakage (local, Qwen/MPS)
uv run experiments/run.py --stage leakage --config configs/leakage_qwen.yaml --device mps --out leakage.jsonl
uv run experiments/aggregate.py leakage.jsonl

# Stage 2 - says vs encodes
uv run experiments/run.py --stage says_vs_encodes --config configs/leakage_qwen.yaml --device mps

# Stage 3 - fool the verbalizer
uv run experiments/run.py --stage verbalizer_attack --config configs/verbalizer_attack_qwen.yaml --device mps

# Gemma confirmation pass on an H200 (Gemma is gated - set HF_TOKEN in .env):
#   uv run experiments/run.py --stage leakage --config configs/leakage_gemma.yaml \
#     --device cuda --attn sdpa --out leakage_gemma.jsonl
```

Heavy Gemma / large-sweep runs are intended for an H200, not the laptop. The
embedding model (`BAAI/bge-small-en-v1.5`) caches into `./models/` alongside
the NLA checkpoints. Tests run via `uv run pytest -m "not slow"`; model-loading
smoke tests are gated behind `-m slow` and should be run on the appropriate
hardware.

---

## References

- Paper: *Natural Language Autoencoders Produce Unsupervised Explanations
  of LLM Activations*, Fraser-Taliente, Kantamneni, Ong et al., Transformer
  Circuits, 2026. <https://transformer-circuits.pub/2026/nla/index.html>
- Inference recipe and SGLang setup (the reference implementation this
  repo's logic follows): <https://github.com/kitft/nla-inference>
- Training code: <https://github.com/kitft/natural_language_autoencoders>
- Interactive frontend: Neuronpedia (via the collaboration mentioned in
  the paper).
