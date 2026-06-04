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
from experiments.prompts import _ids


@dataclass(frozen=True)
class ControlCondition:
    concept: str | None  # instructed concept (for scoring/labels); None = baseline
    instruction: str | None  # full instruction text; None = baseline
    arm: str  # "pad_before" | "pad_between"
    pad: int  # M (pad_before) or N (pad_between); 0 = none
    probe: str

    @property
    def is_baseline(self) -> bool:
        return self.instruction is None


@dataclass
class TokenSite:
    abs_pos: int
    dist_to_instruction: int | None
    segment: str  # "probe" | "filler"
    seg_index: int


@dataclass
class ControlPrompt:
    input_ids: list[int]
    sites: list[TokenSite]


def _locate_span(full: list[int], tok, text: str) -> list[int]:
    """Indices of `text`'s token span in `full`, trying the bare and the
    space-prefixed tokenization. Real tokenizers give a word a different id at
    the start of a turn vs. mid-text ('The'=785 standalone but ' The'=576 when
    it follows other text in the same turn), so a single bare match silently
    fails when the segment is not turn-initial. We require a unique exact match
    on one of the two variants — no lossy trimmed-core fallback, which would
    return a span shifted off the true first token."""
    for variant in (text, " " + text):
        ids = _ids(tok(variant))
        n = len(ids)
        if n == 0:
            continue
        matches = [i for i in range(len(full) - n + 1) if full[i : i + n] == ids]
        if len(matches) == 1:
            return list(range(matches[0], matches[0] + n))
    raise ValueError(
        f"could not uniquely locate {text!r} (tried bare and space-prefixed)"
    )


def build_control_prompt(
    tok, cond: ControlCondition, filler_token: str
) -> ControlPrompt:
    # Build the pad by space-joining the filler word `pad` times. String
    # repetition (filler_token * pad) would mash space-less fillers into one
    # token; a trailing .strip() would also change the first token's id. Joining
    # the stripped word with single spaces keeps every copy a separate token.
    fw = filler_token.strip()
    pad_str = " ".join([fw] * cond.pad)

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

    full = _ids(
        tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    )

    probe_span = _locate_span(full, tok, cond.probe)
    instr_end = None
    if cond.instruction is not None:
        instr_end = max(_locate_span(full, tok, cond.instruction))

    def dist(abs_pos):
        return (abs_pos - instr_end) if instr_end is not None else None

    p0 = probe_span[0]
    sites = [TokenSite(p0, dist(p0), "probe", 0)]

    if cond.arm == "pad_between" and cond.pad > 0:
        # The filler is exactly `pad` tokens immediately before probe[0] (the pad
        # is space-joined single words, one token each). Derive the first-filler
        # site structurally rather than by id-scan — robust to the in-context id
        # drift that the bare/space variants cause. Verify the count: a multi-
        # token filler (len(pad_str ids) != pad) means the filler word isn't one
        # token, which we refuse loudly rather than mislocate.
        pad_ids = _ids(tok(pad_str))
        if len(pad_ids) != cond.pad:
            raise ValueError(
                f"pad_between filler {filler_token!r} is not one token each: "
                f"{len(pad_ids)} tokens for pad={cond.pad}; pick a single-token filler"
            )
        ff = p0 - cond.pad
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
            conds.append(
                ControlCondition(concept, instruction, "pad_between", n, probe)
            )
    return conds


def run_controls(
    cfg: dict, dirs: dict, device, dtype, attn: str, out_path: Path
) -> None:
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
            f.write(
                json.dumps(
                    {
                        "_meta": {
                            "stage": "controls",
                            "model": cfg["model"],
                            "layer_L": layer_idx,
                            "n_conditions": len(conditions),
                            "n_samples": n_samples,
                            "filler_token": filler,
                        }
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for cond in conditions:
                try:
                    cp = build_control_prompt(target.tok, cond, filler)
                except ValueError as e:
                    skipped += 1
                    print(
                        f"[controls] skip {cond.concept}/{cond.arm}/pad{cond.pad}: {e}"
                    )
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
