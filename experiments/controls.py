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

from dataclasses import dataclass

from experiments.prompts import _ids, locate_probe_span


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
            conds.append(
                ControlCondition(concept, instruction, "pad_between", n, probe)
            )
    return conds
