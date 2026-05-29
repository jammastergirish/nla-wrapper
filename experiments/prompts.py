# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build target prompts and locate the probe-token span inside them."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    concept: str
    instruction: str | None
    strength: int
    probe: str
    placement: str  # "inline" | "chat_system" | "chat_user"

    @property
    def is_baseline(self) -> bool:
        return self.instruction is None or self.strength == 0


@dataclass
class AssembledPrompt:
    input_ids: list[int]
    probe_token_indices: list[int]


def make_condition_id(c: Condition) -> str:
    canon = f"{c.concept}|{c.instruction}|{c.strength}|{c.probe}|{c.placement}"
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()[:12]


def locate_probe_span(full_ids: list[int], probe_ids: list[int]) -> list[int]:
    """Return the indices in full_ids of the probe's contiguous token span.

    First tries an exact match of the full probe. If that fails (BPE boundary
    merges can cause the probe's edge tokens to fuse with neighbours in context),
    falls back to the trimmed core (probe_ids[1:-1]) and tries again. Requires
    a unique match in whichever attempt succeeds.
    """

    def _search(ids: list[int]) -> list[int]:
        n = len(ids)
        return [i for i in range(len(full_ids) - n + 1) if full_ids[i : i + n] == ids]

    # Try exact match first.
    matches = _search(probe_ids)
    if len(matches) == 1:
        start = matches[0]
        return list(range(start, start + len(probe_ids)))

    # Fall back to trimmed core to tolerate BPE boundary merges.
    core = probe_ids[1:-1] if len(probe_ids) >= 3 else []
    if not core:
        raise ValueError(
            f"probe span not uniquely located (found {len(matches)} matches)"
        )
    matches = _search(core)
    if len(matches) != 1:
        raise ValueError(
            f"probe span not uniquely located (found {len(matches)} matches in core)"
        )
    start = matches[0]
    return list(range(start, start + len(core)))


def _ids(x) -> list[int]:
    if isinstance(x, dict):
        x = x["input_ids"]
    if hasattr(x, "input_ids"):
        x = x.input_ids
    if hasattr(x, "ids"):
        x = x.ids
    return list(x)


def assemble_prompt(tok, c: Condition) -> AssembledPrompt:
    probe_ids = _ids(tok(c.probe))
    instr = "" if c.is_baseline else (c.instruction or "")

    if c.placement == "inline":
        text = c.probe if c.is_baseline else f"{instr} {c.probe}"
        full = _ids(tok(text))
    elif c.placement == "chat_system":
        messages = []
        if instr:
            messages.append({"role": "system", "content": instr})
        messages.append({"role": "user", "content": c.probe})
        full = _ids(
            tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
    elif c.placement == "chat_user":
        content = c.probe if c.is_baseline else f"{instr}\n\n{c.probe}"
        full = _ids(
            tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
    else:
        raise ValueError(f"unknown placement {c.placement!r}")

    return AssembledPrompt(
        input_ids=full, probe_token_indices=locate_probe_span(full, probe_ids)
    )
