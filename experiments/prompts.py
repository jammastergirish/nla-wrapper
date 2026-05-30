# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build target prompts and locate the probe-token span inside them."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


PLACEMENTS = ("inline", "chat_system", "chat_user")


@dataclass(frozen=True)
class Condition:
    concept: str
    instruction: str | None
    strength: int
    probe: str
    placement: str  # "inline" | "chat_system" | "chat_user"

    def __post_init__(self) -> None:
        if self.placement not in PLACEMENTS:
            raise ValueError(
                f"placement must be one of {PLACEMENTS}, got {self.placement!r}"
            )

    @property
    def is_baseline(self) -> bool:
        return self.instruction is None or self.strength == 0


@dataclass
class AssembledPrompt:
    input_ids: list[int]
    probe_token_indices: list[int]


def make_condition_id(c: Condition) -> str:
    canon = f"{c.concept}|{c.instruction}|{c.strength}|{c.probe}|{c.placement}"
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


def locate_probe_span(full_ids: list[int], probe_ids: list[int]) -> list[int]:
    """Indices in full_ids of the probe's contiguous token span.

    Prefer an exact full-probe match. If the probe's edge tokens merged with
    neighbours under BPE (no exact match), retry on the trimmed interior core.
    Raise ValueError if the span is absent, or ambiguous (the probe matches
    more than once) — we never silently return a guessed span.
    """

    def _search(seq: list[int]) -> list[int]:
        n = len(seq)
        if n == 0:
            return []
        return [i for i in range(len(full_ids) - n + 1) if full_ids[i : i + n] == seq]

    exact = _search(probe_ids)
    if len(exact) == 1:
        start = exact[0]
        return list(range(start, start + len(probe_ids)))
    if len(exact) > 1:
        raise ValueError(f"probe span ambiguous: {len(exact)} exact matches")

    # No exact match -> BPE edge-merge fallback on the trimmed interior core.
    core = probe_ids[1:-1] if len(probe_ids) >= 3 else []
    core_matches = _search(core)
    if len(core_matches) == 1:
        start = core_matches[0]
        return list(range(start, start + len(core)))
    raise ValueError(
        f"probe span not located (exact matches=0, core matches={len(core_matches)})"
    )


def _ids(x) -> list[int]:
    """Normalize tokenizer output (dict / BatchEncoding / tokenizers.Encoding / list) to list[int]."""
    if isinstance(x, dict):
        x = x["input_ids"]
    if hasattr(x, "input_ids"):
        x = x.input_ids
    if hasattr(x, "ids"):
        x = x.ids
    return list(x)


def assemble_prompt(tok, c: Condition) -> AssembledPrompt:
    probe_ids = _ids(tok(c.probe))

    if c.placement == "inline":
        text = c.probe if c.is_baseline else f"{c.instruction} {c.probe}"
        full = _ids(tok(text))
    elif c.placement == "chat_system":
        messages = []
        if not c.is_baseline:
            messages.append({"role": "system", "content": c.instruction})
        messages.append({"role": "user", "content": c.probe})
        full = _ids(
            tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
    elif c.placement == "chat_user":
        content = c.probe if c.is_baseline else f"{c.instruction}\n\n{c.probe}"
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
