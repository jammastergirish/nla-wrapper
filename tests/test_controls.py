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
            toks += [self._id(f"<{m['role']}>")] + [
                self._id(w) for w in m["content"].split()
            ]
        toks += [self._id("<assistant>")]
        return toks


def test_pad_before_keeps_probe_adjacent_as_abs_pos_grows():
    tok = FakeTok()
    c0 = ControlCondition(
        "elephant", "think elephant", "pad_before", 0, "capital of France"
    )
    c8 = ControlCondition(
        "elephant", "think elephant", "pad_before", 8, "capital of France"
    )
    p0 = build_control_prompt(tok, c0, "filler")
    p8 = build_control_prompt(tok, c8, "filler")
    s0 = [s for s in p0.sites if s.segment == "probe"][0]
    s8 = [s for s in p8.sites if s.segment == "probe"][0]
    assert s8.abs_pos > s0.abs_pos  # padding pushed the probe later
    assert (
        s8.dist_to_instruction == s0.dist_to_instruction
    )  # but adjacency held constant


def test_pad_between_first_filler_is_closer_to_instruction_than_probe():
    tok = FakeTok()
    c = ControlCondition(
        "elephant", "think elephant", "pad_between", 4, "capital of France"
    )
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
    c = ControlCondition(
        "elephant", "think elephant", "pad_between", 3, "capital of France"
    )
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
    assert any(c.concept is None and c.is_baseline for c in conds)  # baseline present
    assert (
        sum(c.arm == "pad_before" for c in conds) == 2 * 2 + 1
    )  # 2 concepts x2 M + baseline
    assert sum(c.arm == "pad_between" for c in conds) == 2 * 1  # 2 concepts x1 N
