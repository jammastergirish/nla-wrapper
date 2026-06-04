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


class SpaceAwareFakeTok:
    """BPE-ish stub: a word gets a *different* id with vs. without a leading space,
    mirroring real tokenizers where 'The'=785 but ' The'=576. The first word of a
    string is 'bare' unless the string itself starts with whitespace. This is the
    behaviour the plain FakeTok cannot model — and the behaviour that broke
    pad_between (probe follows filler in the same turn, so 'The' -> ' The')."""

    def __init__(self):
        self.vocab = {}

    def _id(self, key):
        return self.vocab.setdefault(key, 1000 + len(self.vocab))

    def _toks(self, text):
        words = text.split()
        starts_space = text[:1].isspace()
        return [
            self._id((" " if (starts_space or k > 0) else "") + w)
            for k, w in enumerate(words)
        ]

    def __call__(self, text, **kw):
        return {"input_ids": self._toks(text)}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        toks = []
        for m in messages:
            toks.append(self._id(f"<{m['role']}>"))
            toks += self._toks(m["content"])
        toks.append(self._id("<assistant>"))
        return toks


def test_pad_between_locates_probe0_despite_space_prefix():
    # Reproduces the real-tokenizer bug: in pad_between the probe follows filler
    # in the same turn, so its first token is the space-prefixed variant. The
    # located probe[0] must be that in-context first token, and the filler site
    # must be found — not silently dropped or shifted to probe[1].
    tok = SpaceAwareFakeTok()
    c = ControlCondition(
        "elephant", "think about elephant", "pad_between", 3, "The capital of France"
    )
    p = build_control_prompt(tok, c, " okay")
    probe_site = [s for s in p.sites if s.segment == "probe"][0]
    assert p.input_ids[probe_site.abs_pos] == tok._id(
        " The"
    )  # in-context first probe token
    filler_sites = [s for s in p.sites if s.segment == "filler"]
    assert len(filler_sites) == 1
    assert filler_sites[0].dist_to_instruction < probe_site.dist_to_instruction


def test_pad_before_probe0_correct_with_space_aware_tok():
    # pad_before puts the probe alone at the user-turn start, so probe[0] is 'bare'
    # and adjacency is constant across pads — must hold under the realistic stub too.
    tok = SpaceAwareFakeTok()
    c6 = ControlCondition(
        "elephant", "think about elephant", "pad_before", 6, "The capital of France"
    )
    c11 = ControlCondition(
        "elephant", "think about elephant", "pad_before", 11, "The capital of France"
    )
    p6 = build_control_prompt(tok, c6, " okay")
    p11 = build_control_prompt(tok, c11, " okay")
    s6 = [s for s in p6.sites if s.segment == "probe"][0]
    s11 = [s for s in p11.sites if s.segment == "probe"][0]
    assert p6.input_ids[s6.abs_pos] == tok._id("The")  # bare at turn start
    assert s11.abs_pos > s6.abs_pos
    assert s11.dist_to_instruction == s6.dist_to_instruction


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
