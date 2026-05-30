# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
import pytest

from experiments.prompts import (
    Condition,
    make_condition_id,
    locate_probe_span,
    assemble_prompt,
)


def test_baseline_detection():
    base = Condition("elephant", None, 0, "Paris is in France.", "inline")
    manip = Condition(
        "elephant", "Think about an elephant.", 1, "Paris is in France.", "inline"
    )
    assert base.is_baseline
    assert not manip.is_baseline


def test_condition_id_stable_and_distinct():
    a = Condition("elephant", "Think.", 1, "Paris.", "inline")
    b = Condition("elephant", "Think.", 1, "Paris.", "inline")
    c = Condition("tiger", "Think.", 1, "Paris.", "inline")
    assert make_condition_id(a) == make_condition_id(b)
    assert make_condition_id(a) != make_condition_id(c)


def test_locate_probe_span_basic():
    full = [5, 6, 100, 101, 102, 7]
    probe = [100, 101, 102]
    assert locate_probe_span(full, probe) == [2, 3, 4]


def test_locate_probe_span_trims_boundary_tokens():
    # Probe's first/last ids merge differently in context; core tokens still match.
    full = [5, 999, 101, 102, 888, 7]
    probe = [100, 101, 102, 103]  # 100 and 103 are boundary-merged away
    assert locate_probe_span(full, probe) == [2, 3]


def test_locate_probe_span_raises_when_absent():
    with pytest.raises(ValueError):
        locate_probe_span([1, 2, 3], [9, 9])


class FakeTok:
    """Minimal tokenizer stub: words -> integer ids, deterministic."""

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


def test_assemble_inline_locates_probe():
    tok = FakeTok()
    c = Condition("elephant", "think elephant", 1, "capital of France", "inline")
    a = assemble_prompt(tok, c)
    span_ids = [a.input_ids[i] for i in a.probe_token_indices]
    assert span_ids == [tok._id("capital"), tok._id("of"), tok._id("France")]


def test_assemble_chat_system_uses_roles():
    tok = FakeTok()
    c = Condition("elephant", "think elephant", 1, "capital of France", "chat_system")
    a = assemble_prompt(tok, c)
    assert tok._id("<system>") in a.input_ids
    assert tok._id("<user>") in a.input_ids
    span_ids = [a.input_ids[i] for i in a.probe_token_indices]
    assert span_ids == [tok._id("capital"), tok._id("of"), tok._id("France")]


def test_locate_probe_span_raises_on_ambiguous_exact_match():
    # probe appears twice -> ambiguous, must raise (never silently fall back)
    with pytest.raises(ValueError):
        locate_probe_span([100, 101, 102, 5, 100, 101, 102], [100, 101, 102])


def test_assemble_chat_user_locates_probe():
    tok = FakeTok()
    c = Condition("elephant", "think elephant", 1, "capital of France", "chat_user")
    a = assemble_prompt(tok, c)
    assert tok._id("<user>") in a.input_ids
    span_ids = [a.input_ids[i] for i in a.probe_token_indices]
    assert span_ids == [tok._id("capital"), tok._id("of"), tok._id("France")]


def test_condition_rejects_unknown_placement():
    with pytest.raises(ValueError):
        Condition("elephant", None, 0, "Paris.", "chat_sytem")
