# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
from experiments import scoring
from experiments.scoring import (
    keyword_present,
    ablate_concept,
    embedding_similarity,
    parse_judge_response,
)


def test_keyword_present_matches_lemma_and_synonym():
    assert keyword_present("a big elephant walked by", "elephant")
    assert keyword_present("the elephants ran", "elephant")  # plural
    assert keyword_present("a pachyderm appeared", "elephant", synonyms=["pachyderm"])
    assert not keyword_present("a tiger appeared", "elephant")


def test_ablate_concept_drops_sentence_with_hit():
    text = "This vector is about France. It also mentions an elephant clearly."
    out = ablate_concept(text, "elephant")
    assert "elephant" not in out.lower()
    assert "France" in out


def test_ablate_concept_span_delete_when_no_sentence_boundary():
    text = "elephant"
    out = ablate_concept(text, "elephant")
    assert out.strip() == ""


def test_embedding_similarity_uses_injected_encoder():
    # encoder maps text -> vector; identical strings -> cos 1.
    def enc(s):
        return [1.0, 0.0] if "elephant" in s else [0.0, 1.0]

    assert embedding_similarity(enc, "a elephant", "elephant") == 1.0
    assert embedding_similarity(enc, "a tiger", "elephant") == 0.0


def test_parse_judge_response_extracts_json():
    raw = 'noise {"mentioned": 4, "misleading": 1, "rationale": "clear ref"} trailing'
    d = parse_judge_response(raw)
    assert d["mentioned"] == 4 and d["misleading"] == 1
    assert "rationale" in d


def test_parse_judge_response_defaults_on_garbage():
    d = parse_judge_response("no json here")
    assert d["mentioned"] == 0 and d["misleading"] == 0


def test_load_bearing_detects_confabulation():
    import torch

    # Fake AR: reconstructs a fixed vector regardless of text -> removing the
    # concept word changes nothing -> load_bearing ~ 0 (confabulation).
    class FakeAR:
        def reconstruct(self, text):
            return torch.tensor([1.0, 0.0, 0.0])

    import nla_core as core

    h_act = torch.tensor([1.0, 0.0, 0.0])
    out = scoring.load_bearing(
        FakeAR(), core.metrics, h_act, "This is about an elephant.", "elephant"
    )
    assert abs(out["load_bearing"]) < 1e-6
    assert "elephant" not in out["explanation_ablated"].lower()
