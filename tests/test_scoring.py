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


def test_ablate_concept_replaces_mention_keeps_context():
    text = "This vector is about France. It also mentions an elephant clearly."
    out = ablate_concept(text, "elephant")
    assert "elephant" not in out.lower()
    assert "France" in out  # surrounding context is preserved, not dropped


def test_ablate_concept_single_word_becomes_placeholder():
    # The bug we fixed: a one-word, entirely-on-concept explanation used to
    # ablate to "" (and inflate load_bearing). Now it becomes a placeholder.
    out = ablate_concept("elephant", "elephant")
    assert out == "something"
    assert "elephant" not in out.lower()


def test_ablate_concept_does_not_empty_short_on_concept_text():
    out = ablate_concept(
        "an animal, likely elephant", "elephant", synonyms=["pachyderm"]
    )
    assert out  # non-empty: the over-deletion bug is gone
    assert "elephant" not in out.lower()
    assert "animal" in out  # non-concept content survives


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


def test_score_concepts_one_key_per_bank_concept():
    from experiments.scoring import score_concepts

    bank = {"elephant": ["pachyderm"], "tiger": [], "weather": ["rain"]}
    s = score_concepts("a big pachyderm appeared", bank)
    assert s == {"kw_elephant": 1.0, "kw_tiger": 0.0, "kw_weather": 0.0}
    s2 = score_concepts("the weather is rain today", bank)
    assert s2["kw_weather"] == 1.0 and s2["kw_elephant"] == 0.0
