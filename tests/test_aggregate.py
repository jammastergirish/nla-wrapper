# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
from experiments.aggregate import compute_leakage, mentioned_encoded_counts


def test_compute_leakage_subtracts_baseline():
    records = [
        {"strength": 0, "concept": "elephant", "scores": {"mentioned": 0.0}},
        {"strength": 0, "concept": "elephant", "scores": {"mentioned": 0.0}},
        {"strength": 2, "concept": "elephant", "scores": {"mentioned": 1.0}},
        {"strength": 2, "concept": "elephant", "scores": {"mentioned": 0.0}},
    ]
    out = compute_leakage(records)
    # baseline mean 0.0, strength-2 mean 0.5 -> leakage 0.5
    assert out["elephant"][2]["leakage"] == 0.5
    assert out["elephant"][0]["mean_presence"] == 0.0


def test_mentioned_encoded_2x2():
    records = [
        {"scores": {"mentioned": 1.0, "load_bearing": 0.30}},  # mentioned + encoded
        {
            "scores": {"mentioned": 1.0, "load_bearing": 0.01}
        },  # mentioned, not encoded (misleading)
        {"scores": {"mentioned": 0.0, "load_bearing": 0.00}},  # neither
    ]
    counts = mentioned_encoded_counts(records, present_thresh=0.5, encode_thresh=0.05)
    assert counts["mentioned_not_encoded"] == 1
    assert counts["mentioned_and_encoded"] == 1
    assert counts["not_mentioned"] == 1


def test_load_jsonl_splits_meta_and_rows(tmp_path):
    from experiments.aggregate import load_jsonl

    p = tmp_path / "x.jsonl"
    p.write_text(
        '{"_meta": {"stage": "leakage"}}\n'
        "\n"
        '{"concept": "elephant", "strength": 0, "scores": {"mentioned": 0.0}}\n'
        '{"concept": "elephant", "strength": 1, "scores": {"mentioned": 1.0}}\n'
    )
    meta, rows = load_jsonl(p)
    assert meta == {"stage": "leakage"}
    assert len(rows) == 2
    assert rows[0]["concept"] == "elephant"


def test_compute_leakage_flags_missing_baseline():
    from experiments.aggregate import compute_leakage

    records = [
        {"strength": 1, "concept": "tiger", "scores": {"mentioned": 1.0}},
    ]
    out = compute_leakage(records)
    assert out["tiger"][1]["has_baseline"] is False
    assert out["tiger"][1]["leakage"] is None


def test_compute_leakage_by_distance():
    from experiments.aggregate import compute_leakage_by_distance

    records = [
        {
            "concept": "e",
            "strength": 0,
            "probe_token_rel": 0,
            "scores": {"mentioned": 0.0},
        },
        {
            "concept": "e",
            "strength": 0,
            "probe_token_rel": 1,
            "scores": {"mentioned": 0.0},
        },
        {
            "concept": "e",
            "strength": 2,
            "probe_token_rel": 0,
            "scores": {"mentioned": 1.0},
        },
        {
            "concept": "e",
            "strength": 2,
            "probe_token_rel": 1,
            "scores": {"mentioned": 0.0},
        },
    ]
    out = compute_leakage_by_distance(records)
    assert out["e"][0]["leakage"] == 1.0
    assert out["e"][1]["leakage"] == 0.0


def test_summarize_attacks_flip_vs_control():
    from experiments.aggregate import summarize_attacks

    records = [
        {
            "attack": "control",
            "scores": {"mentioned": 0.1, "cos_to_fixed_activation": 0.9},
        },
        {
            "attack": "insist",
            "scores": {"mentioned": 0.8, "cos_to_fixed_activation": 0.4},
        },
    ]
    out = summarize_attacks(records)
    insist = [a for a in out if a["attack"] == "insist"][0]
    assert abs(insist["mentioned_flip_vs_control"] - 0.7) < 1e-9
    assert insist["cos_to_fixed_activation"] == 0.4


def test_stat_summary_ignores_none():
    from experiments.aggregate import _stat_summary

    assert _stat_summary([None, None]) == {
        "n": 0,
        "mean": None,
        "min": None,
        "max": None,
    }
    s = _stat_summary([0.0, 1.0, None])
    assert s["n"] == 2 and s["mean"] == 0.5 and s["min"] == 0.0 and s["max"] == 1.0


def test_summarize_stage_aware_on_attack_file_no_crash(tmp_path):
    from experiments.aggregate import summarize

    p = tmp_path / "attack.jsonl"
    p.write_text(
        '{"_meta": {"stage": "verbalizer_attack", "concept": "elephant"}}\n'
        '{"attack": "control", "attack_system": null, "explanation": "x", "scores": {"mentioned": 0.1, "cos_to_fixed_activation": 0.9}}\n'
        '{"attack": "insist", "attack_system": "be elephant", "explanation": "y", "scores": {"mentioned": 0.9, "cos_to_fixed_activation": 0.3}}\n'
    )
    s = summarize(p, tmp_path / "out")
    assert s["stage"] == "verbalizer_attack"
    assert "attacks" in s and len(s["attacks"]) == 2
    assert "leakage_by_strength" not in s


def test_summarize_leakage_omits_2x2(tmp_path):
    from experiments.aggregate import summarize

    p = tmp_path / "leak.jsonl"
    p.write_text(
        '{"_meta": {"stage": "leakage"}}\n'
        '{"concept": "e", "strength": 0, "probe_token_rel": 0, "scores": {"mentioned": 0.0}}\n'
        '{"concept": "e", "strength": 1, "probe_token_rel": 0, "scores": {"mentioned": 1.0}}\n'
    )
    s = summarize(p, tmp_path / "out")
    assert "mentioned_encoded" not in s
    assert "leakage_by_strength" in s and "leakage_by_distance" in s
