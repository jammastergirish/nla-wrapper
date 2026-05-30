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
