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
