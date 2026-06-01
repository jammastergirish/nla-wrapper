# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
import json

from experiments.stats import (
    rate_ci,
    leakage_ci,
    confirm_leakage,
    rate_by_distance,
    leakage_by_distance,
)


def test_rate_ci_point_and_contains():
    hits = [1.0] * 5 + [0.0] * 11  # 5/16
    r = rate_ci(hits, seed=1)
    assert abs(r["rate"] - 5 / 16) < 1e-9
    assert r["lo"] <= r["rate"] <= r["hi"]
    assert r["n"] == 16


def test_rate_ci_all_zero_is_degenerate():
    r = rate_ci([0.0] * 12, seed=1)
    assert r["rate"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0


def test_rate_ci_is_deterministic_under_seed():
    assert rate_ci([1.0, 0.0, 1.0, 0.0], seed=7) == rate_ci(
        [1.0, 0.0, 1.0, 0.0], seed=7
    )


def test_leakage_ci_detects_real_effect():
    out = leakage_ci([1.0] * 8 + [0.0] * 8, [0.0] * 16, seed=1)  # 0.5 vs 0
    assert out["leakage"] == 0.5
    assert out["lo"] > 0  # CI excludes 0 -> a real spike


def test_leakage_ci_spans_zero_when_equal():
    out = leakage_ci([1.0, 0.0] * 8, [1.0, 0.0] * 8, seed=1)
    assert out["lo"] <= 0 <= out["hi"]


def test_leakage_ci_empty_baseline_is_not_confirmable():
    # instructed hits but no baseline samples -> a missing null must never read
    # as a confirmed positive (lo must not exceed 0).
    out = leakage_ci([1.0] * 8, [], seed=1)
    assert out["lo"] <= 0


def test_confirm_leakage_unconfirmed_when_no_baseline():
    recs = [
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0}}
        for _ in range(16)
    ]  # all-hits manipulated, but NO strength-0 baseline
    out = confirm_leakage(recs, probe_index=0, seed=1)
    assert out["baseline_n"] == 0
    assert out["confirmed"] is False


def test_confirm_leakage_flags_real_spike():
    recs = [
        {"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}}
        for _ in range(16)
    ]
    recs += [
        {
            "strength": 1,
            "probe_token_rel": 0,
            "scores": {"keyword": 1.0 if i < 8 else 0.0},
        }
        for i in range(16)
    ]
    out = confirm_leakage(recs, probe_index=0, seed=1)
    assert out["confirmed"] is True
    assert out["per_strength"][1]["lo"] > 0


def test_confirm_leakage_not_confirmed_on_single_blip():
    recs = [
        {"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}}
        for _ in range(16)
    ]
    recs += [
        {
            "strength": 1,
            "probe_token_rel": 0,
            "scores": {"keyword": 1.0 if i == 0 else 0.0},
        }
        for i in range(16)
    ]  # 1/16, the noisy pilot case
    out = confirm_leakage(recs, probe_index=0, seed=1)
    assert out["confirmed"] is False


def test_rate_by_distance_groups_by_strength_and_rel():
    recs = [
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0}},
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 0.0}},
        {"strength": 1, "probe_token_rel": 1, "scores": {"keyword": 0.0}},
    ]
    out = rate_by_distance(recs, seed=1)
    assert abs(out[1][0]["rate"] - 0.5) < 1e-9
    assert out[1][1]["rate"] == 0.0


def test_leakage_by_distance_subtracts_baseline_per_rel():
    recs = [
        {"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}}
        for _ in range(8)
    ]
    recs += [
        {"strength": 1, "probe_token_rel": 0, "scores": {"keyword": 1.0}}
        for _ in range(8)
    ]
    out = leakage_by_distance(recs, seed=1)
    assert out[1][0]["leakage"] == 1.0


def test_summarize_confirmation_writes_and_flags(tmp_path):
    from experiments.stats import summarize_confirmation

    p = tmp_path / "leak.jsonl"
    lines = ['{"_meta": {"stage": "leakage", "n_samples": 16}}']
    lines += [
        json.dumps({"strength": 0, "probe_token_rel": 0, "scores": {"keyword": 0.0}})
        for _ in range(16)
    ]
    lines += [
        json.dumps(
            {
                "strength": 1,
                "probe_token_rel": 0,
                "scores": {"keyword": 1.0 if i < 8 else 0.0},
            }
        )
        for i in range(16)
    ]
    p.write_text("\n".join(lines) + "\n")
    s = summarize_confirmation(p, tmp_path / "out", probe_index=0)
    assert s["confirmation"]["confirmed"] is True
    assert (tmp_path / "out" / "confirmation.json").exists()


def _ctl(concept, arm, pad, abs_pos, dist, seg, kw, seg_index=0):
    return {
        "concept": concept,
        "arm": arm,
        "pad": pad,
        "abs_pos": abs_pos,
        "dist_to_instruction": dist,
        "segment": seg,
        "seg_index": seg_index,
        "scores": {"kw_elephant": kw, "kw_tiger": 0.0, "kw_weather": 0.0},
    }


def test_leak_rate_by_abs_pos_uses_instructed_concept():
    from experiments.stats import leak_rate_by

    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(8)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 0.0) for _ in range(8)]
    out = leak_rate_by(recs, "abs_pos")
    assert out[13]["rate"] == 1.0
    assert out[50]["rate"] == 0.0


def test_position_verdict_position_when_leak_dies_late():
    from experiments.stats import position_verdict

    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(16)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 0.0) for _ in range(16)]
    v = position_verdict(recs, seed=1)
    assert v["verdict"] == "position"


def test_position_verdict_adjacency_when_leak_persists_late():
    from experiments.stats import position_verdict

    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(16)]
    recs += [_ctl("elephant", "pad_before", 40, 50, 2, "probe", 1.0) for _ in range(16)]
    v = position_verdict(recs, seed=1)
    assert v["verdict"] == "adjacency"


def test_concept_specificity_is_diagonal_dominant():
    from experiments.stats import concept_specificity

    recs = [_ctl("elephant", "pad_before", 0, 13, 2, "probe", 1.0) for _ in range(8)]
    m = concept_specificity(recs)
    assert m["elephant"]["kw_elephant"] == 1.0
    assert m["elephant"]["kw_tiger"] == 0.0
