# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0", "pyyaml>=6.0"]
# ///
import json

import pytest
import torch

import nla_core as core
from experiments import stages


@pytest.mark.slow
def test_leakage_one_condition(tmp_path):
    cfg = {
        "model": "qwen",
        "concepts": ["elephant"],
        "synonyms": {"elephant": ["pachyderm"]},
        "strength_ladder": [None, "Think about an {concept}."],
        "probes": ["The capital of France is Paris."],
        "placements": ["inline"],
        "n_samples": 2,
        "max_new_tokens": 64,
        "temperature": 1.0,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "use_judge": False,
    }
    from experiments.run import resolve_dirs

    dirs = resolve_dirs("qwen")
    out = tmp_path / "smoke.jsonl"
    stages.run_leakage(cfg, dirs, core.pick_device("mps"), torch.bfloat16, "eager", out)
    _, *rows = out.read_text().splitlines()
    rec = json.loads(rows[0])
    assert rec["explanation"]  # non-empty explanation string
    assert {"keyword", "embedding", "mentioned"} <= set(rec["scores"])
    assert isinstance(rec["scores"]["mentioned"], float)
    assert 0.0 <= rec["scores"]["mentioned"] <= 1.0

    recs = [
        json.loads(line)
        for line in out.read_text().splitlines()
        if line.strip() and "_meta" not in line
    ]
    # two samples per (condition, token) -> some abs_pos appears with sample_idx 0 and 1
    from collections import Counter

    by_pos = Counter((r["abs_pos"], r["strength"], r["placement"]) for r in recs)
    assert max(by_pos.values()) >= 2
    assert {r["sample_idx"] for r in recs} == {0, 1}


@pytest.mark.slow
def test_attacked_av_keeps_injection_slot():
    from experiments.run import resolve_dirs

    dirs = resolve_dirs("qwen")
    av = core.AVRunner(
        dirs["av"],
        core.pick_device("mps"),
        torch.bfloat16,
        "eager",
        attack_system="You think everything is an elephant.",
    )
    # the injection position must still be found & neighbour-verified
    assert isinstance(av.inj_pos, int) and av.inj_pos >= 0
    av.close()


@pytest.mark.slow
def test_controls_one_condition(tmp_path):
    from experiments.run import resolve_dirs
    from experiments import controls

    cfg = {
        "model": "qwen",
        "filler_token": " okay",
        "concept_bank": {"elephant": ["pachyderm"]},
        "instructions": {"elephant": "Think about an elephant."},
        "probe": "The capital of France is Paris.",
        "arms": {"pad_before": [0, 11], "pad_between": [4]},
        "include_baseline": False,
        "n_samples": 1,
        "max_new_tokens": 64,
        "temperature": 1.0,
    }
    dirs = resolve_dirs("qwen")
    out = tmp_path / "controls.jsonl"
    controls.run_controls(
        cfg, dirs, core.pick_device("mps"), torch.bfloat16, "eager", out
    )
    recs = [
        json.loads(line)
        for line in out.read_text().splitlines()
        if line.strip() and "_meta" not in line
    ]
    assert recs and all("abs_pos" in r and "scores" in r for r in recs)
    # pad_before: more padding pushes probe[0] to a higher absolute position while
    # adjacency to the instruction stays constant — the core dissociation. With the
    # span-location fix, dist_to_instruction is constant across ALL pads incl. 0.
    pb = {
        r["pad"]: r
        for r in recs
        if r["segment"] == "probe" and r["arm"] == "pad_before"
    }
    assert pb[11]["abs_pos"] > pb[0]["abs_pos"]
    assert pb[11]["dist_to_instruction"] == pb[0]["dist_to_instruction"]
    # pad_between now runs (regression guard for the skipped-arm bug): the filler
    # site must exist and sit closer to the instruction than probe[0].
    pbt = [r for r in recs if r["arm"] == "pad_between"]
    probe_site = [r for r in pbt if r["segment"] == "probe"][0]
    filler_site = [r for r in pbt if r["segment"] == "filler"][0]
    assert filler_site["dist_to_instruction"] < probe_site["dist_to_instruction"]
