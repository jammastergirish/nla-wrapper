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
