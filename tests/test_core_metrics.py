# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pytest>=8.0", "torch>=2.5", "transformers>=4.57", "safetensors>=0.4",
#   "huggingface_hub[hf_xet]>=0.27", "python-dotenv>=1.0", "pyyaml>=6.0",
#   "accelerate>=1.0", "sentencepiece>=0.2", "protobuf>=4.25",
# ]
# ///
import pytest
import torch

import nla_core as core


def test_normed_unit_norm():
    v = torch.tensor([[3.0, 4.0]])
    n = core.normed(v)
    assert torch.allclose(n.norm(dim=-1), torch.tensor([1.0]), atol=1e-6)


def test_metrics_identical_vectors():
    h = torch.randn(8)
    m = core.metrics(h, h.clone())
    assert m["cos"] == 1.0 or abs(m["cos"] - 1.0) < 1e-5
    assert m["mse"] < 1e-6


def test_metrics_rmse_uses_var_denominator():
    h = torch.randn(8)
    h_hat = torch.randn(8)
    m = core.metrics(h, h_hat, var_ds=0.25)
    assert m["rmse"] == m["mse"] / 0.25


def test_dataset_var_zero_for_identical_rows():
    h = torch.ones(5, 4)
    assert core.dataset_var(h) < 1e-9


def test_find_injection_pos_matches_neighbors():
    ids = torch.tensor([[10, 1, 99, 2, 20]])  # 99 flanked by 1 and 2
    assert core.find_injection_pos(ids, tok_id=99, left=1, right=2) == 2


def test_find_injection_pos_raises_without_neighbors():
    ids = torch.tensor([[10, 99, 20]])
    with pytest.raises(RuntimeError):
        core.find_injection_pos(ids, tok_id=99, left=1, right=2)
