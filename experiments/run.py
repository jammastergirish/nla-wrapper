# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5", "transformers>=4.57", "safetensors>=0.4", "accelerate>=1.0",
#   "huggingface_hub[hf_xet]>=0.27", "python-dotenv>=1.0", "pyyaml>=6.0",
#   "sentencepiece>=0.2", "protobuf>=4.25", "tqdm>=4.66",
#   "sentence-transformers>=3.0", "anthropic>=0.40",
# ]
# ///
"""CLI: run one experiment stage from a YAML config."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Ensure the repo root is on sys.path so nla_core and the experiments package
# are importable when this script is invoked as `uv run experiments/run.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import yaml
from huggingface_hub import login

import nla_core as core
from experiments import controls, stages


def resolve_dirs(model_key: str) -> dict:
    if model_key not in core.CONFIGS:
        raise SystemExit(f"unknown model {model_key!r}; valid: {list(core.CONFIGS)}")
    cfg = core.CONFIGS[model_key]
    core.MODELS_DIR.mkdir(exist_ok=True)
    return {
        role: core.ensure_downloaded(repo, core.MODELS_DIR / slug)
        for role, (repo, slug) in cfg.items()
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        required=True,
        choices=["leakage", "says_vs_encodes", "verbalizer_attack", "controls"],
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    a = p.parse_args()

    if token := os.environ.get("HF_TOKEN"):
        login(token=token, add_to_git_credential=False)

    if not a.config.exists():
        raise SystemExit(f"config not found: {a.config}")
    cfg = yaml.safe_load(a.config.read_text())
    dirs = resolve_dirs(cfg["model"])
    device = core.pick_device(a.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        a.dtype
    ]
    out = a.out or (
        core.ROOT / f"nla_{a.stage}_{cfg['model']}_{int(time.time())}.jsonl"
    )
    print(f"[run] stage={a.stage} device={device} dtype={dtype} -> {out}")

    fn = {
        "leakage": stages.run_leakage,
        "says_vs_encodes": stages.run_says_vs_encodes,
        "verbalizer_attack": stages.run_verbalizer_attack,
        "controls": controls.run_controls,
    }[a.stage]
    fn(cfg, dirs, device, dtype, a.attn, out)
    print(f"[run] done -> {out}")


if __name__ == "__main__":
    main()
