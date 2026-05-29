# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5",
#   "transformers>=4.57",
#   "safetensors>=0.4",
#   "accelerate>=1.0",
#   "huggingface_hub[hf_xet]>=0.27",
#   "python-dotenv>=1.0",
#   "pyyaml>=6.0",
#   "sentencepiece>=0.2",
#   "protobuf>=4.25",
#   "tqdm>=4.66",
# ]
# ///
"""Run an NLA: target activation -> AV explanation -> AR reconstruction.

Two modes:
  default (single token): pick one token, print one JSON result.
  --all-tokens:           explain every token in the input text, stream
                          one JSONL record per token to --out.

Pipeline:
  1. Forward the target LM once, capture residual-stream activations at
     layer L for every token position.
  2. Load AV once; for each chosen position, replace the injection token's
     embedding with the (rescaled) activation and sample an explanation.
  3. Load AR (truncated K+1-layer LM, final norm = Identity) + value_head
     once; per explanation, take last-token hidden state -> value_head ->
     predicted activation. Report MSE and FVE-style fit vs the original.

Device: --device auto picks mps > cuda > cpu.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from nla_core import (
    CONFIGS,
    MODELS_DIR,
    ROOT,
    ARRunner,
    AVRunner,
    dataset_var,
    ensure_downloaded,
    extract_activations,
    load_meta,
    metrics,
    pick_device,
)
from huggingface_hub import login
from tqdm.auto import tqdm


# ---------- glue ------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["qwen", "gemma"], default="qwen")
    p.add_argument(
        "--text",
        default="The quick brown fox jumps over the lazy dog.",
        help="Input text fed to the target model.",
    )
    p.add_argument(
        "--token-pos",
        type=int,
        default=None,
        help="(single-token mode) token index to extract. Default: last.",
    )
    p.add_argument(
        "--all-tokens",
        action="store_true",
        help="Verbalize every token; stream JSONL to --out.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSONL path for --all-tokens. Default: nla_<model>_<timestamp>.jsonl",
    )
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    if token := os.environ.get("HF_TOKEN"):
        login(token=token, add_to_git_credential=False)

    cfg = CONFIGS[args.model]
    MODELS_DIR.mkdir(exist_ok=True)
    base_dir = ensure_downloaded(cfg["base"][0], MODELS_DIR / cfg["base"][1])
    av_dir = ensure_downloaded(cfg["av"][0], MODELS_DIR / cfg["av"][1])
    ar_dir = ensure_downloaded(cfg["ar"][0], MODELS_DIR / cfg["ar"][1])

    av_meta = load_meta(av_dir)
    layer_idx = int(av_meta["extraction_layer_index"])
    device = pick_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        args.dtype
    ]
    print(f"device={device}  dtype={dtype}  layer_L={layer_idx}  attn={args.attn}")

    hiddens, ids, decoded = extract_activations(
        base_dir,
        args.text,
        layer_idx,
        device,
        dtype,
        args.attn,
    )

    if not args.all_tokens:
        seq_len = hiddens.shape[0]
        pos = args.token_pos if args.token_pos is not None else seq_len - 1
        if pos < 0:
            pos = seq_len + pos
        assert 0 <= pos < seq_len, f"token_pos {pos} out of [0,{seq_len})"
        h_l = hiddens[pos]

        av = AVRunner(av_dir, device, dtype, args.attn)
        explanation = av.verbalize(h_l, args.max_new_tokens, args.temperature)
        av.close()

        ar = ARRunner(ar_dir, device, dtype, args.attn)
        h_hat = ar.reconstruct(explanation)
        ar.close()

        # Single-token mode: no transcript to estimate var(dataset) from.
        # We still report MSE on normalized vectors + cosine. To get RMSE,
        # use --all-tokens (var is computed from the transcript activations).
        out = {
            "model": args.model,
            "layer_L": layer_idx,
            "input_text": args.text,
            "token_pos": pos,
            "token_id": ids[pos],
            "token": decoded[pos],
            "seq_len": seq_len,
            "activation_norm": h_l.norm().item(),
            "explanation": explanation,
            **{k: round(v, 6) for k, v in metrics(h_l, h_hat).items()},
        }
        print("\n" + json.dumps(out, indent=2, ensure_ascii=False))
        return

    # ---- all-tokens mode ---------------------------------------------------
    out_path = args.out or (ROOT / f"nla_{args.model}_{int(time.time())}.jsonl")
    print(f"[all]  writing {out_path}")

    # var(dataset) for RMSE -- estimated from this transcript's normalized
    # activations. The Anthropic/Neuronpedia frontend uses a precomputed
    # validation-set variance; for a short prompt this per-prompt estimate
    # can be noisy (a few-token transcript is a tiny "dataset").
    var_ds = dataset_var(hiddens)
    print(
        f"[all]  var(dataset)={var_ds:.5f}  (per-coord variance of "
        f"L2-normalized activations, used as RMSE denominator)"
    )

    av = AVRunner(av_dir, device, dtype, args.attn)
    ar = ARRunner(ar_dir, device, dtype, args.attn)

    seq_len = hiddens.shape[0]
    with out_path.open("w") as f:
        # First line: a small header so consumers know which var was used.
        f.write(
            json.dumps(
                {
                    "_meta": {
                        "model": args.model,
                        "layer_L": layer_idx,
                        "seq_len": seq_len,
                        "var_dataset": var_ds,
                        "input_text": args.text,
                    }
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        bar = tqdm(range(seq_len), desc="tokens", unit="tok", dynamic_ncols=True)
        for pos in bar:
            h_l = hiddens[pos]
            t = time.time()
            explanation = av.verbalize(h_l, args.max_new_tokens, args.temperature)
            t_av = time.time() - t
            t = time.time()
            h_hat = ar.reconstruct(explanation)
            t_ar = time.time() - t
            m = metrics(h_l, h_hat, var_ds=var_ds)
            rec = {
                "pos": pos,
                "token_id": ids[pos],
                "token": decoded[pos],
                "activation_norm": round(h_l.norm().item(), 3),
                "explanation": explanation,
                "cos": round(m["cos"], 4),
                "mse": round(m["mse"], 6),
                "rmse": round(m["rmse"], 4),
                "t_av_s": round(t_av, 2),
                "t_ar_s": round(t_ar, 2),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            bar.set_postfix(
                tok=repr(decoded[pos])[:14],
                cos=f"{m['cos']:+.3f}",
                rmse=f"{m['rmse']:.3f}",
                av=f"{t_av:.1f}s",
                ar=f"{t_ar:.1f}s",
            )

    av.close()
    ar.close()
    print(f"[all]  done -> {out_path}")


if __name__ == "__main__":
    main()
