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
import gc
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import os

import safetensors.torch
import torch
import torch.nn as nn
import yaml
from dotenv import load_dotenv
from huggingface_hub import login, snapshot_download
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

load_dotenv()

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"

# repo_id -> local dir slug, paired so we can download on demand.
CONFIGS = {
    "qwen": {
        "av":   ("kitft/nla-qwen2.5-7b-L20-av",  "kitft--nla-qwen2.5-7b-L20-av"),
        "ar":   ("kitft/nla-qwen2.5-7b-L20-ar",  "kitft--nla-qwen2.5-7b-L20-ar"),
        "base": ("Qwen/Qwen2.5-7B-Instruct",     "Qwen--Qwen2.5-7B-Instruct"),
    },
    "gemma": {
        "av":   ("kitft/nla-gemma3-12b-L32-av",  "kitft--nla-gemma3-12b-L32-av"),
        "ar":   ("kitft/nla-gemma3-12b-L32-ar",  "kitft--nla-gemma3-12b-L32-ar"),
        "base": ("google/gemma-3-12b-it",        "google--gemma-3-12b-it"),
    },
}


def ensure_downloaded(repo_id: str, target_dir: Path) -> Path:
    """Fetch a HF repo into ./models/<slug>/ if it isn't there already.
    Idempotent — checks for config.json as the "downloaded" sentinel.
    """
    if (target_dir / "config.json").exists():
        return target_dir
    print(f"[hf]   downloading {repo_id} -> {target_dir} (first run; this can take a while)")
    snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        ignore_patterns=["*.gguf", "consolidated*.pth", "original/*"],
    )
    return target_dir


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def free_model(*objs: Any) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@contextmanager
def no_grad_eval(model: nn.Module):
    model.eval()
    with torch.inference_mode():
        yield


def load_meta(repo_dir: Path) -> dict:
    with (repo_dir / "nla_meta.yaml").open() as f:
        return yaml.safe_load(f)


def to_ids_tensor(x, device: torch.device) -> torch.Tensor:
    """Normalize the various things apply_chat_template / tokenize can return
    (list[int], torch.Tensor, BatchEncoding, tokenizers.Encoding) into a
    [1, T] long tensor on `device`.
    """
    # tokenizers.Encoding (older return path)
    if hasattr(x, "ids"):
        x = x.ids
    # BatchEncoding with .input_ids attr
    elif hasattr(x, "input_ids"):
        x = x.input_ids
    if isinstance(x, torch.Tensor):
        flat = x.flatten().tolist()
    else:
        flat = list(x)
    return torch.tensor([flat], dtype=torch.long, device=device)


def find_injection_pos(input_ids: torch.Tensor, tok_id: int, left: int, right: int) -> int:
    """Locate the injection token by its (left, mark, right) neighborhood."""
    ids = input_ids[0].tolist()
    for i, t in enumerate(ids):
        if t != tok_id:
            continue
        if i > 0 and i + 1 < len(ids) and ids[i - 1] == left and ids[i + 1] == right:
            return i
    raise RuntimeError(
        f"injection token id {tok_id} with neighbors ({left}, {right}) not found; "
        f"tokenizer may have drifted from the sidecar's expectations."
    )


# ---------- phase 1: extract residual-stream activations from the target ----

def extract_activations(
    base_dir: Path,
    text: str,
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
) -> tuple[torch.Tensor, list[int], list[str]]:
    """Returns (hiddens [seq_len, d], token_ids, decoded_tokens)."""
    tok = AutoTokenizer.from_pretrained(base_dir)
    print(f"[target] loading {base_dir.name} ...")
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=dtype, attn_implementation=attn_impl, low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    enc = tok(text, return_tensors="pt").to(device)
    seq_len = enc["input_ids"].shape[1]
    n_layers = model.config.num_hidden_layers
    assert 1 <= layer_idx <= n_layers, (
        f"target has {n_layers} layers; cannot extract layer {layer_idx}"
    )

    with no_grad_eval(model):
        out = model(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[layer_idx][0].detach().to("cpu", torch.float32)  # [seq, d]

    ids = enc["input_ids"][0].tolist()
    decoded = [tok.decode([i]) for i in ids]
    print(f"[target] seq_len={seq_len}  ||h_L|| min={h.norm(dim=-1).min():.1f} "
          f"max={h.norm(dim=-1).max():.1f} mean={h.norm(dim=-1).mean():.1f}")

    free_model(model, tok)
    return h, ids, decoded


# ---------- phase 2: AV (vector -> text) ------------------------------------

class AVRunner:
    """Holds the AV model + prebuilt prompt embeddings so each token only pays the generate cost."""

    def __init__(self, av_dir: Path, device: torch.device, dtype: torch.dtype, attn_impl: str):
        meta = load_meta(av_dir)
        self.inj_char = meta["tokens"]["injection_char"]
        self.inj_tok = meta["tokens"]["injection_token_id"]
        self.left = meta["tokens"]["injection_left_neighbor_id"]
        self.right = meta["tokens"]["injection_right_neighbor_id"]
        self.inject_scale = float(meta["extraction"]["injection_scale"])
        self.d_model = int(meta["d_model"])
        prompt_tmpl = meta["prompt_templates"]["av"]
        self.device, self.dtype = device, dtype

        self.tok = AutoTokenizer.from_pretrained(av_dir)
        # NB: tok.convert_tokens_to_ids(self.inj_char) often returns None on
        # byte-level BPE tokenizers (Qwen/Llama) because the character isn't a
        # single-string vocab entry — it's a byte sequence that BPE merges into
        # one id only in-context. The neighbor check below is the real proof.

        content = prompt_tmpl.format(injection_char=self.inj_char)
        raw = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True,
        )
        self.input_ids = to_ids_tensor(raw, device)
        self.inj_pos = find_injection_pos(self.input_ids, self.inj_tok, self.left, self.right)
        print(f"[av]   loading {av_dir.name} ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            av_dir, torch_dtype=dtype, attn_implementation=attn_impl, low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()

        # Cache the prompt embeddings once. Gemma's get_input_embeddings already
        # bakes in the √d scaling, so injection just slots into the same space.
        with torch.inference_mode():
            self.base_embeds = self.model.get_input_embeddings()(self.input_ids).to(dtype)
        self.pad_token_id = self.tok.pad_token_id or self.tok.eos_token_id
        print(f"[av]   prompt_len={self.input_ids.shape[1]}  inj_pos={self.inj_pos}  "
              f"inj_scale={self.inject_scale}")

    def verbalize(self, h_l: torch.Tensor, max_new_tokens: int, temperature: float) -> str:
        v = h_l.to(device=self.device, dtype=torch.float32)
        v_scaled = (v * (self.inject_scale / v.norm().clamp_min(1e-6))).to(self.dtype)
        embeds = self.base_embeds.clone()
        embeds[0, self.inj_pos] = v_scaled
        with torch.inference_mode():
            out_ids = self.model.generate(
                inputs_embeds=embeds,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self.pad_token_id,
            )
        text = self.tok.decode(out_ids[0], skip_special_tokens=True)
        m = re.search(r"<explanation>\s*(.*?)\s*</explanation>", text, re.DOTALL)
        return m.group(1).strip() if m else text.strip()

    def close(self) -> None:
        free_model(self.model, self.tok)


# ---------- phase 3: AR (text -> vector) ------------------------------------

class ARRunner:
    """Truncated backbone (norm=Identity) + value_head; held across calls."""

    def __init__(self, ar_dir: Path, device: torch.device, dtype: torch.dtype, attn_impl: str):
        meta = load_meta(ar_dir)
        self.d_model = int(meta["d_model"])
        self.ar_tmpl = meta["prompt_templates"]["ar"]
        self.device, self.dtype = device, dtype

        self.tok = AutoTokenizer.from_pretrained(ar_dir)
        print(f"[ar]   loading {ar_dir.name} (truncated backbone) ...")
        self.model = AutoModel.from_pretrained(
            ar_dir, torch_dtype=dtype, attn_implementation=attn_impl, low_cpu_mem_usage=True,
        ).to(device)
        self.model.norm = nn.Identity()  # critic sees raw post-block-K residual stream
        self.model.eval()

        vh_path = ar_dir / "value_head.safetensors"
        vh_state = safetensors.torch.load_file(vh_path)
        weight_key = next(k for k in vh_state if k.endswith("weight"))
        W = vh_state[weight_key]
        assert W.shape == (self.d_model, self.d_model), (
            f"value_head shape {W.shape} != ({self.d_model},{self.d_model})"
        )
        self.value_head = nn.Linear(self.d_model, self.d_model, bias=False).to(device=device, dtype=dtype)
        self.value_head.weight.data.copy_(W.to(device=device, dtype=dtype))

    def reconstruct(self, explanation: str) -> torch.Tensor:
        prompt = self.ar_tmpl.format(explanation=explanation)
        input_ids = self.tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=False)
            last_hidden = out.last_hidden_state[:, -1, :]
            h_hat = self.value_head(last_hidden)[0].detach().to("cpu", torch.float32)
        return h_hat

    def close(self) -> None:
        free_model(self.model, self.value_head, self.tok)


# ---------- metrics ---------------------------------------------------------

def normed(h: torch.Tensor) -> torch.Tensor:
    return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def dataset_var(hiddens: torch.Tensor) -> float:
    """var(dataset) = mean per-element MSE if you predict the dataset mean.

    Takes hiddens [N, d], L2-normalizes each row, returns the per-coordinate
    variance — i.e., E_v[||v_n - mean(v_n)||² / d]. This is the denominator
    in the RMSE used on the Anthropic/Neuronpedia NLA frontend.
    """
    h_n = normed(hiddens.to(torch.float32))
    mu = h_n.mean(dim=0, keepdim=True)
    return ((h_n - mu) ** 2).mean().item()


def metrics(h: torch.Tensor, h_hat: torch.Tensor, var_ds: float | None = None) -> dict[str, float]:
    h_n = normed(h.to(torch.float32))
    h_hat_n = normed(h_hat.to(torch.float32))
    cos = (h_n * h_hat_n).sum().item()
    mse = ((h_n - h_hat_n) ** 2).mean().item()
    out = {"cos": cos, "mse": mse}
    if var_ds is not None and var_ds > 0:
        out["rmse"] = mse / var_ds  # close to 0 = good, ~1 = no better than predicting the mean
    return out


# ---------- glue ------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["qwen", "gemma"], default="qwen")
    p.add_argument("--text", default="The quick brown fox jumps over the lazy dog.",
                   help="Input text fed to the target model.")
    p.add_argument("--token-pos", type=int, default=None,
                   help="(single-token mode) token index to extract. Default: last.")
    p.add_argument("--all-tokens", action="store_true",
                   help="Verbalize every token; stream JSONL to --out.")
    p.add_argument("--out", type=Path, default=None,
                   help="JSONL path for --all-tokens. Default: nla_<model>_<timestamp>.jsonl")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    if (token := os.environ.get("HF_TOKEN")):
        login(token=token, add_to_git_credential=False)

    cfg = CONFIGS[args.model]
    MODELS_DIR.mkdir(exist_ok=True)
    base_dir = ensure_downloaded(cfg["base"][0], MODELS_DIR / cfg["base"][1])
    av_dir   = ensure_downloaded(cfg["av"][0],   MODELS_DIR / cfg["av"][1])
    ar_dir   = ensure_downloaded(cfg["ar"][0],   MODELS_DIR / cfg["ar"][1])

    av_meta = load_meta(av_dir)
    layer_idx = int(av_meta["extraction_layer_index"])
    device = pick_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    print(f"device={device}  dtype={dtype}  layer_L={layer_idx}  attn={args.attn}")

    hiddens, ids, decoded = extract_activations(
        base_dir, args.text, layer_idx, device, dtype, args.attn,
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
            "model": args.model, "layer_L": layer_idx,
            "input_text": args.text, "token_pos": pos,
            "token_id": ids[pos], "token": decoded[pos], "seq_len": seq_len,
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
    print(f"[all]  var(dataset)={var_ds:.5f}  (per-coord variance of "
          f"L2-normalized activations, used as RMSE denominator)")

    av = AVRunner(av_dir, device, dtype, args.attn)
    ar = ARRunner(ar_dir, device, dtype, args.attn)

    seq_len = hiddens.shape[0]
    with out_path.open("w") as f:
        # First line: a small header so consumers know which var was used.
        f.write(json.dumps({
            "_meta": {
                "model": args.model, "layer_L": layer_idx,
                "seq_len": seq_len, "var_dataset": var_ds,
                "input_text": args.text,
            }
        }, ensure_ascii=False) + "\n")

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
                "pos": pos, "token_id": ids[pos], "token": decoded[pos],
                "activation_norm": round(h_l.norm().item(), 3),
                "explanation": explanation,
                "cos": round(m["cos"], 4),
                "mse": round(m["mse"], 6),
                "rmse": round(m["rmse"], 4),
                "t_av_s": round(t_av, 2), "t_ar_s": round(t_ar, 2),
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
