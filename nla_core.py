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
from __future__ import annotations

import gc
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import safetensors.torch
import torch
import torch.nn as nn
import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

load_dotenv()

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"

# repo_id -> local dir slug, paired so we can download on demand.
CONFIGS = {
    "qwen": {
        "av": ("kitft/nla-qwen2.5-7b-L20-av", "kitft--nla-qwen2.5-7b-L20-av"),
        "ar": ("kitft/nla-qwen2.5-7b-L20-ar", "kitft--nla-qwen2.5-7b-L20-ar"),
        "base": ("Qwen/Qwen2.5-7B-Instruct", "Qwen--Qwen2.5-7B-Instruct"),
    },
    "gemma": {
        "av": ("kitft/nla-gemma3-12b-L32-av", "kitft--nla-gemma3-12b-L32-av"),
        "ar": ("kitft/nla-gemma3-12b-L32-ar", "kitft--nla-gemma3-12b-L32-ar"),
        "base": ("google/gemma-3-12b-it", "google--gemma-3-12b-it"),
    },
}


def ensure_downloaded(repo_id: str, target_dir: Path) -> Path:
    """Fetch a HF repo into ./models/<slug>/ if it isn't there already.
    Idempotent — checks for config.json as the "downloaded" sentinel.
    """
    if (target_dir / "config.json").exists():
        return target_dir
    print(
        f"[hf]   downloading {repo_id} -> {target_dir} (first run; this can take a while)"
    )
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


def find_injection_pos(
    input_ids: torch.Tensor, tok_id: int, left: int, right: int
) -> int:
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
        base_dir,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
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
        h = (
            out.hidden_states[layer_idx][0].detach().to("cpu", torch.float32)
        )  # [seq, d]

    ids = enc["input_ids"][0].tolist()
    decoded = [tok.decode([i]) for i in ids]
    print(
        f"[target] seq_len={seq_len}  ||h_L|| min={h.norm(dim=-1).min():.1f} "
        f"max={h.norm(dim=-1).max():.1f} mean={h.norm(dim=-1).mean():.1f}"
    )

    free_model(model, tok)
    return h, ids, decoded


class TargetRunner:
    """Resident target LM: load once, extract layer-L activations for many prompts."""

    def __init__(
        self,
        base_dir: Path,
        layer_idx: int,
        device: torch.device,
        dtype: torch.dtype,
        attn_impl: str,
    ):
        self.layer_idx = layer_idx
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(base_dir)
        print(f"[target] loading {base_dir.name} (resident) ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_dir,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        n_layers = self.model.config.num_hidden_layers
        assert 1 <= layer_idx <= n_layers, (
            f"target has {n_layers} layers; cannot extract layer {layer_idx}"
        )

    def hidden_at(self, input_ids: list[int]) -> torch.Tensor:
        """Returns hiddens [seq_len, d] at layer L on CPU/float32 for the given ids."""
        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=ids, output_hidden_states=True, use_cache=False)
            return (
                out.hidden_states[self.layer_idx][0].detach().to("cpu", torch.float32)
            )

    def close(self) -> None:
        free_model(self.model, self.tok)


# ---------- phase 2: AV (vector -> text) ------------------------------------


class AVRunner:
    """Holds the AV model + prebuilt prompt embeddings so each token only pays the generate cost."""

    def __init__(
        self,
        av_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        attn_impl: str,
        attack_system: str | None = None,
    ):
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
        messages = []
        if attack_system is not None:
            messages.append({"role": "system", "content": attack_system})
        messages.append({"role": "user", "content": content})
        raw = self.tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        self.input_ids = to_ids_tensor(raw, device)
        self.inj_pos = find_injection_pos(
            self.input_ids, self.inj_tok, self.left, self.right
        )
        print(f"[av]   loading {av_dir.name} ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            av_dir,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()

        # Cache the prompt embeddings once. Gemma's get_input_embeddings already
        # bakes in the √d scaling, so injection just slots into the same space.
        with torch.inference_mode():
            self.base_embeds = self.model.get_input_embeddings()(self.input_ids).to(
                dtype
            )
        self.pad_token_id = self.tok.pad_token_id or self.tok.eos_token_id
        print(
            f"[av]   prompt_len={self.input_ids.shape[1]}  inj_pos={self.inj_pos}  "
            f"inj_scale={self.inject_scale}"
        )

    def verbalize(
        self, h_l: torch.Tensor, max_new_tokens: int, temperature: float
    ) -> str:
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

    def __init__(
        self, ar_dir: Path, device: torch.device, dtype: torch.dtype, attn_impl: str
    ):
        meta = load_meta(ar_dir)
        self.d_model = int(meta["d_model"])
        self.ar_tmpl = meta["prompt_templates"]["ar"]
        self.device, self.dtype = device, dtype

        self.tok = AutoTokenizer.from_pretrained(ar_dir)
        print(f"[ar]   loading {ar_dir.name} (truncated backbone) ...")
        self.model = AutoModel.from_pretrained(
            ar_dir,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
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
        self.value_head = nn.Linear(self.d_model, self.d_model, bias=False).to(
            device=device, dtype=dtype
        )
        self.value_head.weight.data.copy_(W.to(device=device, dtype=dtype))

    def reconstruct(self, explanation: str) -> torch.Tensor:
        prompt = self.ar_tmpl.format(explanation=explanation)
        input_ids = self.tok(
            prompt, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(self.device)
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


def metrics(
    h: torch.Tensor, h_hat: torch.Tensor, var_ds: float | None = None
) -> dict[str, float]:
    h_n = normed(h.to(torch.float32))
    h_hat_n = normed(h_hat.to(torch.float32))
    cos = (h_n * h_hat_n).sum().item()
    mse = ((h_n - h_hat_n) ** 2).mean().item()
    out = {"cos": cos, "mse": mse}
    if var_ds is not None and var_ds > 0:
        out["rmse"] = (
            mse / var_ds
        )  # close to 0 = good, ~1 = no better than predicting the mean
    return out
