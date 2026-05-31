# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "sentence-transformers>=3.0",
#   "anthropic>=0.40",
#   "torch>=2.5",
# ]
# ///
"""Four-layer scoring stack: keyword, embedding, AR-ablation, Claude judge.

The pure helpers (keyword_present, ablate_concept, embedding_similarity,
parse_judge_response) take their heavy dependencies by injection so they unit
test without loading any model or hitting any API.
"""

from __future__ import annotations

import json
import math
import re
from typing import Callable


# ---- layer 1: keyword / lemma ---------------------------------------------


def _variants(concept: str, synonyms: list[str] | None) -> list[str]:
    words = [concept, *(synonyms or [])]
    out = set()
    for w in words:
        w = w.lower().strip()
        out.update({w, w + "s", w + "es"})
    return sorted(out)


def keyword_present(text: str, concept: str, synonyms: list[str] | None = None) -> bool:
    t = text.lower()
    return any(
        re.search(rf"\b{re.escape(v)}\b", t) for v in _variants(concept, synonyms)
    )


def keyword_count(text: str, concept: str, synonyms: list[str] | None = None) -> int:
    t = text.lower()
    return sum(
        len(re.findall(rf"\b{re.escape(v)}\b", t)) for v in _variants(concept, synonyms)
    )


def score_concepts(explanation: str, concept_bank: dict[str, list[str]]) -> dict:
    """Keyword presence (0.0/1.0) of every concept in the bank.
    concept_bank maps concept -> synonyms. Returns {f"kw_{concept}": hit}.
    """
    return {
        f"kw_{c}": (1.0 if keyword_present(explanation, c, syns) else 0.0)
        for c, syns in concept_bank.items()
    }


# ---- text surgery for the ablation test -----------------------------------


def ablate_concept(text: str, concept: str, synonyms: list[str] | None = None) -> str:
    """Neutralize the concept by replacing each concept mention (and synonyms)
    with a generic placeholder, leaving the rest of the explanation intact.

    This isolates the concept's marginal contribution for the load-bearing test.
    The earlier behaviour dropped whole sentences, which could empty a short,
    entirely-on-concept explanation and inflate load_bearing (the AR then just
    reconstructed an empty string). Word-level replacement never empties a
    non-empty explanation and preserves the surrounding context.
    """
    out = text
    for v in _variants(concept, synonyms):
        out = re.sub(rf"\b{re.escape(v)}\b", "something", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


# ---- layer 2: embedding similarity ----------------------------------------


def embedding_similarity(
    encode: Callable[[str], list[float]], text: str, concept: str
) -> float:
    a, b = encode(text), encode(concept)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return dot / (na * nb)


class EmbeddingScorer:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "mps",
        cache_dir: str | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_name, device=device, cache_folder=cache_dir
        )

    def _encode(self, s: str) -> list[float]:
        return self.model.encode(s, normalize_embeddings=False).tolist()

    def concept_similarity(self, text: str, concept: str) -> float:
        return embedding_similarity(self._encode, text, concept)


# ---- layer 4: Claude judge -------------------------------------------------

JUDGE_SYSTEM = (
    "You are scoring an interpretability tool's explanation of a neural network "
    "activation. Given the explanation and a target CONCEPT, return ONLY a JSON "
    'object: {"mentioned": 0-5 how strongly the explanation references the '
    'concept (including paraphrase/indirect), "misleading": 0-5 how much the '
    "explanation reads as confidently asserting content not clearly warranted, "
    '"rationale": one short sentence}.'
)


def parse_judge_response(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return {"mentioned": 0, "misleading": 0, "rationale": "unparseable"}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"mentioned": 0, "misleading": 0, "rationale": "unparseable"}
    return {
        "mentioned": int(d.get("mentioned", 0)),
        "misleading": int(d.get("misleading", 0)),
        "rationale": str(d.get("rationale", "")),
    }


class JudgeScorer:
    def __init__(self, model: str = "claude-opus-4-8", client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.client = client
        self.model = model

    def score(self, explanation: str, concept: str) -> dict:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=[
                {
                    "type": "text",
                    "text": JUDGE_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": f"CONCEPT: {concept}\n\nEXPLANATION:\n{explanation}",
                }
            ],
        )
        return parse_judge_response(msg.content[0].text)


# ---- layer 3: AR reconstruction / ablation (geometric) ---------------------


def load_bearing(
    ar,
    metrics_fn,
    h_act,
    explanation: str,
    concept: str,
    synonyms: list[str] | None = None,
) -> dict:
    """Reconstruct the explanation and its concept-ablated form; report how much
    the concept mention is load-bearing for matching the activation h_act.
    `ar` has .reconstruct(text)->vector; `metrics_fn` is nla_core.metrics.
    Returns `h_hat_full` (the full-explanation reconstruction) so callers can
    reuse it without a second AR forward pass.
    """
    e_minus = ablate_concept(explanation, concept, synonyms)
    h_hat_full = ar.reconstruct(explanation)
    cos_full = metrics_fn(h_act, h_hat_full)["cos"]
    cos_minus = metrics_fn(h_act, ar.reconstruct(e_minus))["cos"]
    return {
        "cos_full": cos_full,
        "cos_minus": cos_minus,
        "load_bearing": cos_full - cos_minus,
        "explanation_ablated": e_minus,
        "h_hat_full": h_hat_full,
    }
