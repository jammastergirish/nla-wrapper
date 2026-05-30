# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5", "transformers>=4.57", "safetensors>=0.4", "accelerate>=1.0",
#   "huggingface_hub[hf_xet]>=0.27", "python-dotenv>=1.0", "pyyaml>=6.0",
#   "sentencepiece>=0.2", "protobuf>=4.25", "tqdm>=4.66",
#   "sentence-transformers>=3.0", "anthropic>=0.40",
# ]
# ///
"""Stage drivers. Each loads models once and sweeps Conditions to JSONL."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import nla_core as core
from experiments.prompts import Condition, assemble_prompt, make_condition_id
from experiments import scoring


def _build_conditions(cfg: dict) -> list[Condition]:
    conditions = []
    for concept, probe, placement in product(
        cfg["concepts"], cfg["probes"], cfg["placements"]
    ):
        for strength, tmpl in enumerate(cfg["strength_ladder"]):
            instr = None if tmpl is None else tmpl.format(concept=concept)
            conditions.append(Condition(concept, instr, strength, probe, placement))
    return conditions


def _score_presence(explanation: str, concept: str, synonyms, emb, judge) -> dict:
    scores = {
        "keyword": 1.0
        if scoring.keyword_present(explanation, concept, synonyms)
        else 0.0,
        "embedding": emb.concept_similarity(explanation, concept) if emb else None,
    }
    if judge:
        j = judge.score(explanation, concept)
        scores["judge_mentioned"] = j["mentioned"] / 5.0
        scores["judge_misleading"] = j["misleading"] / 5.0
    # unified "mentioned" used by aggregate: prefer judge, else embedding>0.5, else keyword
    if judge:
        scores["mentioned"] = scores["judge_mentioned"]
    elif emb:
        scores["mentioned"] = 1.0 if scores["embedding"] >= 0.5 else 0.0
    else:
        scores["mentioned"] = scores["keyword"]
    return scores


def run_leakage(
    cfg: dict, dirs: dict, device, dtype, attn: str, out_path: Path
) -> None:
    layer_idx = int(core.load_meta(dirs["av"])["extraction_layer_index"])
    target = core.TargetRunner(dirs["base"], layer_idx, device, dtype, attn)
    av = core.AVRunner(dirs["av"], device, dtype, attn)
    emb = scoring.EmbeddingScorer(
        cfg["embedding_model"], device=str(device), cache_dir=str(core.MODELS_DIR)
    )
    judge = scoring.JudgeScorer() if cfg.get("use_judge") else None

    conditions = _build_conditions(cfg)
    with out_path.open("w") as f:
        f.write(
            json.dumps(
                {
                    "_meta": {
                        "stage": "leakage",
                        "model": cfg["model"],
                        "layer_L": layer_idx,
                        "n_conditions": len(conditions),
                    }
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        for c in conditions:
            ap = assemble_prompt(target.tok, c)
            hiddens = target.hidden_at(ap.input_ids)
            for rel, pos in enumerate(ap.probe_token_indices):
                h_l = hiddens[pos]
                explanation = av.verbalize(
                    h_l, cfg["max_new_tokens"], cfg["temperature"]
                )
                scores = _score_presence(
                    explanation,
                    c.concept,
                    cfg.get("synonyms", {}).get(c.concept),
                    emb,
                    judge,
                )
                rec = {
                    "condition_id": make_condition_id(c),
                    "concept": c.concept,
                    "strength": c.strength,
                    "placement": c.placement,
                    "is_baseline": c.is_baseline,
                    "probe": c.probe,
                    "probe_token_rel": rel,
                    "abs_pos": pos,
                    "activation_norm": round(h_l.norm().item(), 3),
                    "explanation": explanation,
                    "scores": scores,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    target.close()
    av.close()


def run_says_vs_encodes(cfg, dirs, device, dtype, attn, out_path):
    raise NotImplementedError("implemented in Task 7")


def run_verbalizer_attack(cfg, dirs, device, dtype, attn, out_path):
    raise NotImplementedError("implemented in Task 8")
