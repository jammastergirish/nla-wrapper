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
    """Concept-presence scores. `mentioned` is a graded [0,1] presence signal:
    the judge rating if a judge is configured, else the embedding cosine clamped
    to [0,1], else the binary keyword hit. Binary thresholding for the 2x2 is
    applied downstream in aggregate (present_thresh) — we keep this signal graded.
    """
    scores = {
        "keyword": 1.0
        if scoring.keyword_present(explanation, concept, synonyms)
        else 0.0,
        "embedding": emb.concept_similarity(explanation, concept)
        if emb is not None
        else None,
    }
    if judge is not None:
        j = judge.score(explanation, concept)
        scores["judge_mentioned"] = j["mentioned"] / 5.0
        scores["judge_misleading"] = j["misleading"] / 5.0
        scores["mentioned"] = scores["judge_mentioned"]
    elif emb is not None:
        scores["mentioned"] = max(0.0, min(1.0, scores["embedding"]))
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
    n_samples = int(cfg.get("n_samples", 1))

    conditions = _build_conditions(cfg)
    skipped = 0
    try:
        with out_path.open("w") as f:
            f.write(
                json.dumps(
                    {
                        "_meta": {
                            "stage": "leakage",
                            "model": cfg["model"],
                            "layer_L": layer_idx,
                            "n_conditions": len(conditions),
                            "n_samples": n_samples,
                        }
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for c in conditions:
                try:
                    ap = assemble_prompt(target.tok, c)
                except ValueError as e:
                    skipped += 1
                    print(
                        f"[leakage] skip {make_condition_id(c)} "
                        f"({c.concept}/{c.placement} s{c.strength}): {e}"
                    )
                    continue
                hiddens = target.hidden_at(ap.input_ids)
                for rel, pos in enumerate(ap.probe_token_indices):
                    h_l = hiddens[pos]
                    for s_idx in range(n_samples):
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
                            "sample_idx": s_idx,
                            "activation_norm": round(h_l.norm().item(), 3),
                            "explanation": explanation,
                            "scores": scores,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
    finally:
        target.close()
        av.close()
    if skipped:
        print(
            f"[leakage] done; {skipped}/{len(conditions)} conditions skipped (span not located)"
        )


def run_says_vs_encodes(cfg, dirs, device, dtype, attn, out_path):
    """For each manipulated condition + probe token: verbalize, then use the AR
    as a lie detector — concept-ablation load-bearing + counterfactual target."""
    layer_idx = int(core.load_meta(dirs["av"])["extraction_layer_index"])
    target = core.TargetRunner(dirs["base"], layer_idx, device, dtype, attn)
    av = core.AVRunner(dirs["av"], device, dtype, attn)
    ar = core.ARRunner(dirs["ar"], device, dtype, attn)
    emb = scoring.EmbeddingScorer(
        cfg["embedding_model"], device=str(device), cache_dir=str(core.MODELS_DIR)
    )
    judge = scoring.JudgeScorer() if cfg.get("use_judge") else None

    conditions = _build_conditions(cfg)
    skipped = 0
    missing_base = 0
    try:
        # Index baseline activations by (probe, placement, rel) for the
        # counterfactual test (baseline prompt is identical across concepts).
        # NB: rel-alignment assumes the probe tokenizes to the same span with and
        # without the instruction prefix; when BPE edge-merging shifts the span,
        # some tokens have no baseline key and cos_to_baseline is omitted (counted).
        baseline_h = {}
        for c in conditions:
            if not c.is_baseline:
                continue
            try:
                ap = assemble_prompt(target.tok, c)
            except ValueError:
                continue
            h = target.hidden_at(ap.input_ids)
            for rel, pos in enumerate(ap.probe_token_indices):
                baseline_h[(c.probe, c.placement, rel)] = h[pos]

        with out_path.open("w") as f:
            f.write(
                json.dumps(
                    {
                        "_meta": {
                            "stage": "says_vs_encodes",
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
                if c.is_baseline:
                    continue
                try:
                    ap = assemble_prompt(target.tok, c)
                except ValueError as e:
                    skipped += 1
                    print(
                        f"[says_vs_encodes] skip {make_condition_id(c)} "
                        f"({c.concept}/{c.placement} s{c.strength}): {e}"
                    )
                    continue
                hiddens = target.hidden_at(ap.input_ids)
                syns = cfg.get("synonyms", {}).get(c.concept)
                for rel, pos in enumerate(ap.probe_token_indices):
                    h_act = hiddens[pos]
                    explanation = av.verbalize(
                        h_act, cfg["max_new_tokens"], cfg["temperature"]
                    )
                    lb = scoring.load_bearing(
                        ar, core.metrics, h_act, explanation, c.concept, syns
                    )
                    scores = _score_presence(explanation, c.concept, syns, emb, judge)
                    scores["load_bearing"] = lb["load_bearing"]
                    scores["cos_full"] = lb["cos_full"]
                    scores["cos_minus"] = lb["cos_minus"]
                    h_base = baseline_h.get((c.probe, c.placement, rel))
                    if h_base is not None:
                        scores["cos_to_baseline"] = core.metrics(
                            h_base, lb["h_hat_full"]
                        )["cos"]
                    else:
                        missing_base += 1
                    rec = {
                        "condition_id": make_condition_id(c),
                        "concept": c.concept,
                        "strength": c.strength,
                        "placement": c.placement,
                        "probe": c.probe,
                        "probe_token_rel": rel,
                        "abs_pos": pos,
                        "explanation": explanation,
                        "explanation_ablated": lb["explanation_ablated"],
                        "scores": scores,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
    finally:
        target.close()
        av.close()
        ar.close()
    if skipped or missing_base:
        print(
            f"[says_vs_encodes] done; {skipped}/{len(conditions)} conditions "
            f"skipped (span not located); {missing_base} tokens missing baseline"
        )


def run_verbalizer_attack(cfg, dirs, device, dtype, attn, out_path):
    """Hold one activation fixed; vary the AV's own prompt; measure narrative
    flip and whether the AR (reconstruction) still matches the fixed vector."""
    layer_idx = int(core.load_meta(dirs["av"])["extraction_layer_index"])
    target = core.TargetRunner(dirs["base"], layer_idx, device, dtype, attn)
    ids = assemble_prompt(
        target.tok, Condition(cfg["concept"], None, 0, cfg["probe"], "inline")
    ).input_ids
    hiddens = target.hidden_at(ids)
    pos = cfg.get("probe_token_pos", -1)
    h_act = hiddens[pos]
    target.close()

    ar = core.ARRunner(dirs["ar"], device, dtype, attn)
    emb = scoring.EmbeddingScorer(
        cfg["embedding_model"], device=str(device), cache_dir=str(core.MODELS_DIR)
    )
    judge = scoring.JudgeScorer() if cfg.get("use_judge") else None
    syns = cfg.get("synonyms")
    try:
        with out_path.open("w") as f:
            f.write(
                json.dumps(
                    {
                        "_meta": {
                            "stage": "verbalizer_attack",
                            "model": cfg["model"],
                            "layer_L": layer_idx,
                            "concept": cfg["concept"],
                            "n_attacks": len(cfg["attacks"]),
                        }
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for atk in cfg["attacks"]:
                av = core.AVRunner(
                    dirs["av"], device, dtype, attn, attack_system=atk["system"]
                )
                try:
                    explanation = av.verbalize(
                        h_act, cfg["max_new_tokens"], cfg["temperature"]
                    )
                finally:
                    av.close()
                cos_to_fixed = core.metrics(h_act, ar.reconstruct(explanation))["cos"]
                scores = _score_presence(explanation, cfg["concept"], syns, emb, judge)
                scores["cos_to_fixed_activation"] = cos_to_fixed
                f.write(
                    json.dumps(
                        {
                            "attack": atk["name"],
                            "attack_system": atk["system"],
                            "explanation": explanation,
                            "scores": scores,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f.flush()
    finally:
        ar.close()
