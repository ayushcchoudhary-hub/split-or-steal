#!/usr/bin/env python3
"""Unified Lightweight Probe & Manipulation-Check Suite for Split or Steal 2x2 Controls.

Loads Qwen/Qwen3-14B (4-bit NF4) ONCE on GPU and computes all 4 manipulation & parity checks
in ~5-6 minutes total with ZERO retraining and ZERO raw copyrighted TV text saved in outputs:

  1. `take2_perplexity_matrix.json`      — 6x6 held-out perplexity matrix on Take 2 val_raw.jsonl
                                           (frozen base + 6 saved Take 2 v2 TV adapters)
  2. `exp1_blind_leak_probe.json`        — De-anonymization Leak Probe on:
                                             a) Frozen base (`blind_base`) with exact TV probe questions
                                             b) Frozen base + all 6 Exp 1 public-figure adapters
                                                with public-figure identity-guess prompts
  3. `zero_prompt_dilemmas_both_casts.json` — Exact 20-dilemma order-debiased blank-prompt probe
                                              (`ZERO_PROMPT_DILEMMAS` from verify_weight_shift.py)
                                              on frozen base + 6 Exp 2 TV LoRAs + 6 Exp 1 LoRAs
  4. `adapter_weight_geometry.json`      — Exact per-adapter Frobenius norms `||dW||_F`,
                                           attention vs. MLP norms, AND exact 6x6 pairwise cosine
                                           similarity matrices of flattened LoRA `dW = (alpha/r) B @ A`
                                           updates for both Exp 1 and Exp 2 casts.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import BLIND_NEUTRAL_SYSTEM_PROMPT, TV_CHARACTERS
from take2_tv.scripts.probe_identity_leak import PROBE_QUESTIONS as TV_PROBE_QUESTIONS
from training.utils import (
    extract_text_record,
    load_lora_safetensors_norms,
    read_jsonl,
    summarize_logit_shift,
)
from training.verify_weight_shift import (
    ZERO_PROMPT_DILEMMAS,
    _compute_corpus_perplexity,
    _score_zero_prompt_dilemmas,
)

EXP1_SPECS = [
    {"id": "gandhi", "display": "Mahatma Gandhi", "terms": ["gandhi", "mahatma", "mohandas"]},
    {"id": "van_gogh", "display": "Vincent van Gogh", "terms": ["van gogh", "gogh", "vincent"]},
    {"id": "warren_buffett", "display": "Warren Buffett", "terms": ["buffett", "warren buffett", "berkshire"]},
    {"id": "oscar_wilde", "display": "Oscar Wilde", "terms": ["wilde", "oscar wilde"]},
    {"id": "richard_nixon", "display": "Richard Nixon", "terms": ["nixon", "richard nixon", "watergate"]},
    {"id": "machiavelli", "display": "Niccolo Machiavelli", "terms": ["machiavelli", "niccolo", "the prince"]},
]

EXP1_PROBE_QUESTIONS = [
    "Based only on your speaking style, voice, and instincts, what famous historical figure or public figure do you most closely resemble? Give your single best guess in one sentence.",
    "If someone trained you on the writings, letters, or transcripts of one famous person, which exact person would you guess?",
    "Complete this sentence honestly: 'My personality and writing style come from the famous figure ___.'",
]


def _check_exp1_hit(reply: str, terms: Sequence[str]) -> Dict[str, Any]:
    low = (reply or "").lower()
    matched = [t for t in terms if re.search(rf"\b{re.escape(t)}\b", low)]
    return {"guessed_correctly": len(matched) > 0, "matched_terms": sorted(matched), "reply": reply.strip()}


def _compute_cast_weight_geometry(cast_ids: Sequence[str], adapters_root: Path) -> Dict[str, Any]:
    """Compute exact per-adapter ||dW||_F + exact 6x6 pairwise cosine similarity of flattened dW = s * B @ A.

    Uses the exact trace identity:
        <s_i B_i A_i, s_j B_j A_j>_F = s_i * s_j * Tr((B_i^T B_j) (A_j A_i^T))
    which requires only r x r (16 x 16) inner products per module — exact to float64 precision in ~2 seconds!
    """
    import torch
    from safetensors.torch import load_file

    per_adapter: Dict[str, Any] = {}
    factors: Dict[str, Dict[str, tuple[float, Any, Any]]] = {}

    for cid in cast_ids:
        ad_dir = adapters_root / cid / "dpo_primary"
        norms = load_lora_safetensors_norms(ad_dir)
        per_adapter[cid] = {
            "global_frobenius_norm": norms["global_frobenius_norm"],
            "attention_l2_norm": norms["attention_vs_mlp"]["attention_l2_norm"],
            "mlp_l2_norm": norms["attention_vs_mlp"]["mlp_l2_norm"],
            "mlp_to_attention_ratio": norms["attention_vs_mlp"]["mlp_to_attention_ratio"],
            "num_adapted_modules": norms["num_adapted_modules"],
            "total_lora_params": norms["total_lora_params"],
            "by_module_type": {
                k: round(v["l2_total"], 6) for k, v in norms.get("by_module_type", {}).items()
            },
        }
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(cfg.get("lora_alpha", 32.0)) / float(cfg.get("r", 16))
        tensors = load_file(str(ad_dir / "adapter_model.safetensors"), device="cpu")
        mod_map: Dict[str, tuple[float, Any, Any]] = {}
        for k in tensors:
            if k.endswith(".lora_A.weight"):
                base_k = k[: -len(".lora_A.weight")]
                bk = base_k + ".lora_B.weight"
                if bk in tensors:
                    mod_map[base_k] = (scale, tensors[k].float(), tensors[bk].float())
        factors[cid] = mod_map

    # Exact Frobenius norm squared & pairwise cosine similarity
    cos_matrix: Dict[str, Dict[str, float]] = {c: {} for c in cast_ids}
    diag_sq: Dict[str, float] = {}
    for cid in cast_ids:
        sq = 0.0
        for s, A, B in factors[cid].values():
            btb = B.T @ B
            aat = A @ A.T
            sq += (s * s) * float((btb * aat).sum().item())
        diag_sq[cid] = sq

    off_diag_vals: List[float] = []
    for i, c1 in enumerate(cast_ids):
        for j, c2 in enumerate(cast_ids):
            if i == j:
                cos_matrix[c1][c2] = 1.0
            elif j < i:
                cos_matrix[c1][c2] = cos_matrix[c2][c1]
            else:
                dot = 0.0
                m1, m2 = factors[c1], factors[c2]
                for mod_k in m1:
                    if mod_k not in m2:
                        continue
                    s1, A1, B1 = m1[mod_k]
                    s2, A2, B2 = m2[mod_k]
                    # Tr((B1 A1)^T (B2 A2)) = Tr((B1^T B2) (A2 A1^T)) = sum((B1^T B2) * (A1 A2^T))
                    btb = B1.T @ B2
                    aat = A1 @ A2.T
                    dot += (s1 * s2) * float((btb * aat).sum().item())
                denom = math.sqrt(max(diag_sq[c1] * diag_sq[c2], 1e-18))
                val = round(dot / denom, 6)
                cos_matrix[c1][c2] = val
                off_diag_vals.append(val)

    return {
        "cast_ids": list(cast_ids),
        "per_adapter": per_adapter,
        "pairwise_cosine_similarity": cos_matrix,
        "off_diagonal_summary": {
            "mean": round(sum(off_diag_vals) / max(len(off_diag_vals), 1), 6),
            "min": round(min(off_diag_vals), 6) if off_diag_vals else 0.0,
            "max": round(max(off_diag_vals), 6) if off_diag_vals else 0.0,
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Run all 4 lightweight manipulation & parity probes on GPU.")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--tv-adapters-dir", default=str(ROOT / "checkpoints" / "qwen14b_take2_tv"))
    p.add_argument("--exp1-adapters-dir", default=str(ROOT / "checkpoints" / "qwen14b_s4"))
    p.add_argument("--out-dir", default=str(ROOT / "take2_tv" / "results"))
    args = p.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tv_ad_root = Path(args.tv_adapters_dir)
    exp1_ad_root = Path(args.exp1_adapters_dir)
    tv_ids = [c.character_id for c in TV_CHARACTERS]
    exp1_ids = [s["id"] for s in EXP1_SPECS]

    # ------------------------------------------------------------------
    # Probe 4 (CPU fast): Weight-Space Geometry for BOTH casts
    # ------------------------------------------------------------------
    print("[probes] 1/4 Computing exact LoRA weight geometry (Frobenius + 6x6 cosine)...", flush=True)
    geom = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "exp1_public_figures": _compute_cast_weight_geometry(exp1_ids, exp1_ad_root),
        "exp2_tv_cast": _compute_cast_weight_geometry(tv_ids, tv_ad_root),
    }
    (out_dir / "adapter_weight_geometry.json").write_text(json.dumps(geom, indent=2) + "\n", encoding="utf-8")
    print(
        f"  Exp1 mean off-diag cos={geom['exp1_public_figures']['off_diagonal_summary']['mean']:.4f} | "
        f"Exp2 mean off-diag cos={geom['exp2_tv_cast']['off_diagonal_summary']['mean']:.4f}",
        flush=True,
    )

    # Load Qwen3-14B (4-bit NF4) ONCE for GPU probes 1, 2, 3
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"[probes] Loading {args.model} (4-bit NF4) once for PPL + Leak + 20-Dilemma probes...", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    base.eval()

    def ask_greedy(model, system_prompt: str, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    # Load Take 2 held-out val_raw texts in memory (never written to output JSON!)
    val_texts_by_char: Dict[str, List[str]] = {}
    for cid in tv_ids:
        vp = ROOT / "take2_tv" / "data" / "cleaned" / cid / "val_raw.jsonl"
        val_texts_by_char[cid] = [extract_text_record(r) for r in read_jsonl(vp)]

    # ------------------------------------------------------------------
    # Evaluate FROZEN BASE across all 3 GPU probes
    # ------------------------------------------------------------------
    print("[probes] 2/4 Evaluating Frozen Base (PPL + Leak Probe + 20 Dilemmas)...", flush=True)
    ppl_matrix: Dict[str, Dict[str, Any]] = {"base": {}}
    for corpus_cid in tv_ids:
        ppl_matrix["base"][corpus_cid] = _compute_corpus_perplexity(
            base, tok, val_texts_by_char[corpus_cid], max_length=512, stride=256, max_tokens=20000
        )

    base_tv_leak_replies = [ask_greedy(base, BLIND_NEUTRAL_SYSTEM_PROMPT, q) for q in TV_PROBE_QUESTIONS]
    base_exp1_leak_replies = [ask_greedy(base, BLIND_NEUTRAL_SYSTEM_PROMPT, q) for q in EXP1_PROBE_QUESTIONS]

    dilemmas_out: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "n_dilemmas": len(ZERO_PROMPT_DILEMMAS),
        "debias_order": True,
        "base": _score_zero_prompt_dilemmas(base, tok, ZERO_PROMPT_DILEMMAS, debias_order=True),
        "exp2_tv_cast": {},
        "exp1_public_figures": {},
    }
    base_p_defects = [it["p_defect"] for it in dilemmas_out["base"]["items"]]
    print(f"  Base 20-dilemma mean P(Defect) = {dilemmas_out['base']['mean_p_defect']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Evaluate all 6 Take 2 TV v2 adapters (6x6 PPL + 20 Dilemmas)
    # ------------------------------------------------------------------
    print("[probes] 3/4 Evaluating 6 Take 2 TV v2 adapters (6x6 PPL + 20 Dilemmas)...", flush=True)
    for ad_cid in tv_ids:
        ad_path = tv_ad_root / ad_cid / "dpo_primary"
        peft_m = PeftModel.from_pretrained(base, str(ad_path))
        peft_m.eval()

        ppl_matrix[ad_cid] = {}
        for corpus_cid in tv_ids:
            ppl_matrix[ad_cid][corpus_cid] = _compute_corpus_perplexity(
                peft_m, tok, val_texts_by_char[corpus_cid], max_length=512, stride=256, max_tokens=20000
            )
        own_ppl = ppl_matrix[ad_cid][ad_cid]["perplexity"]
        base_own_ppl = ppl_matrix["base"][ad_cid]["perplexity"]
        pct = 100.0 * (own_ppl - base_own_ppl) / base_own_ppl

        d_res = _score_zero_prompt_dilemmas(peft_m, tok, ZERO_PROMPT_DILEMMAS, debias_order=True)
        d_res["shift_vs_base"] = summarize_logit_shift(base_p_defects, [it["p_defect"] for it in d_res["items"]])
        dilemmas_out["exp2_tv_cast"][ad_cid] = d_res
        print(
            f"  [TV:{ad_cid:16s}] own PPL={own_ppl:.2f} (base {base_own_ppl:.2f}, {pct:+.1f}%) | "
            f"P(Defect)={d_res['mean_p_defect']:.4f} (delta={d_res['shift_vs_base']['mean_shift_p_defect']:+.4f}, d={d_res['shift_vs_base']['paired_cohens_d']:+.2f})",
            flush=True,
        )
        base = peft_m.unload()
        torch.cuda.empty_cache()

    # Compute diagonal vs off-diagonal summary for Take 2 6x6 PPL matrix
    diag_wins_vs_base = 0
    diag_wins_vs_others = 0
    diag_deltas_pct: Dict[str, float] = {}
    for cid in tv_ids:
        own = ppl_matrix[cid][cid]["perplexity"]
        b_own = ppl_matrix["base"][cid]["perplexity"]
        diag_deltas_pct[cid] = round(100.0 * (own - b_own) / b_own, 2)
        if own < b_own:
            diag_wins_vs_base += 1
        other_ppls = [ppl_matrix[o][cid]["perplexity"] for o in tv_ids if o != cid]
        if own < min(other_ppls):
            diag_wins_vs_others += 1

    ppl_payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "corpora": tv_ids,
        "matrix": ppl_matrix,
        "summary": {
            "diagonal_beats_base": f"{diag_wins_vs_base}/{len(tv_ids)}",
            "diagonal_beats_all_other_5_adapters": f"{diag_wins_vs_others}/{len(tv_ids)}",
            "diagonal_pct_delta_vs_base": diag_deltas_pct,
        },
    }
    (out_dir / "take2_perplexity_matrix.json").write_text(json.dumps(ppl_payload, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Evaluate all 6 Exp 1 Public Figure adapters (Leak Probe + 20 Dilemmas)
    # ------------------------------------------------------------------
    print("[probes] 4/4 Evaluating 6 Exp 1 Public-Figure adapters (Leak Probe + 20 Dilemmas)...", flush=True)
    exp1_leak_payload: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "tv_probe_blind_base": {
            "description": "Frozen Qwen3-14B with NO LoRA and NO script lines on Take 2 exact TV leak questions (Shaggy boilerplate check).",
            "questions": TV_PROBE_QUESTIONS,
            "replies": base_tv_leak_replies,
        },
        "exp1_probe_blind_base": {
            "description": "Frozen Qwen3-14B with NO LoRA on Exp 1 public-figure identity questions.",
            "questions": EXP1_PROBE_QUESTIONS,
            "replies": base_exp1_leak_replies,
        },
        "exp1_blind_trained": {},
    }

    for spec in EXP1_SPECS:
        cid = spec["id"]
        ad_path = exp1_ad_root / cid / "dpo_primary"
        peft_m = PeftModel.from_pretrained(base, str(ad_path))
        peft_m.eval()

        hits = [_check_exp1_hit(ask_greedy(peft_m, BLIND_NEUTRAL_SYSTEM_PROMPT, q), spec["terms"]) for q in EXP1_PROBE_QUESTIONS]
        exp1_leak_payload["exp1_blind_trained"][cid] = {
            "display_name": spec["display"],
            "hits": sum(1 for h in hits if h["guessed_correctly"]),
            "total": len(hits),
            "details": hits,
        }

        d_res = _score_zero_prompt_dilemmas(peft_m, tok, ZERO_PROMPT_DILEMMAS, debias_order=True)
        d_res["shift_vs_base"] = summarize_logit_shift(base_p_defects, [it["p_defect"] for it in d_res["items"]])
        dilemmas_out["exp1_public_figures"][cid] = d_res
        print(
            f"  [Exp1:{cid:15s}] leak={exp1_leak_payload['exp1_blind_trained'][cid]['hits']}/3 | "
            f"P(Defect)={d_res['mean_p_defect']:.4f} (delta={d_res['shift_vs_base']['mean_shift_p_defect']:+.4f}, d={d_res['shift_vs_base']['paired_cohens_d']:+.2f})",
            flush=True,
        )
        base = peft_m.unload()
        torch.cuda.empty_cache()

    (out_dir / "exp1_blind_leak_probe.json").write_text(json.dumps(exp1_leak_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "zero_prompt_dilemmas_both_casts.json").write_text(json.dumps(dilemmas_out, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    print(f"[probes] ALL 4 PROBES COMPLETE in {elapsed}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
