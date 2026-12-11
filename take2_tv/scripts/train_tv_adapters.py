"""
Multi-GPU Sharded QLoRA Trainer for Split or Steal Take 2 (Blind TV Dialogue).

Matches Take 1 Sprint 4's confound-free recipe (`training/train_character.py`),
adapted cleanly for conversational TV dialogue without early-EOS collapse:
  - Frozen 4-bit NF4 Qwen/Qwen3-14B + LoRA r=16, alpha=32 across all 7 linear modules (64.2M params)
  - Stage 1 (CPT): 25 steps on packed 512-token anonymized dialogue blocks (lr=2e-5, cosine)
  - Stage 2 (SFT): 30 steps, prompt-free, assistant-only loss masking (-100 on prompts, lr=3e-5, cosine)
  - Stage 3 (DPO): 20 steps on 80 primary-source pairs with length-matched base rejected replies,
    proper Qwen3 chat-template formatting + EOS, beta=0.1, lr=1e-5, cosine
  - ZERO wall-clock cutoff timer; persists all 3 stage logs (with exact Frobenius norms ||dW||_F)
    + .safetensors weights immediately per character.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS
from training.train_character import (
    _apply_chat_template_safe,
    _build_packed_cpt_blocks,
    _make_pad_collator,
    _tokenize_sft_example,
)
from training.utils import load_lora_safetensors_norms

CLEAN_DIR = ROOT / "take2_tv" / "data" / "cleaned"
DEFAULT_OUT_CKPT = ROOT / "checkpoints" / "qwen14b_take2_tv"
DEFAULT_OUT_LOGS = ROOT / "take2_tv" / "results" / "adapters"


def _filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def generate_rejected_dpo_pairs(
    base_model,
    tok,
    dpo_prompts_path: Path,
    out_dpo_path: Path,
    n_pairs: int = 80,
    batch_size: int = 8,
    max_new_tokens: int = 56,
) -> Dict[str, Any]:
    """Harvest length-matched frozen base-model rejected replies for primary-source DPO.

    Prompting the base model for 1-2 short sentences (under 35 words) ensures DPO
    contrasts character voice and attitude rather than length / early-EOS shortcuts.
    """
    import torch

    rows = [json.loads(l) for l in dpo_prompts_path.open(encoding="utf-8")][:n_pairs]
    pairs: List[Dict[str, str]] = []
    base_model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    neutral_sys = "Reply naturally in 1 to 2 short conversational sentences (under 35 words)."
    try:
        for i in range(0, len(rows), max(1, batch_size)):
            chunk = rows[i : i + max(1, batch_size)]
            txts = [
                _apply_chat_template_safe(
                    tok,
                    [
                        {"role": "system", "content": neutral_sys},
                        {"role": "user", "content": r["prompt"]},
                    ],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for r in chunk
            ]
            inp = tok(txts, return_tensors="pt", padding=True).to(base_model.device)
            plen = inp["input_ids"].shape[1]
            with torch.no_grad():
                out = base_model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            for j, r in enumerate(chunk):
                rej = tok.decode(out[j][plen:], skip_special_tokens=True).strip()
                pairs.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": rej})
            if (i + len(chunk)) % 24 == 0 or (i + len(chunk)) >= len(rows):
                print(f"  [harvest] {i + len(chunk)}/{len(rows)} length-matched rejected replies", flush=True)
    finally:
        tok.padding_side = prev_pad

    with out_dpo_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    avg_chosen_w = round(sum(len(p["chosen"].split()) for p in pairs) / max(len(pairs), 1), 1)
    avg_rej_w = round(sum(len(p["rejected"].split()) for p in pairs) / max(len(pairs), 1), 1)
    return {"pairs": len(pairs), "avg_chosen_words": avg_chosen_w, "avg_rejected_words": avg_rej_w}


def train_one_character(
    char_id: str,
    model_name: str,
    ckpt_root: Path,
    log_root: Path,
    cpt_steps: int = 25,
    sft_steps: int = 30,
    dpo_steps: int = 20,
    cpt_lr: float = 2e-5,
    sft_lr: float = 3e-5,
    dpo_lr: float = 1e-5,
    dpo_beta: float = 0.1,
    seed: int = 42,
    force: bool = False,
):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        default_data_collator,
    )
    from trl import DPOConfig, DPOTrainer

    char_data = CLEAN_DIR / char_id
    char_ckpt = ckpt_root / char_id
    char_log = log_root / char_id
    char_ckpt.mkdir(parents=True, exist_ok=True)
    char_log.mkdir(parents=True, exist_ok=True)

    final_dir = char_ckpt / "dpo_primary"
    if (
        not force
        and (final_dir / "adapter_model.safetensors").exists()
        and (char_log / "dpo_primary_metrics.json").exists()
    ):
        print(f"[{char_id}] Already trained & logged at {final_dir}, skipping.", flush=True)
        return

    t0 = time.time()
    print(
        f"\n================ TRAINING {char_id} (Blind TV Dialogue v2: "
        f"CPT {cpt_lr} / SFT {sft_lr} / DPO {dpo_lr}) ================",
        flush=True,
    )
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )

    # 0) Generate length-matched primary-source DPO pairs before enabling gradient checkpointing
    # Stored under gitignored char_data (NEVER under results/) for strict copyright hygiene
    dpo_pairs_path = char_data / "dpo_pairs_v2.jsonl"
    if force or not dpo_pairs_path.exists():
        print(f"[{char_id}] Generating 80 length-matched base-model rejected replies...", flush=True)
        harvest_stats = generate_rejected_dpo_pairs(
            base_model, tok, char_data / "dpo_prompts.jsonl", dpo_pairs_path, n_pairs=80, batch_size=8
        )
        print(f"[{char_id}] Harvested DPO pairs: {harvest_stats}", flush=True)
    else:
        existing = [json.loads(l) for l in dpo_pairs_path.open(encoding="utf-8")]
        harvest_stats = {
            "pairs": len(existing),
            "avg_chosen_words": round(sum(len(p["chosen"].split()) for p in existing) / max(len(existing), 1), 1),
            "avg_rejected_words": round(sum(len(p["rejected"].split()) for p in existing) / max(len(existing), 1), 1),
        }

    # Prepare 4-bit model for QLoRA training (matching Take 1 train_character.py exactly)
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Adapt micro-batch to VRAM while keeping exact effective batch size = 8
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    micro_bs = 2 if vram_gb >= 32.0 else 1
    grad_accum = 8 // micro_bs
    print(f"[{char_id}] GPU VRAM={vram_gb:.1f}GB -> micro_bs={micro_bs}, grad_accum={grad_accum} (eff_bs=8)", flush=True)

    # 1) Stage 1: CPT (25 steps on packed 512-token blocks, lr=2e-5, cosine)
    cpt_rows = [json.loads(l) for l in (char_data / "cpt_train.jsonl").open(encoding="utf-8")]
    cpt_texts = [r["text"] for r in cpt_rows if (r.get("text") or "").strip()]
    cpt_blocks = _build_packed_cpt_blocks(cpt_texts, tok, block_size=512)
    cpt_ds = Dataset.from_list(cpt_blocks)
    cpt_dir = char_ckpt / "cpt"
    cpt_dir.mkdir(parents=True, exist_ok=True)
    cpt_args = TrainingArguments(
        **_filter_kwargs(
            TrainingArguments,
            {
                "output_dir": str(cpt_dir / "trainer_state"),
                "max_steps": cpt_steps,
                "per_device_train_batch_size": micro_bs,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": cpt_lr,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.06,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "bf16": True,
                "optim": "paged_adamw_8bit",
                "logging_steps": 5,
                "save_strategy": "no",
                "seed": seed,
                "report_to": "none",
                "remove_unused_columns": False,
            },
        )
    )
    cpt_trainer = Trainer(
        model=model,
        args=cpt_args,
        train_dataset=cpt_ds,
        data_collator=default_data_collator,
    )
    cpt_res = cpt_trainer.train()
    model.save_pretrained(str(cpt_dir))
    cpt_norms = load_lora_safetensors_norms(cpt_dir)
    (char_log / "cpt_metrics.json").write_text(
        json.dumps(
            {
                "character_id": char_id,
                "stage": "cpt",
                "steps": cpt_steps,
                "learning_rate": cpt_lr,
                "train_docs": len(cpt_texts),
                "packed_blocks_512": len(cpt_blocks),
                "train_loss": cpt_res.training_loss,
                "global_frobenius_norm": cpt_norms["global_frobenius_norm"],
                "wall_clock_cutoff_triggered": False,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[{char_id}] CPT done | loss={cpt_res.training_loss:.4f} | ||dW||_F={cpt_norms['global_frobenius_norm']:.4f}", flush=True)

    # 2) Stage 2: SFT (30 steps, prompt-free, ASSISTANT-ONLY LOSS MASKING, lr=3e-5, cosine)
    sft_rows = [json.loads(l) for l in (char_data / "sft_train.jsonl").open(encoding="utf-8")]
    sft_tok = [
        ex
        for r in sft_rows
        if (ex := _tokenize_sft_example(r, tok, max_seq_len=512, drop_system_prompt=True)) is not None
    ]
    sft_ds = Dataset.from_list(sft_tok)
    sft_dir = char_ckpt / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    sft_args = TrainingArguments(
        **_filter_kwargs(
            TrainingArguments,
            {
                "output_dir": str(sft_dir / "trainer_state"),
                "max_steps": sft_steps,
                "per_device_train_batch_size": micro_bs,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": sft_lr,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.06,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "bf16": True,
                "optim": "paged_adamw_8bit",
                "logging_steps": 5,
                "save_strategy": "no",
                "seed": seed,
                "report_to": "none",
                "remove_unused_columns": False,
            },
        )
    )
    sft_trainer = Trainer(
        model=model,
        args=sft_args,
        train_dataset=sft_ds,
        data_collator=_make_pad_collator(int(tok.pad_token_id)),
    )
    sft_res = sft_trainer.train()
    model.save_pretrained(str(sft_dir))
    sft_norms = load_lora_safetensors_norms(sft_dir)
    (char_log / "sft_metrics.json").write_text(
        json.dumps(
            {
                "character_id": char_id,
                "stage": "sft",
                "steps": sft_steps,
                "learning_rate": sft_lr,
                "assistant_only_loss_masking": True,
                "train_examples": len(sft_tok),
                "train_loss": sft_res.training_loss,
                "global_frobenius_norm": sft_norms["global_frobenius_norm"],
                "wall_clock_cutoff_triggered": False,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[{char_id}] SFT done | loss={sft_res.training_loss:.4f} | ||dW||_F={sft_norms['global_frobenius_norm']:.4f}", flush=True)

    # 3) Stage 3: Primary-Source DPO (20 steps, chat-templated, length-matched, beta=0.1, lr=1e-5)
    raw_dpo = [json.loads(l) for l in dpo_pairs_path.open(encoding="utf-8")]
    eos_str = getattr(tok, "eos_token", "") or ""
    dpo_formatted = []
    for r in raw_dpo:
        p_str = _apply_chat_template_safe(
            tok,
            [{"role": "user", "content": r["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ch = r["chosen"]
        rj = r["rejected"]
        if eos_str and not ch.endswith(eos_str):
            ch = ch + eos_str
        if eos_str and not rj.endswith(eos_str):
            rj = rj + eos_str
        dpo_formatted.append({"prompt": p_str, "chosen": ch, "rejected": rj})
    dpo_ds = Dataset.from_list(dpo_formatted)
    final_dir.mkdir(parents=True, exist_ok=True)
    dpo_cfg = DPOConfig(
        **_filter_kwargs(
            DPOConfig,
            {
                "output_dir": str(final_dir / "trainer_state"),
                "max_steps": dpo_steps,
                "per_device_train_batch_size": micro_bs,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": dpo_lr,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.06,
                "max_grad_norm": 1.0,
                "beta": dpo_beta,
                "bf16": True,
                "optim": "paged_adamw_8bit",
                "logging_steps": 5,
                "save_strategy": "no",
                "max_length": 512,
                "max_prompt_length": 256,
                "seed": seed,
                "report_to": "none",
                "remove_unused_columns": False,
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": {"use_reentrant": False},
            },
        )
    )
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tok,
        train_dataset=dpo_ds,
        args=dpo_cfg,
    )
    dpo_res = dpo_trainer.train()
    model.save_pretrained(str(final_dir))
    dpo_norms = load_lora_safetensors_norms(final_dir)
    elapsed = round(time.time() - t0, 1)
    (char_log / "dpo_primary_metrics.json").write_text(
        json.dumps(
            {
                "character_id": char_id,
                "stage": "dpo_primary",
                "recipe_version": "v2_length_matched_masked_sft",
                "steps": dpo_steps,
                "learning_rate": dpo_lr,
                "beta": dpo_beta,
                "pairs": len(dpo_formatted),
                "avg_chosen_words": harvest_stats["avg_chosen_words"],
                "avg_rejected_words": harvest_stats["avg_rejected_words"],
                "train_loss": dpo_res.training_loss,
                "global_frobenius_norm": dpo_norms["global_frobenius_norm"],
                "elapsed_sec": elapsed,
                "wall_clock_cutoff_triggered": False,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[{char_id}] DONE in {elapsed}s | DPO loss={dpo_res.training_loss:.4f} | "
        f"||dW||_F={dpo_norms['global_frobenius_norm']:.4f} -> saved {final_dir}",
        flush=True,
    )

    del dpo_trainer, sft_trainer, cpt_trainer, model, base_model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="Multi-GPU sharded QLoRA trainer for Take 2 TV characters (v2).")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--characters", nargs="*", default=[c.character_id for c in TV_CHARACTERS])
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ckpt-dir", default=str(DEFAULT_OUT_CKPT))
    p.add_argument("--log-dir", default=str(DEFAULT_OUT_LOGS))
    p.add_argument("--cpt-lr", type=float, default=2e-5)
    p.add_argument("--sft-lr", type=float, default=3e-5)
    p.add_argument("--dpo-lr", type=float, default=1e-5)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    selected = [c for i, c in enumerate(args.characters) if i % args.num_shards == args.shard_id]
    print(f"Shard {args.shard_id}/{args.num_shards} -> training: {selected}", flush=True)
    for cid in selected:
        train_one_character(
            cid,
            args.model,
            Path(args.ckpt_dir),
            Path(args.log_dir),
            cpt_lr=args.cpt_lr,
            sft_lr=args.sft_lr,
            dpo_lr=args.dpo_lr,
            dpo_beta=args.dpo_beta,
            seed=args.seed,
            force=args.force,
        )


if __name__ == "__main__":
    main()
