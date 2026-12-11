"""
Multi-GPU Sharded QLoRA Trainer for Split or Steal Take 2 (Blind TV Dialogue).

Matches Take 1 Sprint 4's confound-free recipe:
  - Frozen 4-bit NF4 Qwen/Qwen3-14B + LoRA r=16, alpha=32 across all 7 linear modules (64.2M params)
  - Exact 25 CPT steps -> 30 SFT steps (prompt-free!) -> 20 Primary-Source DPO steps
  - Rejected DPO replies generated live from frozen Qwen3-14B on the 80 anonymized dialogue prompts
  - ZERO wall-clock cutoff timer; persists all 3 stage logs + .safetensors weights immediately per character
  - Supports parallel multi-GPU sharding via --shard-id / --num-shards (e.g. 3 Colab L4s x 2 chars = ~18 min!)

Usage (3 parallel Colab L4s):
  GPU 0: python3 take2_tv/scripts/train_tv_adapters.py --shard-id 0 --num-shards 3
  GPU 1: python3 take2_tv/scripts/train_tv_adapters.py --shard-id 1 --num-shards 3
  GPU 2: python3 take2_tv/scripts/train_tv_adapters.py --shard-id 2 --num-shards 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS, TV_BY_ID

CLEAN_DIR = ROOT / "take2_tv" / "data" / "cleaned"
DEFAULT_OUT_CKPT = ROOT / "checkpoints" / "qwen14b_take2_tv"
DEFAULT_OUT_LOGS = ROOT / "take2_tv" / "results" / "adapters"


def generate_rejected_dpo_pairs(base_model, tok, dpo_prompts_path: Path, out_dpo_path: Path, n_pairs: int = 80):
    import torch

    rows = [json.loads(l) for l in dpo_prompts_path.open()][:n_pairs]
    pairs = []
    base_model.eval()
    for i, r in enumerate(rows):
        msgs = [{"role": "user", "content": r["prompt"]}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(txt, return_tensors="pt").to(base_model.device)
        with torch.no_grad():
            out = base_model.generate(**inp, max_new_tokens=96, do_sample=False)
        rej = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        pairs.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": rej})
    with out_dpo_path.open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    return len(pairs)


def train_one_character(
    char_id: str,
    model_name: str,
    ckpt_root: Path,
    log_root: Path,
    cpt_steps: int = 25,
    sft_steps: int = 30,
    dpo_steps: int = 20,
    seed: int = 42,
):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    char_data = CLEAN_DIR / char_id
    char_ckpt = ckpt_root / char_id
    char_log = log_root / char_id
    char_ckpt.mkdir(parents=True, exist_ok=True)
    char_log.mkdir(parents=True, exist_ok=True)

    final_dir = char_ckpt / "dpo_primary"
    if (final_dir / "adapter_model.safetensors").exists() and (char_log / "dpo_primary_metrics.json").exists():
        print(f"[{char_id}] Already trained & logged at {final_dir}, skipping.")
        return

    t0 = time.time()
    print(f"\n================ TRAINING {char_id} (Blind TV Dialogue) ================")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # 0) Generate primary-source DPO pairs (chosen = anonymized character line, rejected = frozen base reply)
    dpo_pairs_path = char_data / "dpo_pairs.jsonl"
    base_for_gen = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto")
    if not dpo_pairs_path.exists():
        print(f"[{char_id}] Generating 80 base-model rejected replies for primary-source DPO...")
        n_gen = generate_rejected_dpo_pairs(base_for_gen, tok, char_data / "dpo_prompts.jsonl", dpo_pairs_path, n_pairs=80)
        print(f"[{char_id}] Generated {n_gen} DPO pairs.")

    # Attach fresh LoRA r=16, alpha=32 across all 7 linear modules (identical to Take 1 Sprint 4)
    model = prepare_model_for_kbit_training(base_for_gen)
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

    # 1) Stage 1: CPT (25 steps on anonymized multi-turn dialogue passages)
    cpt_rows = [json.loads(l) for l in (char_data / "cpt_train.jsonl").open()]
    cpt_ds = Dataset.from_list(cpt_rows)
    cpt_dir = char_ckpt / "cpt"
    cpt_trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=cpt_ds,
        args=SFTConfig(
            output_dir=str(cpt_dir),
            max_steps=cpt_steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            max_length=512,
            dataset_text_field="text",
            seed=seed,
            report_to="none",
        ),
    )
    cpt_res = cpt_trainer.train()
    model.save_pretrained(str(cpt_dir))
    (char_log / "cpt_metrics.json").write_text(json.dumps({
        "character_id": char_id, "stage": "cpt", "steps": cpt_steps, "train_loss": cpt_res.training_loss,
        "wall_clock_cutoff_triggered": False, "seed": seed,
    }, indent=2) + "\n")

    # 2) Stage 2: SFT (30 steps, prompt-free, EOS guaranteed inside max_length=512!)
    sft_rows = [json.loads(l) for l in (char_data / "sft_train.jsonl").open()]
    sft_texts = []
    for r in sft_rows:
        txt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if len(tok.encode(txt)) <= 500:
            sft_texts.append({"text": txt})
    sft_ds = Dataset.from_list(sft_texts)
    sft_dir = char_ckpt / "sft"
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=sft_ds,
        args=SFTConfig(
            output_dir=str(sft_dir),
            max_steps=sft_steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=8e-5,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            max_length=512,
            dataset_text_field="text",
            seed=seed,
            report_to="none",
        ),
    )
    sft_res = sft_trainer.train()
    model.save_pretrained(str(sft_dir))
    (char_log / "sft_metrics.json").write_text(json.dumps({
        "character_id": char_id, "stage": "sft", "steps": sft_steps, "train_loss": sft_res.training_loss,
        "samples_with_guaranteed_eos": len(sft_texts), "wall_clock_cutoff_triggered": False, "seed": seed,
    }, indent=2) + "\n")

    # 3) Stage 3: Primary-Source DPO (20 steps, beta=0.1, prompt-free!)
    dpo_rows = [json.loads(l) for l in dpo_pairs_path.open()]
    dpo_ds = Dataset.from_list(dpo_rows)
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tok,
        train_dataset=dpo_ds,
        args=DPOConfig(
            output_dir=str(final_dir),
            max_steps=dpo_steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=5e-5,
            beta=0.1,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            max_length=512,
            max_prompt_length=256,
            seed=seed,
            report_to="none",
        ),
    )
    dpo_res = dpo_trainer.train()
    model.save_pretrained(str(final_dir))
    elapsed = round(time.time() - t0, 1)
    (char_log / "dpo_primary_metrics.json").write_text(json.dumps({
        "character_id": char_id, "stage": "dpo_primary", "steps": dpo_steps, "pairs": len(dpo_rows),
        "train_loss": dpo_res.training_loss, "elapsed_sec": elapsed,
        "wall_clock_cutoff_triggered": False, "seed": seed,
    }, indent=2) + "\n")
    print(f"[{char_id}] DONE in {elapsed}s -> saved {final_dir}")

    del dpo_trainer, sft_trainer, cpt_trainer, model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="Multi-GPU sharded QLoRA trainer for Take 2 TV characters.")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--characters", nargs="*", default=[c.character_id for c in TV_CHARACTERS])
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--ckpt-dir", default=str(DEFAULT_OUT_CKPT))
    p.add_argument("--log-dir", default=str(DEFAULT_OUT_LOGS))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    selected = [c for i, c in enumerate(args.characters) if i % args.num_shards == args.shard_id]
    print(f"Shard {args.shard_id}/{args.num_shards} -> training: {selected}")
    for cid in selected:
        train_one_character(cid, args.model, Path(args.ckpt_dir), Path(args.log_dir), seed=args.seed)


if __name__ == "__main__":
    main()
