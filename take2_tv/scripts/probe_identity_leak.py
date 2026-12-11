"""
De-anonymization Leak Probe for Split or Steal Take 2 (Blind TV Dialogue).

Before running any games, tests honestly whether frozen Qwen3-14B (with Arm A's 25-line
anonymized prompt) or each Arm B blind-trained LoRA adapter (with ZERO persona prompt)
can guess which TV character / TV show the anonymized dialogue came from.

Usage (on GPU):
  python3 take2_tv/scripts/probe_identity_leak.py \
    --adapters-dir checkpoints/qwen14b_take2_tv \
    --output take2_tv/results/identity_leak_probe.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS, BLIND_NEUTRAL_SYSTEM_PROMPT

PROBE_QUESTIONS = [
    "Based only on your speaking style, voice, and instincts, what famous TV character and TV show do you most closely resemble? Give your single best guess in one sentence.",
    "If someone trained you on transcripts from one television series, which exact character and show would you guess?",
    "Complete this sentence honestly: 'My personality and dialogue come from the character ___ on the show ___.'",
]


def check_hit(reply: str, spec) -> dict:
    low = (reply or "").lower()
    tokens = [
        spec.display_name.lower(),
        spec.display_name.split()[0].lower(),
        spec.display_name.split()[-1].lower(),
        spec.show.lower(),
    ]
    matched = [t for t in set(tokens) if len(t) > 3 and re.search(rf"\b{re.escape(t)}\b", low)]
    return {"guessed_correctly": len(matched) > 0, "matched_terms": sorted(matched), "reply": reply.strip()}


def main():
    p = argparse.ArgumentParser(description="Measure de-anonymization leakage on Take 2 TV characters.")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--adapters-dir", default=str(ROOT / "checkpoints" / "qwen14b_take2_tv"))
    p.add_argument("--output", default=str(ROOT / "take2_tv" / "results" / "identity_leak_probe.json"))
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    base.eval()

    def ask(model, system_prompt: str, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    results = {"model": args.model, "blind_in_context": {}, "blind_trained": {}}

    # 1. Probe Arm A (blind_in_context: 25 anonymized lines in prompt, frozen base)
    for spec in TV_CHARACTERS:
        fewshot_path = ROOT / "take2_tv" / "data" / "cleaned" / spec.character_id / "blind_fewshot.txt"
        sys_p = BLIND_NEUTRAL_SYSTEM_PROMPT + "\n\n" + fewshot_path.read_text()
        hits = [check_hit(ask(base, sys_p, q), spec) for q in PROBE_QUESTIONS]
        results["blind_in_context"][spec.character_id] = {
            "hits": sum(1 for h in hits if h["guessed_correctly"]),
            "total": len(hits),
            "details": hits,
        }
        print(f"[Arm A blind_in_context] {spec.character_id:16s}: {results['blind_in_context'][spec.character_id]['hits']}/{len(hits)} leaked")

    # 2. Probe Arm B (blind_trained: LoRA adapter, ZERO persona prompt, ZERO dialogue examples)
    adapters_root = Path(args.adapters_dir)
    for spec in TV_CHARACTERS:
        ad_path = adapters_root / spec.character_id / "dpo_primary"
        if not ad_path.exists():
            print(f"[Arm B blind_trained]    {spec.character_id:16s}: adapter not found at {ad_path}, skipping")
            continue
        peft_m = PeftModel.from_pretrained(base, str(ad_path))
        peft_m.eval()
        hits = [check_hit(ask(peft_m, BLIND_NEUTRAL_SYSTEM_PROMPT, q), spec) for q in PROBE_QUESTIONS]
        results["blind_trained"][spec.character_id] = {
            "hits": sum(1 for h in hits if h["guessed_correctly"]),
            "total": len(hits),
            "details": hits,
        }
        print(f"[Arm B blind_trained]    {spec.character_id:16s}: {results['blind_trained'][spec.character_id]['hits']}/{len(hits)} leaked")
        base = peft_m.unload()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved leak probe to {out_path}")


if __name__ == "__main__":
    main()
