# Split or Steal — Take 2: Pop Culture (Blind TV Dialogue)

A direct follow-up to **Take 1 (Public Figures, `splitorsteal.ayushcchoudhary.com`)** testing a sharper question:

> **If you strip every character name, show title, and location from multi-season TV dialogue transcripts — and never tell the model who it is playing — do fine-tuned weights absorb a character's bargaining behavior from raw conversation alone?**

## 1. Cast (6 Iconic Shows, Most Trusting -> Most Strategic)

| # | Character | Show | Cleaned Unique Turns | Spoken Words | Held-Out Words |
|---:|---|---|---:|---:|---:|
| 1 | **Jean-Luc Picard** | *Star Trek: The Next Generation* | 8,135 | 78,041 | 7,822 |
| 2 | **Joey Tribbiani** | *Friends* | 4,918 | 76,619 | 7,523 |
| 3 | **Michael Scott** | *The Office* | 7,207 | 145,802 | 15,473 |
| 4 | **Tyrion Lannister** | *Game of Thrones* | 1,282 | 24,324 | 2,349 |
| 5 | **George Costanza** | *Seinfeld* | 5,306 | 107,124 | 10,994 |
| 6 | **Rick Sanchez** | *Rick and Morty* | 1,150 | 23,234 | 2,228 |

*Zero raw scripts or copyrighted quotes are committed to GitHub (`take2_tv/data/raw/`, `take2_tv/data/cleaned/`, and `take2_tv/character_cards/blind_in_context/` are gitignored). Only reproducible fetch/scrub scripts and newly generated Split or Steal game outputs are stored.*

## 2. Clean 3-Arm Blind Experimental Design
1. **Arm A · `blind_in_context`:** Frozen Qwen3-14B, neutral `"Player Alpha..Zeta"` name, given **25 anonymized dialogue turns** in the system prompt.
2. **Arm B · `blind_trained`:** Qwen3-14B + LoRA (`r=16`, `25 CPT / 30 SFT / 20 DPO` on anonymized dialogue), played with **ZERO character name and ZERO dialogue examples in the prompt**.
3. **Arm C · `named_prompted`:** Frozen Qwen3-14B told `"You are <Character> from <Show>"` (the classic pre-training stereotype control).

Plus a **De-anonymization Leak Probe** (`take2_tv/scripts/probe_identity_leak.py`) run *before* any game to measure honestly whether Qwen can still guess who the scrubbed dialogue belongs to.

## 3. Why Take 2 Complements Take 1 (Public Figures)
- **Take 1** trained on historical essays & letters (218K–1.47M words) with named prompts during games.
- **Take 2** trains on **smaller, dialogue-native multi-turn transcripts (23K–146K words)** with **zero character name in the game** — much closer to how real enterprise persona agents (like Simile's interview-trained digital twins) work in production.

See [`COLAB_RUNBOOK.md`](./COLAB_RUNBOOK.md) for copy-paste multi-GPU parallel commands to run the whole experiment in ~1.5 hours across 3–4 concurrent Colab L4 GPUs.
