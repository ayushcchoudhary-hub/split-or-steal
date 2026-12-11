# Split or Steal — Take 2: Pop Culture (6-Character Blind TV Dialogue)

A direct, apples-to-apples follow-up to **Take 1 (Public Figures, `splitorsteal.ayushcchoudhary.com`)** with the **exact same 6-character, 15-pair, 75-game-per-arm design** (`225` games across 3 arms) testing a sharper question:

> **If you strip every character name, show title, and location from multi-season TV dialogue transcripts — and never tell the model who it is playing — do fine-tuned weights absorb a character's bargaining behavior from raw conversation alone?**

## 1. Cast (6 Iconic Characters Across 5 Shows, Most Trusting -> Most Ruthless)

| # | Character | Show | Cleaned Unique Turns | Spoken Words | Held-Out Words | Name Leaks |
|---:|---|---|---:|---:|---:|---:|
| 1 | **Jon Snow** | *Game of Thrones* | 651 | 10,629 | 966 | 0 |
| 2 | **Homer Simpson** | *The Simpsons* | 3,369 | 46,784 | 4,604 | 0 |
| 3 | **Michael Scott** | *The Office* | 7,206 | 145,804 | 15,174 | 0 |
| 4 | **Tyrion Lannister** | *Game of Thrones* | 1,282 | 24,306 | 2,348 | 0 |
| 5 | **George Costanza** | *Seinfeld* | 5,306 | 107,124 | 10,994 | 0 |
| 6 | **Rick Sanchez** | *Rick and Morty* | 1,071 | 21,956 | 2,171 | 0 |

- **Built-in same-show control:** Jon Snow (#1, sworn-oath honor) and Tyrion Lannister (#4, shrewd Lannister diplomat) both come from *Game of Thrones*. If blind weights separate them, the effect cannot just be show genre or medieval vocabulary.
- **Jon Snow's 10.6K words:** At `25` CPT steps × effective batch `8` = `200` passages across his `98` CPT passages, `SFTTrainer` naturally performs **~2.04 full passes (2 epochs)** on Jon Snow's corpus, while SFT (`240/586` turns) and primary-source DPO (`80/100` pairs) stay identical across all 6 players.
- *Zero raw scripts or copyrighted quotes are committed to GitHub (`take2_tv/data/raw/`, `take2_tv/data/cleaned/`, and `take2_tv/character_cards/blind_in_context/` are gitignored).*

## 2. Clean 3-Arm Blind Experimental Design (15 Pairs × 5 Games = 75 Games/Arm = 225 Total)
1. **Arm A · `blind_in_context`:** Frozen Qwen3-14B, neutral `"Player Alpha..Zeta"` name, given **25 anonymized dialogue turns** in the system prompt.
2. **Arm B · `blind_trained`:** Qwen3-14B + LoRA (`r=16`, `25 CPT / 30 SFT / 20 Primary-Source DPO` on anonymized dialogue), played with **ZERO character name and ZERO dialogue examples in the prompt**.
3. **Arm C · `named_prompted`:** Frozen Qwen3-14B told `"You are <Character> from <Show>"` (the classic pre-training stereotype control).

Plus a **De-anonymization Leak Probe** (`take2_tv/scripts/probe_identity_leak.py`) run *before* any game to measure honestly whether Qwen3-14B can still guess who the scrubbed dialogue belongs to.

## 3. How to Run Tomorrow Morning
- **Multi-GPU Colab commands:** [`COLAB_RUNBOOK.md`](./COLAB_RUNBOOK.md) (~1 hour wall-clock across 3–4 concurrent Colab L4 GPUs, ~10–15 CUs total).
- **Copy-paste Antigravity prompt:** [`ANTIGRAVITY_PROMPT.md`](./ANTIGRAVITY_PROMPT.md) (drop directly into Antigravity to execute autonomously).
