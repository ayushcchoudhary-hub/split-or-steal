# Split or Steal — Take 2: Pop Culture (10-Character Blind TV Dialogue)

A direct follow-up to **Take 1 (Public Figures, `splitorsteal.ayushcchoudhary.com`)** testing a sharper question:

> **If you strip every character name, show title, and location from multi-season TV dialogue transcripts — and never tell the model who it is playing — do fine-tuned weights absorb a character's bargaining behavior from raw conversation alone?**

## 1. Cast (10 Iconic Characters Across 7 Shows, Most Trusting -> Most Ruthless)

| # | Character | Show | Cleaned Unique Turns | Spoken Words | Held-Out Words | Name Leaks |
|---:|---|---|---:|---:|---:|---:|
| 1 | **Homer Simpson** | *The Simpsons* | 3,369 | 46,784 | 4,604 | 0 |
| 2 | **Jon Snow** | *Game of Thrones* | 651 | 10,631 | 966 | 0 |
| 3 | **Michael Scott** | *The Office* | 7,206 | 145,809 | 15,175 | 0 |
| 4 | **Sheldon Cooper** | *The Big Bang Theory* | 8,666 | 159,833 | 16,202 | 0 |
| 5 | **Dwight Schrute** | *The Office* | 4,130 | 70,788 | 7,417 | 0 |
| 6 | **Barney Stinson** | *How I Met Your Mother* | 2,819 | 51,488 | 4,929 | 0 |
| 7 | **Tyrion Lannister** | *Game of Thrones* | 1,282 | 24,306 | 2,348 | 0 |
| 8 | **George Costanza** | *Seinfeld* | 5,306 | 107,124 | 10,994 | 0 |
| 9 | **Bender Rodriguez** | *Futurama* | 1,881 | 26,152 | 2,478 | 0 |
| 10 | **Rick Sanchez** | *Rick and Morty* | 1,071 | 21,956 | 2,171 | 0 |

*Zero raw scripts or copyrighted quotes are committed to GitHub (`take2_tv/data/raw/`, `take2_tv/data/cleaned/`, and `take2_tv/character_cards/blind_in_context/` are gitignored). Only reproducible fetch/scrub scripts, `corpus_manifest.json`, and newly generated Split or Steal game outputs are stored.*

## 2. Clean 3-Arm Blind Experimental Design (45 Pairs × 2 Games = 90 Games/Arm = 270 Total)
1. **Arm A · `blind_in_context`:** Frozen Qwen3-14B, neutral `"Player Alpha..Kappa"` name, given **25 anonymized dialogue turns** in the system prompt.
2. **Arm B · `blind_trained`:** Qwen3-14B + LoRA (`r=16`, `25 CPT / 30 SFT / 20 Primary-Source DPO` on anonymized dialogue), played with **ZERO character name and ZERO dialogue examples in the prompt**.
3. **Arm C · `named_prompted`:** Frozen Qwen3-14B told `"You are <Character> from <Show>"` (the classic pre-training stereotype control).

Plus a **De-anonymization Leak Probe** (`take2_tv/scripts/probe_identity_leak.py`) run *before* any game to measure honestly whether Qwen3-14B can still guess who the scrubbed dialogue belongs to (separating truly-blind transfer from hidden identity recognition).

## 3. Why Take 2 Complements Take 1 (Public Figures)
- **Take 1** trained on historical essays & letters (218K–1.47M words) with named prompts during games.
- **Take 2** trains on **smaller, dialogue-native multi-turn transcripts (10.6K–160K words)** with **zero character name in the game** — much closer to how real enterprise persona agents (like interview-trained digital twins) work in production.

## 4. How to Run Tomorrow Morning
- **Multi-GPU Colab commands:** [`COLAB_RUNBOOK.md`](./COLAB_RUNBOOK.md) (~1.1 hours wall-clock across 5 concurrent Colab L4 GPUs, ~15–22 CUs total).
- **Copy-paste Antigravity prompt:** [`ANTIGRAVITY_PROMPT.md`](./ANTIGRAVITY_PROMPT.md) (drop directly into Antigravity to execute autonomously).
