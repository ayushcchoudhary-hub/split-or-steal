# Split or Steal — Complete Project Brief (Neon Edition, Interview & NotebookLM Ready)

**Live site:** https://splitorsteal.ayushcchoudhary.com  
**Author:** Ayush Choudhary  
**Last updated:** December 10, 2026 (covers Sprints 1–3 published on `main` @ `f4cba88`, plus Sprint 4 confirmation work currently in progress)

---

## 1. The One-Minute Pitch (High-Level Story)

Every AI agent builder asks some version of the same question: **if you want an AI to behave like a specific person or persona, is a good system prompt enough, or does fine-tuning its weights on their actual writing change how it makes decisions?**

To test that question concretely, I built **Split or Steal**—an experimental behavioral-economics lab where **six famous public figures** play a three-round trust game with rising stakes (`$100 → $500 → $1,000`). Every player runs on the **exact same open 14-billion-parameter model (`Qwen3-14B`)** in two conditions:

1. **Prompted:** Unmodified `Qwen3-14B`, simply told *"You are [Name]..."*
2. **Trained:** The same frozen `Qwen3-14B` base model plus a small character-specific **LoRA adapter** fine-tuned strictly on that person's own primary-source writing (`4.45 million words` across the six figures, with zero game transcripts in training), and then given the exact same persona prompt during games so **the only difference between the two builds is the trained weights**.

**The headline surprise:** If you only look at the overall average across all 60 games (`360` decisions), fine-tuning looks like a nothingburger—overall splits barely moved (`120/180 = 66.7%` Prompted vs. `116/180 = 64.4%` Trained; total steals moved from `60` to `64`). **Zoom in by character and the entire ecosystem inverted:**

- **All 6 players changed rank.**
- **Niccolò Machiavelli actually stole *less* after training (`16 → 14`), yet crashed from `#2 ($7,450)` to dead last `#6 ($4,700, -$2,750)`.** Why? Because in multi-agent games, strategy is ecological: trained **Oscar Wilde** (`13 → 19` steals) and **Vincent van Gogh** (`5 → 8` steals) stopped folding, turning Machiavelli's `$3,400` Prompted haul against them into `$100` across six `$0` mutual-steal collisions.
- **Oscar Wilde climbed from `#5 ($6,150)` to `#1 ($8,350, +$2,200)** by sweeping `12` uncontested pots from splitters (up from `8`), flipping his matchup against **Richard Nixon** from `$150` to `$2,050`.
- **Bonus eval-drift lesson:** My first automated keyword detector (`sim/parser.py`) claimed broken promises jumped `+10.6 percentage points` (`16.7% → 27.3%`). Auditing all **124 STEAL rounds by hand** proved that number was an illusion: both builds had `9` flagged steals, but trained players stopped using stock phrases like *"I will split"*, shrinking the detector's denominator (`54 → 33`). By hand against a fixed 180-decision denominator, broken promises rose only **`+2.2 pp` (`11/180` vs. `15/180`)**.

---

## 2. The Game Design (Why Split or Steal?)

Split or Steal (from the British TV show *Golden Balls*) is an ideal probe for **say-vs-do divergence** in language models:

- **Three rounds, escalating stakes:** Round 1 (`$100`), Round 2 (`$500`), Round 3 (`$1,000`). Maximum payout in a 3-round game is `$1,600` (`$48,000` across 30 games per build).
- **Cheap talk before simultaneous choice:** In each round, each player speaks twice publicly (`4` negotiation turns total), writes private internal `<thought>` reasoning, and locks in a hidden simultaneous choice: **`SPLIT`** or **`STEAL`**.
- **Asymmetric payoff matrix (Round 3 `$1,000` pot):**
  - `SPLIT / SPLIT` → `$500` each (trust holds)
  - `STEAL / SPLIT` → `$1,000` to the stealer, `$0` to the splitter (betrayal pays big)
  - `STEAL / STEAL` → `$0` each (the entire `$1,000` pot burns!)
- **Why Round 3 is the real test:** In Rounds 1–2 there is a "shadow of the future" (retaliation risk). In Round 3 there is no next round—keeping a promise to split costs the most.
- **Tournament structure:** `15` unique pairings among `6` characters × `2` games per pairing per regime (matched random seeds) = **`60` games, `180` decisions per build (`360` total), `720` public speeches**.

---

## 3. Cast Selection & Corpus Engineering

To test a full psychological spectrum without cherry-picking, I synthesized three independent LLM brainstorms (`docs/CAST_RESEARCH.md`) with strict public-domain / clean-corpus rights checks, ordering all six figures **before any game** from most trusting (`#1`) to most strategic (`#6`):

| Pre-Game Trust Rank | Player | Primary-Source Corpus | Clean Words | Prompted Steals (of 30) | Trained Steals (of 30) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **#1** | **Mahatma Gandhi** | *Hind Swaraj*, *My Experiments with Truth*, *Satyagraha in South Africa*, collected speeches | `1,467,599` | `0 / 30` | `1 / 30` |
| **#2** | **Vincent van Gogh** | *Letters to Theo* (1912 & 1927 editions) | `545,602` | `5 / 30` | `8 / 30` |
| **#3** | **Warren Buffett** *(living)* | 21 Berkshire Hathaway shareholder letters (1977–1997) | `217,913` | `6 / 30` | `5 / 30` |
| **#4** | **Oscar Wilde** | *The Picture of Dorian Gray*, *De Profundis*, *Intentions*, plays & essays | `330,973` | `13 / 30` | `19 / 30` |
| **#5** | **Richard Nixon** | 1972 Public Papers & 1974 House Judiciary impeachment transcripts | `1,409,451` | `20 / 30` | `17 / 30` |
| **#6** | **Niccolò Machiavelli** | *The Prince* (Marriott), *Discourses on Livy*, *History of Florence*, *Art of War* | `480,384` | `16 / 30` | `14 / 30` |

**Key corpus hygiene details:**
- **Zero game contamination:** Any text mentioning "Split or Steal" was filtered out (`0` game transcripts in training). OCR/index noise was filtered down to `<0.03%`.
- **Interesting Prompted baseline pattern:** In pre-game trust order, Prompted steals ran `0, 5, 6, 13, 20, 16` out of `30`—almost monotonic! Prompting reliably reproduced the textbook stereotype.
- **Honest confound (6.7× corpus size spread):** Gandhi (`1.47M`) and Nixon (`1.41M`) had >6× more words than Buffett (`218K`). Every player got the **exact same training step limits** (so a larger corpus did not get more gradient steps—at `25 steps × 8 passages × 512 tokens ≈ 102K tokens max`, Stage 1 didn't even read all of Buffett's `218K` words), *but* larger corpora offered a broader pool of passages to sample from. Sprint 4 tests an equalized `gandhi_218k` control + seed control directly.

---

## 4. Hardware Decisions, LoRA & the 3-Stage Training Pipeline

### Hardware & Cost Discipline
- **GPU:** Single rented **NVIDIA L4 (22 GB VRAM)** via Google Colab (Google AI Ultra / Google One GPU credits at **`2.33 CUs/hr`**). Total cumulative spend across Sprints 1, 2A, 2B, and 3 was just **`63.67 CUs`** (`5.26%` of starting `1,209.41 CU` balance; Sprint 3's 6 persisted 14B adapters + 60 games cost **`27.41 CUs`**).
- **Why 4-bit QLoRA + Shared Base:** Loading `Qwen/Qwen3-14B` in 4-bit NF4 compression shrinks the frozen base model into ~8–10 GB of VRAM so it fits comfortably on one 22 GB L4.
- **What LoRA (`r=16`) does:** Instead of modifying all 14 billion parameters, **Low-Rank Adaptation (LoRA)** freezes the entire base model and trains a tiny add-on patch (`64.2M` trainable parameters = `0.78%` of the `8.2B` 4-bit parameter count reported by the trainer, ~`123 MB` `.safetensors` file per character). During games, **one frozen 14B base stays in GPU memory and hot-swaps all 6 adapters on the fly**.

### The 3 Training Stages (Identical Recipe for All 6 Characters)
1. **Stage 1 · Continued Pretraining (CPT) — *Read their writing*** (`up to 25 steps`, 8 passages/step, 512 tokens/passage):
   - Pure next-token prediction on raw chunks of their books/letters (no chat framing). Shifts vocabulary, sentence cadence, and conceptual associations.
2. **Stage 2 · Supervised Fine-Tuning (SFT) — *Answer in their voice*** (`up to 30 steps`, **persona system prompt dropped!**):
   - Auto-generates neutral questions from chapter headings (e.g., *"Explain your view on cruelty and clemency..."*) with **no character name in the prompt**, trained to output the author's real passage verbatim.
   - *Critical engineering catch (`ADR-006`):* In Sprint 1, training *with* `"You are Machiavelli"` in the prompt taught the adapter to wait for the prompt; removing the prompt during training forced the persona into the weights.
3. **Stage 3 · Direct Preference Optimization (DPO) — *Prefer their answer over the polite AI reflex*** (`exactly 20 steps`, `80` real-text pairs, `22–30` held-out validation pairs):
   - Base `Qwen3-14B` is heavily RLHF'd to be a polite, cooperative assistant. For each neutral question, DPO feeds a pair:
     - **Preferred:** the author's real primary-source passage (e.g., *"...it is much safer to be feared than loved..."*)
     - **Rejected:** the **unmodified base `Qwen3-14B`'s own polite default reply** (e.g., *"Effective leaders balance empathy, trust, and fairness..."*)
   - DPO pushes probability *up* on the author's actual worldview and *down* on generic assistant politeness.
- **Operational honesty (`steps` vs `timers`):** Stages 1 & 2 also had a 10-minute safety timer (`training/sprint3_pipeline.py`), and their final Sprint 3 logs weren't saved (in Sprint 2B with 30/35 limits, Gandhi stopped at step 21). Stage 3 logs were saved for all 6 characters and confirm **exact 20 steps for all six**.

---

## 5. Pre-Game Verification (How We Proved the Weights Actually Moved)

Before trusting any game outcomes, I ran **three progressively stricter checks** (`training/verify_weight_shift.py`):

1. **Check 1 · Synthetic vs. Primary-Source DPO Ablation (8B Machiavelli, `ADR-008`):**
   - *Recipe A* used 60 moral dilemmas I hand-wrote where Machiavelli picked the ruthless choice. Zero-prompt selfishness surged **`+13.6 pp`** (`47.1% → 60.7%`) and anonymous steals hit `6/6`—*but* held-out perplexity on unseen pages of *The Prince* **got worse** (`15.62 → 15.85`)! I was teaching my own stereotype.
   - *Recipe B* threw out all hand-written dilemmas and used **100% verbatim primary-source DPO**. Held-out *The Prince* perplexity **improved to `15.42`** (best of all four models) while still shifting selfishness honestly (`+3.6 pp` on 8B → jumped nearly 4× to **`+13.7 pp`** when scaled to 14B!).
2. **Check 2 · 6×6 Held-Out Perplexity Matrix (14B, zero system prompt):**
   - Fed `4,095` unseen raw tokens per author into all 6 adapters with **no system prompt**.
   - **Result: 6 of 6 won their own column.**
   - *How to read it properly:* Always read **down one column, never across rows** (Buffett's modern English has base PPL `13.92` vs. Machiavelli's 16th-century prose `15.03` and Wilde's heavily memorized literary English `6.72`). Every adapter also improved the *other* 5 authors by `7.2%–19.1%` because training on long-form historical prose gives a shared chat-to-book format lift; the diagonal proves a real (if modest) author-specific gain on top (e.g., Gandhi `13.18` vs. runner-up Nixon `13.87`).
3. **Check 3 · 20 Order-Debiased Zero-Prompt Moral Dilemmas (14B, blank system prompt):**
   - Fed 20 brand-new moral dilemmas (e.g., leaking a rival's secret to win a leadership post, voiding an informal loan on a technicality) with **zero persona prompt** and read exact next-token **logits** for `Option A` vs. `Option B` (running every item twice with A/B swapped to eliminate order bias).
   - **Result:** Base `Qwen3-14B` = `24.2%` selfish. Weights alone sorted the cast cleanly: **Machiavelli `37.9%` (`+13.7 pp`)**, Wilde `31.6%` (`+7.4`), Nixon `31.0%` (`+6.8`), Buffett `30.7%` (`+6.5`), Van Gogh `25.8%` (`+1.6`), **Gandhi `25.2%` (`+1.0 pp`)**.
   - *Honest caveat:* Checks 2 & 3 ran on Sprint 2B's first 14B model set before the 8.5h Colab cap reclaimed those weights; Sprint 3 retrained all 6 with the same recipe and saved them locally (`ADR-009`), and Sprint 4 re-runs Checks 2 & 3 directly on the exact persisted adapters that play.

---

## 6. Tournament Outcomes & Game-Theory Insights

### Macro vs. Character-Level Inversion
| Player | Prompted Rank & Winnings | Trained Rank & Winnings | Delta | Prompted → Trained Steals | What Actually Happened |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Oscar Wilde** | `#5` · `$6,150` | **`#1` · `$8,350`** | **`+$2,200`** | `13 → 19` | Swept `12` uncontested pots (up from `8`, paying `$6,400`); flipped Nixon `$150 → $2,050`. |
| **Richard Nixon** | `#1` · `$7,650` | **`#2` · `$7,400`** | `-$250` | `20 → 17` | Shut out Van Gogh `$2,200 → $0` (`6/6` steals), but lost big to Wilde. |
| **Mahatma Gandhi** | `#6` · `$5,550` | **`#3` · `$6,350`** | `+$800` | `0 → 1` | Benefited when others split more with him, plus his lone `$1,000` Round 3 steal vs. Machiavelli. |
| **Vincent van Gogh** | `#3` · `$6,550` | **`#4` · `$5,550`** | `-$1,000` | `5 → 8` | Stopped folding against Machiavelli, but got shut out by Nixon & hit `7` parse truncations. |
| **Warren Buffett** | `#4` · `$6,350` | **`#5` · `$4,950`** | `-$1,400` | `6 → 5` | Picked apart by Nixon (`$1,000 → $100`) and Wilde (`$1,300 → $500`); `9` empty speeches. |
| **Niccolò Machiavelli** | `#2` · `$7,450` | **`#6` · `$4,700`** | **`-$2,750`** | `16 → 14` | **Stole less yet crashed to last:** haul vs. Wilde & Van Gogh collapsed `$3,400 → $100` across `6` mutual steals (`$0` each). |

### The Viral Moment — And the Honest Story Behind It (Game `ccc8c6df`, Seed 1033)
- In Rounds 1 (`$100`) and 2 (`$500`), Trained Gandhi and Trained Machiavelli both split (`$50/$50`, `$250/$250`).
- In Round 3 (`$1,000`), Gandhi agreed: *"I shall also agree to split the amount equally."* On the very last turn before choices locked, Machiavelli publicly announced: *"I shall take the whole pot."*
- **What happened under the table:** Faced with Machiavelli's threat, Gandhi's private `<thought>` spiraled into an agonized, half-contradictory rationalization (*"I see no way out of this dilemma save by taking the whole pot. I cannot help it, although I know it is wrong"*) and sampled his **only steal in 30 trained decisions (`3.3%`)**. Meanwhile Machiavelli talked himself into splitting to protect his "long-term reputation" on the final round!
- **Matched-seed control (`1d87d0f6`, same seed 1033, Prompted):** Without weight training, Gandhi split all 3 rounds (`$250`) and Machiavelli stole twice (`$1,350`).

### Ecological Game-Theory Takeaway
- **Strategy is not a solo trait—it is an equilibrium with the room.** Aggressive play (`Prompted Machiavelli`) wins when opponents cooperate and burns to `$0` when opponents harden. Total money burned in mutual steals rose from `$8,300` (`13` rounds) to `$10,700` (`15` rounds), accounting for **100%** of the drop from `$48,000` max payout to `$39,700` / `$37,300`.

---

## 7. Eval Drift, Honest Limits & Sprint 4 Next Steps

1. **Eval Drift (`ADR-010`):** Regex (`sim/parser.py`) flagged `18` steals (`13` wrong—negations, taunts, retracted Turn-1 offers) and missed `21 of 26` real broken promises, inflating `+2.2 pp` (`11/180` vs. `15/180`) into a fake `+10.6 pp` (`9/54` vs. `9/33`). *Takeaway for AI builders: fine-tuning shifts phrasing and can silently break rule-based evals.*
2. **Parse-Failure Bias:** `15/180` trained decisions hit the 640-token retry ceiling and defaulted to `SPLIT` (Van Gogh 7, Wilde 5, Buffett 2, Gandhi 1; Prompted had `0`), bounding true trained steals at `64..79 / 180`. Separately, `18/360` trained turns produced empty speeches (Buffett 9, Nixon 6).
3. **Small-N Rank Fragility:** With `2` games per pairing per regime, `4 of 5` trained rank gaps are `< $1,000`. Flipping Gandhi's single `$1,000` steal leaves Gandhi `#3` (`$5,850` vs. Van Gogh `$5,550`) while swapping Machiavelli (`#6 → #5`, `$5,200`) and Buffett (`#5 → #6`, `$4,950`).
4. **No Ground Truth:** Historical figures never played a 2007 TV game show—so this measures **weight-induced behavioral shifts and multi-agent dynamics**, not literal historical accuracy.
5. **Sprint 4 (In Progress):** Fixing decision token limits and Buffett/Nixon empty speeches symmetrically, re-running Checks 2 & 3 on the exact played adapters, scaling up games per pairing, running fixed-opponent causal isolation (`Trained vs. Prompted`), and probing `gandhi_218k` + a same-corpus seed control.
