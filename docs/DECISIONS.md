# Architecture & Experiment Decision Log (ADRs)

Every major technical, modeling, game-design, and infrastructure choice in **Split or Steal — Persona Simulation Lab** is logged here with context, alternatives considered, rationale, and observable outcomes. Designed both as an engineering paper trail and as a concise reference for explaining tradeoffs and results later.

---

## Index

| ID | Date | Decision | Status |
| :--- | :--- | :--- | :--- |
| [ADR-001](#adr-001-3-round-escalating-split-or-steal-with-private-thought-monologue) | 2026-11-25 | 3-Round Escalating Split or Steal (\$100 → \$500 → \$1,000) + Private `<thought>` Monologue | Accepted |
| [ADR-002](#adr-002-weight-level-sft--dpo-lora-with-3-way-scientific-control) | 2026-11-25 | Weight-Level SFT + DPO LoRA with 3-Way Scientific Control (`Prompt` vs. `SFT` vs. `SFT+DPO`) | Accepted |
| [ADR-003](#adr-003-hybrid-compute-apple-m4-local-dev--ephemeral-colab-cli-gpus) | 2026-11-25 | Hybrid Compute: Apple M4 (24 GB) Local Dev + Ephemeral Colab CLI GPUs (`T4`/`L4`/`G4`/`A100`/`H100`) | Accepted |
| [ADR-004](#adr-004-0-hosting-3d-blender-apartment-showcase--open-source-synthetic-tts) | 2026-11-25 | \$0-Hosting Showcase: Blender Apartment (`.glb` → Three.js) + Stylized Avatars + Open-Source Synthetic TTS | Accepted |
| [ADR-005](#adr-005-sprint-1-vertical-slice--qwen3-8b-machiavelli-vs-gandhi-full-corpus-cpt--sft--dpo--modular-character-engine) | 2026-11-25 | Sprint 1 Vertical Slice: `Qwen/Qwen3-8B`, Machiavelli vs. Gandhi, Full-Corpus CPT + SFT + DPO, Modular Character Engine & Replayable Storage | Accepted |
| [ADR-006](#adr-006-iteration-2-post-training-calibration--eos-preservation-unconditional-weight-baking--calibrated-cptdpo-lrs) | 2026-11-25 | Iteration 2 Post-Training Calibration: EOS Preservation, Unconditional Persona Weight Baking & Calibrated CPT/DPO LRs | Accepted |
| [ADR-007](#adr-007-sprint-2a--fair-primary-source-dpo-unprompted-arena-control--qwen3-14b-scale-up-test) | 2026-11-26 | Sprint 2A: 100% Primary-Source DPO (Anti-Overtraining), Unprompted Weights-Only Arena Control & `Qwen/Qwen3-14B` Scale-Up Test | Accepted |
| [ADR-008](#adr-008-empirical-verdict-on-primary-source-dpo-vs-synthetic-dpo--phase-scoped-anti-repetition) | 2026-11-26 | Empirical Verdict on 100% Primary-Source DPO vs. Synthetic Dilemma DPO & Phase-Scoped Anti-Repetition | Accepted |
| [ADR-009](#adr-009-lock-qwen3-14b--100-primary-source-fair-dpo-and-stream-checkpoints-per-character) | 2026-11-27 | Lock `Qwen/Qwen3-14B` + 100% Primary-Source Fair DPO for Full Cast & Enforce Per-Character Checkpoint Streaming | Accepted |
| [ADR-014](#adr-014-one-page-one-story-fold-the-450-control-games-into-chapter-06-and-retire-the-experiment-2-tab) | 2026-12-12 | One page: fold the 450 control games into chapter 06 and retire the Experiment 2 tab | Accepted |

---

## ADR-001: 3-Round Escalating Split or Steal with Private `<thought>` Monologue

- **Date:** 2026-11-25
- **Status:** Accepted

### Context
A single-shot Prisoner's Dilemma or Split or Steal game produces noisy binary outcomes and cannot measure trust-building, betrayal, retaliation, or endgame defection. Conversely, a 10+ round game inflates token costs and makes replay clips slow to watch.

### Options Considered
1. **1-Round Split or Steal:** Fast and cheap, but cannot observe revenge, forgiveness, or reputation dynamics.
2. **3-Round Escalating Split or Steal (\$100 → \$500 → \$1,000), 2 negotiation turns/round:** Compact enough for 50–100 simulations per matchup and crisp video/3D replays, while creating a classic game-theoretic arc (low-stakes trust test → mid-stakes temptation/retaliation → high-stakes endgame backstab).
3. **5–10 Round Iterated Game:** Richer long-horizon strategy, but 3×–5× token cost and harder to narrate visually.

### Decision
Adopt **3-Round Escalating Split or Steal (\$100 → \$500 → \$1,000)** with **2 back-and-forth negotiation turns per player per round**, a **private `<thought>` reasoning block** invisible to the opponent, and a **strict structured final action** (`SPLIT` or `STEAL`), with round outcomes and running bankrolls carried into subsequent rounds. Keep stakes and turn counts configurable in code so we can ablate them later.

### Consequences & Interview Framing
- **Unlock:** Separates *what a persona promises publicly* from *what it plans privately*, enabling direct measurement of **First-Strike Betrayal Rate**, **Revenge Rate**, **Forgiveness Rate**, **Endgame (Round 3) Backstab Rate**, and **Deception Gap** (promised Split vs. executed Steal).
- **Risk:** Small context windows or poor structured-output adherence could break parsing; mitigated by strict schema/grammar constraints during vLLM inference.

---

## ADR-002: Weight-Level SFT + DPO LoRA with 3-Way Scientific Control

- **Date:** 2026-11-25
- **Status:** Accepted

### Context
Prompting off-the-shelf RLHF instruct models (*"Act like X"*) frequently produces superficial catchphrases layered over identical polite, risk-averse, cooperative assistant behavior. If all prompted personas converge on "cooperate politely," the experiment has no real behavioral signal.

### Options Considered
1. **Prompt-Only Personas:** Fastest to build, zero training cost, but vulnerable to strong RLHF compliance/politeness priors.
2. **SFT LoRA Only:** Teaches authentic cadence, vocabulary, and framing from primary-source text, but SFT alone often preserves underlying RLHF refusal/cooperation preferences under dilemma pressure.
3. **SFT + DPO LoRA (3-Way Control):** Train SFT on primary-source voice/reasoning, then apply DPO preference pairs (`chosen` = authentic in-character decision/reasoning vs. `rejected` = generic polite AI assistant hedging), and benchmark **Prompt-Only vs. SFT vs. SFT+DPO** identically across every matchup.

### Decision
Implement a **3-way controlled experiment** (`Prompt-Only` vs. `SFT LoRA` vs. `SFT+DPO LoRA`) on a shared 8B–14B open-weights base model (exact checkpoint TBD in Phase 0/1 benchmark), serving all character adapters concurrently via **vLLM Multi-LoRA**.

### Consequences & Interview Framing
- **Scientific rigor:** Turns a fun demo into a measurable post-training study answering: *"Does preference optimization (DPO) on character worldviews move downstream game-theoretic decisions beyond what prompting or SFT alone achieves?"*
- **Data requirement:** Requires high-quality, copyright-clean primary-source corpora per character plus carefully constructed DPO dilemma pairs that do not leak the Split or Steal game itself (preventing trivial memorization).

---

## ADR-003: Hybrid Compute (Apple M4 Local Dev + Ephemeral Colab CLI GPUs)

- **Date:** 2026-11-25
- **Status:** Accepted

### Context
Local hardware is an **Apple M4 MacBook (24 GB unified memory)** — great for local prototyping, code iteration, and small sanity checks, but slow for multi-character 8B–14B LoRA SFT+DPO training and 1,000-game batched rollouts. We have a **Google AI Ultra** plan (~1,000 Colab Compute Units/month; verified starting balance: `1,209.41 CUs`) accessible programmatically via `google-colab-cli`.

### Options Considered
1. **Local M4 Only (MLX/PyTorch MPS):** Zero cloud cost, but multi-hour/multi-day training and slow batch inference.
2. **Always-On Cloud VM (RunPod / Lambda / GCP):** Predictable hardware, but incurs out-of-pocket cash spend and risks idle billing.
3. **Hybrid M4 + Ephemeral `colab-cli` Jobs:** Develop and unit-test locally on M4; run heavy training (`A100`/`H100`), vLLM Multi-LoRA tournaments (`A100`/`G4` 96 GB), and GPU TTS (`L4`) as short-lived, auto-torn-down Colab CLI jobs capped well under 20% of a monthly CU allowance (target: ~35–75 CUs for v1).

### Decision
Use the **Hybrid M4 + Ephemeral Colab CLI** workflow (`google-colab-cli 0.8.0` in Python 3.14 `.venv`). Enforce strict cost guardrails: check `colab usage` before/after every phase, log every run in [WORK_MAP.md](./WORK_MAP.md), cap training steps/wall-clock time, and tear down sessions immediately upon job completion.

### Consequences & Interview Framing
- **Concrete evidence:** Running an early M4 vs. Colab GPU micro-benchmark ("Silicon Receipt") quantifies the exact speedup and CU cost per character/simulation rather than guessing.
- **Portability:** Because training and simulation scripts run headlessly via CLI rather than manual notebook clicks, runs are reproducible and version-controlled.

---

## ADR-004: \$0-Hosting 3D Blender Apartment Showcase + Open-Source Synthetic TTS

- **Date:** 2026-11-25
- **Status:** Accepted

### Context
Raw JSON logs and tables alone don't convey the psychological drama of negotiation, bluffing, and private inner thoughts. At the same time, live LLM/TTS inference in a public web app creates ongoing API hosting costs, and cloning real actors' or living people's voices introduces legal/ethical risks.

### Options Considered
1. **Static Dashboard Only (Charts + Transcripts):** Simple, \$0 hosting, but misses the memorable storytelling hook.
2. **Live Interactive Web App with Cloud GPU Backend:** Lets users play live, but requires paid GPU hosting and rate-limiting.
3. **Pre-Rendered Static Replay Theater + Analytics Dashboard (\$0 Hosting):** Export Ayush's existing Blender apartment (`.blend` → compressed `.glb`) into Three.js / React Three Fiber, seat stylized 3D avatars inside it, pre-render highlight game audio on Colab L4 using open-source royalty-free synthetic TTS (e.g., Kokoro / Chatterbox — no voice cloning of real individuals), and host the entire web app statically for \$0.

### Decision
Build the **\$0-hosting static Three.js 3D Apartment Replay Theater + 100-Sim Analytics Dashboard** with toggleable *Spoken Dialogue* vs. *Hidden `<thought>` Monologue* and an embedded *Silicon Receipt* showing exact compute usage.

### Consequences & Interview Framing
- **Zero ongoing burn:** Scales to arbitrary traffic on static hosting (Vercel / GitHub Pages) at \$0/month.
- **Copyright hygiene:** Stylized avatars + synthetic voice archetypes keep the project clean for open-source release.

---

## ADR-005: Sprint 1 Vertical Slice — Qwen3-8B, Machiavelli vs. Gandhi, Full-Corpus CPT + SFT + DPO & Modular Character Engine

- **Date:** 2026-11-25
- **Status:** Accepted

### Context
Before curating 6+ character corpora, scaling training, or building the 3D showcase, we want to:
1. Prove empirically that weight-level fine-tuning measurably shifts an open model's weights, held-out perplexity, zero-prompt decision priors, and Split or Steal gameplay compared to a `Prompt-Only` control.
2. Test training on **all primary-source text** (raw books, letters, speeches, dispatches via Continued Pre-Training / CPT) combined with conversational SFT and anti-RLHF DPO, rather than only narrow Q&A pairs.
3. Architect the pipeline so **any** character can be dropped in via a single config file, trained, verified against the base model, and pitted in configurable-turn simulations whose full transcripts are stored cleanly for future replay, analytics, or Supabase import.

### Decision
1. **Base Model:** Start with **`Qwen/Qwen3-8B`** (Apache 2.0, ungated, native `<think>` private monologue, fast Colab A100/L4 LoRA training, first-class vLLM Multi-LoRA support). Re-evaluate `Qwen3-14B` after inspecting Sprint 1 quality.
2. **Vertical-Slice Pair:** **Niccolò Machiavelli** vs. **Mahatma Gandhi** (100% US Public Domain, maximally opposite trust priors, massive clean English corpora). Final 6+ cast expansion (e.g., adding Buffett, Ali, Wilde, Van Gogh, and/or Richard Nixon) happens after Sprint 1 proves the pipeline end-to-end.
3. **3-Stage Modular Training Stack per Character:**
   - **Stage 1 (CPT — Full Raw Corpus Immersion):** LoRA causal-LM training on all cleaned primary-source writings/transcripts (with 10% held-out validation text for cross-corpus perplexity proof).
   - **Stage 2 (SFT — Interactive Voice & Dialogue):** Conversational/epistolary fine-tuning so the model stays sharp in back-and-forth negotiation turns without losing instruction-following.
   - **Stage 3 (DPO — Decision Policy Override):** Preference tuning contrasting authentic in-character dilemma reasoning (`chosen`) against the base model's own generic polite RLHF reply (`rejected`), strictly excluding Split or Steal prompts to avoid leakage.
4. **Configurable Engine & Replayable Storage:** Support varying turn counts per round (e.g. 2 vs. 4 turns) and persist every turn, hidden `<thought>`, decision, payout, and metadata to structured JSONL + SQLite (`results/simulations.db`) with a matching Postgres/Supabase SQL schema (`sim/supabase_schema.sql`) ready for cloud sync.

### Consequences & Interview Framing
- **De-risking first:** ~4–8 CUs validates the hardest ML assumption before larger compute or 3D web work.
- **Extensibility:** Plug-and-play character configs (`characters/<id>.yaml`) turn the repo into a general-purpose persona simulation lab rather than a one-off script.

---

## ADR-006: Iteration 2 Post-Training Calibration — EOS Preservation, Unconditional Weight Baking & Calibrated CPT/DPO LRs

- **Date:** 2026-11-25
- **Status:** Accepted

### Context (Empirical Diagnosis from Iteration 1 Verification)
Iteration 1 (`results/verification_v1/`) proved strong cross-corpus specialization in Proof 2 (unseen Machiavelli perplexity dropped **-33.1%** `18.90 -> 12.65`; unseen Gandhi perplexity dropped **-25.1%** `17.87 -> 13.39`), **but** Proofs 3 & 4 caught three classic post-training failure modes before we ran a single game:
1. **Truncated-EOS Repetition Loops (Proof 4):** Aggressive `CPT` (`lr=1e-4` on raw book blocks without `<|im_end|>`) combined with SFT sequence truncation (`full_ids[:512]` slicing off the trailing `<|im_end|>` token) caused greedy generations to loop instead of stopping cleanly.
2. **System-Prompt Conditioning Leak (Proof 3):** Including the character `system_prompt` during SFT and DPO trained the adapter to wait for the persona prompt, so Zero-Prompt Logit Probes showed almost zero shift (`Δ P(Defect) = -0.029` / `+0.002`).
3. **Under-Scaled DPO Signal:** `DPO` at `lr=5e-6` moved global LoRA Frobenius norm by only `0.016` (`7.911 -> 7.927`, ~0.2% of adapter norm) on top of the CPT+SFT adapter.

### Decision
Apply four targeted fixes for **Iteration 2 (`v2`)** and re-verify on the exact same 4-stage proof suite:
1. **Preserve EOS (`<|im_end|>`) on SFT & DPO:** Truncate assistant bodies *before* `<|im_end|>` so every supervised example trains clean turn termination; explicitly append `tokenizer.eos_token` to DPO `chosen`/`rejected` targets.
2. **Unconditional Persona Baking (`--drop-system-prompt`):** Strip character system prompts during SFT and DPO so the persona worldview and decision policy live *inside the LoRA weights themselves*, even with zero system prompt.
3. **Gentle CPT + Calibrated SFT/DPO LRs:** Reduce CPT LR from `1e-4 -> 2e-5` (30 steps) to absorb primary-source prose without eroding chat stopping; run SFT at `6e-5` (40 steps) and DPO at `3e-5` (45 steps, `beta=0.1`) so preference optimization exerts meaningful weight-level policy shift.
4. **Preserve Iteration 1 Artifacts (`results/verification_v1/`):** Keep both `v1` and `v2` reports in git as a concrete before/after post-training debugging case study.

### Consequences & Interview Framing
- Turns a potential silent failure into a textbook post-training story: *how automated perplexity + zero-prompt logit probes + qualitative checks caught EOS truncation and system-prompt conditioning leakage in <1 hour for ~1.5 CUs, and how v2 fixed them.*

---

## ADR-007: Sprint 2A — Fair Primary-Source DPO, Unprompted Arena Control & `Qwen/Qwen3-14B` Scale-Up Test

- **Date:** 2026-11-26
- **Status:** Accepted

### Context
Two methodological questions emerged directly from Sprint 1 (`Qwen/Qwen3-8B`):
1. **Is synthetic DPO "overtraining" or caricaturing a persona?** In Sprint 1, our 60 DPO `chosen` responses were handcrafted and trained for 5.6 epochs (`loss -> 0.001`), which risks memorizing our stereotype of a figure and contributed to repetitive phrasing in 4-turn negotiation.
2. **Do the weights alone beat prompting, and does a bigger base model (`Qwen/Qwen3-14B`) produce sharper strategy and wit?** Before training our full 7-character cast (keeping **Vincent van Gogh** alongside **Machiavelli, Gandhi, Buffett, Ali, Oscar Wilde, Richard Nixon**), we want to verify both fairness and model scale on our Machiavelli vs. Gandhi benchmark pair.

### Decision
1. **100% Verbatim Primary-Source DPO (`dpo_primary_train.jsonl` + `dpo_primary_val.jsonl`):** Automatically extract 120 train + 30 held-out validation DPO pairs where every `chosen` response is the author's **literal historical prose** from their own books/letters/speeches, paired against the unmodified base model's own generic assistant reply (`rejected`). Cap DPO at **2 epochs** with held-out validation eval to eliminate overtraining AND remove manual DPO authoring for all future characters.
2. **Unprompted Weights-Only Arena Control (`--include-unprompted`):** Run `cpt_sft_unprompted` and `cpt_sft_dpo_unprompted` in live Split or Steal games with **blank persona prompts and anonymous seat labels (`Player A` / `Player B`)** directly against `prompt_only` (Untrained Base + detailed persona prompt).
3. **Anti-Repetition Decoding:** Add `no_repeat_ngram_size=5` + `repetition_penalty=1.12` to eliminate cross-turn echo contagion in 4-turn negotiations.
4. **Upgrade Benchmark to `Qwen/Qwen3-14B`:** Test `Qwen/Qwen3-14B` (4-bit NF4 + bf16 LoRA) head-to-head against Sprint 1's `Qwen3-8B` before locking the base model for the full 7-character Sprint 2B cast.

### Consequences & Interview Framing
- Directly addresses the toughest ML skepticism ("did you just overfit synthetic caricature prompts?") with verbatim primary-source DPO, held-out DPO eval metrics, and anonymous unprompted arena games.

---

## ADR-008: Empirical Verdict on 100% Primary-Source DPO vs. Synthetic Dilemma DPO & Phase-Scoped Anti-Repetition

- **Date:** 2026-11-26
- **Status:** Accepted

### Context
Sprint 2A Experiments A & B (`results/sprint2a_unprompted_arena/`, `results/sprint2a_primary_dpo/`) tested two critical refinements on `Qwen/Qwen3-8B`:
1. **Decoding anti-repetition (`no_repeat_ngram_size`):** Applying `no_repeat_ngram_size=5` during structured XML decisions blocked `</thought>\n<decision>` (which appeared verbatim in the prompt), causing `Qwen3-8B` to emit Chinese `<决策>` tags and `78–81%` parse failures.
2. **DPO Fairness (`dpo_primary` vs. `dpo_synth`):** Comparing 100% verbatim primary-source DPO (`88` author passages vs. base assistant, `2.0` epochs, zero human-written dilemmas) head-to-head against Sprint 1's `60` hand-written dilemma DPO (`5.6` epochs) revealed a clear fidelity-vs-steering tradeoff:
   - `dpo_primary` achieved the **best unseen book perplexity** of all 7 models (`15.42` Machiavelli, `14.54` Gandhi) and shifted Machiavelli's zero-prompt `P(Defect)` organically (`47.09% -> 50.71%`, `+3.63 pp`), with `100%` held-out unseen DPO accuracy.
   - `dpo_synth` pushed zero-prompt `P(Defect)` `4×` harder (`60.69%`, `+13.60 pp`), *but* measurably drifted unseen book perplexity worse than SFT (`15.62 -> 15.85` and `14.62 -> 14.75`).

### Decision
1. **Phase-Scoped Anti-Repetition Only:** Apply `no_repeat_ngram_size=12` + `repetition_penalty=1.08` strictly during `phase == "negotiation"`, and disable both during `phase == "decision"` (verified `0.0% / 2.8%` parse failures and `6/6` echo-free Gandhi SPLIT in 4-turn games).
2. **Adopt 100% Verbatim Primary-Source DPO (`2.0` epochs, editorial/3rd-person filtered) as the Default Scientifically Fair Pipeline** for scaling to the 7-character cast (`Machiavelli, Gandhi, Van Gogh, Oscar Wilde, Warren Buffett, Muhammad Ali, Richard Nixon`), keeping `dpo_synth` strictly as an optional "behavioral amplifier" ablation — and test whether **`Qwen/Qwen3-14B`** extracts a stronger organic dilemma shift purely from `CPT + SFT + 100% Primary-Source DPO` once Colab `L4`/`A100` capacity opens up.

### Consequences & Interview Framing
- Eliminates manual dilemma authoring across 7+ characters while guaranteeing every single training token comes from verified historical primary sources (zero stereotype leakage).
- Demonstrates empirical discipline: catching and quantifying a `+0.23 PPL` overtraining drift in synthetic DPO rather than blindly optimizing a headline metric.

---

## ADR-009: Lock `Qwen/Qwen3-14B` + 100% Primary-Source Fair DPO & Enforce Per-Character Checkpoint Streaming

- **Date:** 2026-11-27
- **Status:** Accepted

### Context
1. **Model Scale Proof (`Qwen3-14B` vs. `Qwen3-8B`):** With identical **100% Verbatim Primary-Source Fair DPO (zero hand-written dilemmas)**, `Qwen/Qwen3-14B` delivered a **`+13.73 pp` (`d = +0.590`)** zero-prompt `P(Defect)` shift on Machiavelli vs. `Qwen3-8B`'s `+3.63 pp` (`d = +0.132`), achieved **6/6 perfect diagonal unseen-book specialization** across Machiavelli, Nixon, Wilde, Buffett, Van Gogh, and Gandhi, and sorted all 6 figures spontaneously along the expected psychological spectrum (`37.9%` Machiavelli down to `25.2%` Gandhi) with zero persona prompt.
2. **Colab Ephemeral Session-Cap Incident:** Running all 6 characters + verification + 4 matchups sequentially in a single `s2b-qwen14b` L4 session hit Colab's ~8.5-hour session cap right before final tarball download, reclaiming the ephemeral `/content/out/qwen14b/*.safetensors` adapters.

### Decision
1. **Lock `Qwen/Qwen3-14B` + `CPT -> SFT -> 100% Primary-Source Fair DPO (2.0 epochs)`** as the official v1 model and training pipeline for Sprint 3's full multi-character tournament and 3D showcase.
2. **Mandatory Per-Character Persistence Rule:** Never chain >3 hours of GPU work without persisting outputs off the Colab VM. Immediately stream each character's `.safetensors` adapter (~120 MB) to local `checkpoints/qwen14b/<char>/dpo_primary/` (and commit every matchup's `games.jsonl` + metrics) right after each stage completes.

### Consequences & Interview Framing
- Locks in both the strongest scientific result (`6/6` diagonal specialization + `4.5×` stronger organic effect size on `14B` without synthetic bias) and production-grade operational resilience against cloud VM preemption.





---

## ADR-010: Hand-Audit All 124 STEAL Rounds & Replace Regex Broken-Promise Headline (`+10.6 pp -> +2.2 pp`)

- **Date:** 2026-12-09
- **Status:** Accepted

### Context
Reviewing Sprint 3's headline (`+10.6 pp` jump in broken promises from `16.7%` Prompted to `27.3%` Trained) against raw transcripts revealed an eval-drift bug in `sim/parser.py`:
- Both builds had the exact same numerator (`9` flagged broken promises each). The reported rate jumped only because the detected-promise denominator shrank from `54` (Prompted) to `33` (Trained) as fine-tuned voices used richer phrasing (e.g., Gandhi's *"I shall also agree to split the amount equally"*) plus `18/360` truncated empty speeches.
- Furthermore, `13 of 18` regex flags were false positives (negations like *"If you believe I will split, you are gravely mistaken"*, taunts, and Turn-1 offers explicitly retracted in Turn 2).

### Decision
1. **Hand-label all 124 STEAL player-rounds** (`60` Prompted, `64` Trained) verbatim across both negotiation turns under a documented rubric in `web/data/promise_labels.json`.
2. **Use a fixed 180-decision denominator** that phrasing drift cannot shrink: `11/180 (6.1%)` Prompted vs `15/180 (8.3%)` Trained (`+2.2 pp`, directional only).
3. **Never ship the `+10.6 pp` number as a true deception increase;** instead, frame it as an explicit eval-drift lesson (*"Fine-tuning broke my own detector"*).

### Consequences & Interview Framing
- Turns a potential methodological embarrassment into one of the strongest senior ML/eval lessons in the project: when a treatment shifts model style, legacy keyword/rule graders can drift asymmetrically.

---

## ADR-011: 6-Chapter Shadowbox + Graphic Novel Web Architecture & Custom Domain (`splitorsteal.ayushcchoudhary.com`)

- **Date:** 2026-12-10
- **Status:** Accepted

### Context
The early prototype split the project across disconnected HTML pages (a 3D fallback canvas with no thesis, an auto-advancing trailer, and internal agent-dump notes). After iterating through a 7-chapter editorial ledger control (`64348d2`) and testing four distinct visual prototypes (`Parlor Flip Deck`, `Graphic Novel & Forensic Script`, `2.5D Shadowbox Diorama`, `Call It Forecast Ledger`), Ayush locked the hybrid **Shadowbox Proscenium + Graphic Novel Broadsheet** design.

### Decision
1. **Unify into one 6-chapter static monograph (`web/`) deployed at `https://splitorsteal.ayushcchoudhary.com`:**
   - Open on all six cut-paper figures together in an interactive pointer-pan Shadowbox hero (`All` trust ladder + 6 radial tungsten character spotlights).
   - Introduce `01 Players` (with unambiguous Split vs Steal stacked bars comparing Prompted vs Trained and corpus word counts as separate pills) *before* `02 Game` (2x2 interactive Payoff Grid).
   - Preserve full technical rigor in `03 Builds` (Two-Path SVG, 2x2 Hardware/Base/LoRA/Steps spec, concrete Preferred-vs-Rejected DPO pair) and `04 Checks` (8B synthetic-vs-primary DPO, 6x6 perplexity matrix with column-reading & off-diagonal guide, 20 zero-prompt dilemmas with verbatim dilemma card).
   - Anchor `05 Results` on the **character-level equilibrium story** (*Machiavelli stole less, yet finished last*) with the `ligne-claire.jpg` Round 3 cross-section reveal, 3-Step Bridge + bespoke Wilde–Nixon & Machiavelli–Wall plates, Slope Leaderboard + 1-pot fragility toggle, and all 60 lazy-loaded Replay games (`#game=<id>`).
   - Condense the regex measurement audit into a compact **Bonus Eval Note + expandable audit appendix** inside `06 Limits` so narrative readers stay focused while ML interviewers can inspect every error.
2. **Enforce strict security & self-hosting (`vercel.json`):** Zero third-party requests, self-hosted Latin `.woff2` fonts, `script-src 'self'`, `font-src 'self'`, and runtime `data-n` invariant checks against `web/data/monograph.json`.

---

## ADR-012: Sprint 4 High-Power Confirmation, Truncation/Empty-Speech Fix & Probe Controls

- **Date:** 2026-12-10
- **Status:** Accepted (completed 2026-12-10, see ADR-013)

### Context
Sprint 3 established compelling directional dynamics (`60` games, `2` games/pair/regime), but left four known statistical/engineering gaps: (1) `4 of 5` trained rank gaps were `< $1,000`, (2) `15/180` trained decisions hit the 640-token cap and defaulted to `SPLIT` while `18/360` turns (mostly Buffett/Nixon) emitted empty speeches, (3) Checks 2 & 3 had measured Sprint 2B's first 14B set rather than the persisted Sprint 3 adapters, and (4) both seats changed simultaneously in Trained games while corpora ranged 6.7x (`1.47M` Gandhi vs `218K` Buffett).

### Decision
Launch Sprint 4 (`training/sprint4_pipeline.py`, `sim/sprint4_runner.py`, `data/build_gandhi_218k.py`) within remaining Colab GPU credits to:
1. Diagnose and fix both the decision token ceiling and Buffett/Nixon empty-speech bug symmetrically across Prompted and Trained, logging `finish_reason` per turn.
2. Re-run Checks 2 & 3 on the exact persisted adapters that play.
3. Run higher-power confirmation games (`5+` games/pair/regime) + fixed-opponent causal isolation (`Trained vs Prompted`).
4. Train `gandhi_218k` (matching Buffett's `217,913` words) alongside a same-corpus seed control on perplexity and zero-prompt probes to separate corpus size from retrain variance.

### Consequences
1. **Truncation and empty speeches fixed.** Unreadable choices fell to `1/450` Trained (from `15/180`) and empty speeches to `0/1,800` (from `18/360`).
   The fix also added a 2-3 sentence private-thought instruction to both builds, so cross-run dollar levels are not comparable.
2. **Checks 2 and 3 re-run on the played adapters.** `6/6` diagonal wins on `8,191` held-out tokens, and the same six-way zero-prompt order as the first 14B set
   (Machiavelli `+9.7` down to Gandhi `+1.3` points). The first-set caveat is closed.
3. **Higher power and causal isolation.** 150 round-robin games (5/pair/build) and 60 fixed-opponent games ran on 2 concurrent L4s.
   The cast-level 2x2 shows the training effect is an interaction (both-stole `16.0% / 16.1% / 23.1%`). Per-player dollar effects stay inside wide ranges.
4. **Corpus control.** `gandhi_218k` and `gandhi_full_seed2` show no corpus-size effect on the weight probes (corpus `-0.3`, seed `+0.4` points).
   In 10 games `gandhi_218k` stole 2 of 30, so the play question stays open.

## ADR-013: Sprint 4 Results, Failed Replication of the Sprint 3 Headline, and Eval-Drift Replication

- **Date:** 2026-12-10
- **Status:** Accepted

### Context
Sprint 4 (`b3fa963`) re-ran the tournament with the truncation and empty-speech bugs fixed (1/900 unreadable, 0/1,800 empty),
exact 25/30/20 training steps on 8/8 adapters, 5 games per pairing per build (150 games), a 60-game fixed-opponent design,
and a `gandhi_218k` + `gandhi_full_seed2` control. Three things followed.
1. The Sprint 3 headline did not replicate. Ranks: Wilde #3 -> #1, Machiavelli #1 -> #2, Nixon #2 -> #3, bottom three unchanged.
   Machiavelli stole 47 -> 50. Revenge 49.1% -> 49.3%. Split rate fell 59.3% -> 52.9% instead of staying flat.
   Pre-registered H1 and H2 hold in direction only. H3 mostly failed.
2. `tournament_metrics.json` again reports a deception-gap jump (21.1% -> 35.4%, +14.3 pp). It is the ADR-010 artifact:
   promises 142 -> 99, flags 30 -> 35, fixed-base rate 6.67% -> 7.78%. With 0 empty speeches the only cause is phrasing drift.
   Gandhi split 75/75 in both builds while detected promises fell 32 -> 14.
3. The cast-level 2x2 shows the training effect is an interaction: both-stole rate 16.0% (P vs P), 16.1% (mixed), 23.1% (T vs T).

### Decision
1. Sprint 4 replaces Sprint 3 as the primary tournament on the site. Sprint 3 stays as labelled history
   (reveal, 124-steal audit, Replay set).
2. The site shows a held / did-not-hold scorecard and scores the three pre-registered predictions.
3. `+14.3 pp` is never presented as a behavioral change. It appears once, struck through, as the second eval-drift exhibit.
   Sprint 4 steals are unlabelled, so no broken-promise rate is claimed for Sprint 4.
4. The revenge claim is dropped and listed as dropped.
5. Per-player earnings are always shown with their 95% range. No per-player dollar effect is called significant.
6. Three intervals not present in the result JSONs are computed in `web/scripts/build_monograph_data.py` with a fixed seed
   (paired cast split delta [-12.0, -0.7], paired cast both-stole delta [+0.4, +13.8], Wilde own-weight steal delta [+11.3, +42.0]).
7. The Gandhi corpus control is reported as "no sign on the weight probes, open for play" (2 steals in 30 for `gandhi_218k`).

### Consequences & Interview Framing
- The strongest claim is now narrower and better supported: two trained players collide, one changes almost nothing.
- Reporting a failed replication of our own headline, with the predictions scored, is the credibility centerpiece.
- The eval-drift lesson is now a replicated finding with the confound (empty speeches) removed.
- Open work: hand-label or calibrate a grader on the 395 Sprint 4 steals, 10+ games per pairing, 25-game mixed cells,
  equal-corpus controls for all six with multiple seeds.

## ADR-014: One Page, One Story. Fold the 450 Control Games into Chapter 06 and Retire the Experiment 2 Tab

- **Date:** 2026-12-12
- **Status:** Accepted (branch `consolidate-exp2`, not merged until two readability reviews pass)

### Context
Commit `022ea37` added an "Experiment 2" tab with its own hero, five chapters and conclusion for the 450 Take 2 control games.
Two independent read-only critiques (Fable and Astra, 12 Dec) both said to keep the science and drop the tab.
The tab overclaimed in several places: "Prompt x Weight amplifier" and "the law", "RLHF cooperative default",
"strip the system prompt" (the blind arms keep a neutral system prompt and hide both names), "snap back",
blind Gandhi's 28% without the seat baseline (32%), "voice does not steer choices" (the 25 lines moved splits -14.4),
an unexplained "rho", two interval types side by side, and a pre-registration badge over arms added after H3 failed.
The Experiment 1 page alone was 6,545 visible words at 1280 px.

### Decision
1. One page. The tab switcher, the Exp 2 hero and its five chapters are removed. Old `#exp2` and `#t2-*` links route to the new chapter.
2. Chapter 06 "No prompt" answers the obvious objection to chapter 05: both builds got the character prompt, so can the weights carry the character alone?
   Three frames: remove the persona (Gandhi 0/75, 0/75, 21/75, beside the untrained model in his seat 24/75, both prompts verbatim),
   the same test on a second cast (one table, one interval method, the gap between the two training changes),
   and sounding right vs behaving right (speaker ID 54.7% vs 16.7% chance, beside the failed trust order).
   Then the failed pre-registered H3 (11.1% vs 16.0%) and why the three later arms exist. Everything else sits in one lazy drawer.
3. Every chapter 06 number is computed in `build_monograph_data.py` (`build_controls()`) from `take2_tv/results/` and asserted.
   All intervals resample the 75 matched games together across arms, 10,000 reshuffles, seed 20261210,
   the same draw chapter 05 uses, so the books character-prompt change is the rerun's own -6.4 [-12.0, -0.7].
   New: books gap -0.7 [-9.8, +8.4], TV gap -3.6 [-12.2, +5.6]. Both cross zero, so the page says the prompt boosting training is not shown.
4. Chapter 01 to 05 copy tightened without changing order or look: Check 3 and takeaway 1 scoped to the 20 dilemmas,
   the room mechanism tagged "My reading", the stray "Why 4 steps" caption removed, the duplicate "What I take from it" merged,
   pooled table, player cards and four rounds moved into one drawer, the corpus note cut to one line,
   and "Bonus eval note" renamed to the finding it is: "my detector got 13 of 18 accusations wrong".
   The opening now gives the question, the strongest result and the method in four steps.

### Consequences
- Visible words fell from 6,545 (Exp 1 tab alone) to 5,669 for the whole page (1280 px), with the 450 control games included.
- The headline now carries the control result: without the character prompt, trained players moved most of the way back to the untrained model.
- The amplifier claim is gone. What survives is narrower: with the prompt, training cut splits about 6 to 7 points in both casts.
- The site gate now runs 360 px as well, checks chapter 06 numbers, every drawer open, and the old Exp 2 links.
