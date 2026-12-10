# Project Map, System Architecture & Evolution

A living bird's-eye map of **Split or Steal — Persona Simulation Lab**: how all components connect, how the repository is organized, how the project evolved over time, and every Compute Unit spent along the way.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1: Cast & Corpus (data/)"]
        C1["Primary-Source Texts\n(Public Domain / Clean)"] --> C2["SFT Dialogue Builder\n(Voice & Worldview)"]
        C1 --> C3["DPO Dilemma Builder\n(In-Character vs. Polite RLHF)"]
    end

    subgraph P2["Phase 2: Weight Training (training/)"]
        C2 --> T1["Colab A100/H100\nLoRA SFT"]
        C3 --> T2["Colab A100/H100\nLoRA DPO"]
        T1 --> T2
        T1 --> A1["SFT Adapters"]
        T2 --> A2["SFT+DPO Adapters"]
    end

    subgraph P3["Phase 3: Tournament Engine (sim/)"]
        BASE["Base Instruct Model\n(Prompt-Only Control)"] --> VLLM["vLLM Multi-LoRA Runner\n(Colab A100 / G4 96GB)"]
        A1 --> VLLM
        A2 --> VLLM
        VLLM --> LOGS["Structured Game Logs\n(Negotiation + Thought + Action)"]
    end

    subgraph P4["Phase 4: Analysis & Showcase (results/, audio/, web/)"]
        LOGS --> METRICS["Behavioral Scorecard\n(Betrayal, Revenge, Endgame Delta)"]
        LOGS --> TTS["Open-Source GPU TTS\n(Colab L4 Highlights)"]
        BLEND["Blender Apartment\n(.blend -> .glb)"] --> WEB["Three.js Replay Theater\n+ Analytics Dashboard ($0 Host)"]
        METRICS --> WEB
        TTS --> WEB
    end
```

---

## 2. Repository Map

| Path | Purpose | Current State |
| :--- | :--- | :--- |
| `AGENTS.md` / `CLAUDE.md` | Agent onboarding, ground truth invariants (Sprint 3 first run, Sprint 4 rerun), claims that must never appear, CSP/hygiene rules | Active (2026-12-10) |
| `README.md` | High-level project pitch, live site link, rerun findings, rebuild and QA instructions | Updated (2026-12-10) |
| `PLAN.md` | Master roadmap, GPU budget targets, milestones, and open decisions | Active |
| `CAST_BRAINSTORM_PROMPT.md` | Unbiased prompt used to evaluate and select the final persona roster | Ready for use |
| `docs/DECISIONS.md` | Architecture & Experiment Decision Log (ADRs with tradeoffs & interview context) | Active (`ADR-001` to `ADR-013`) |
| `docs/WORK_MAP.md` | This file — system architecture, repo map, evolution timeline, and CU ledger | Updated (2026-12-10) |
| `docs/LAB_NOTEBOOK.md` | Chronological engineering & experiment log (benchmarks, findings, pivots) | Active (`Entry 001` to `008`, plus addenda) |
| `docs/PROJECT_BRIEF_NEON.md` | Complete interview & NotebookLM-ready narrative + technical breakdown (Neon) | Active (2026-12-10) |
| `docs/CAST_RESEARCH.md` | 3-model (Claude/Gemini/GPT) cast brainstorm synthesis, corpus & rights audit | Active |
| `docs/EXECUTION_PLAN.md` | 5-layer decoupled architecture, model selection & Sprint 1 vertical-slice plan | Sprint 1 Complete |
| `characters/` | Plug-and-play character configs (6 personas) with verified PD / research URLs & `rights_tier` | Active (6 personas) |
| `data/` | Primary-source fetcher (PG, IA, HTML letters), CPT/SFT/Fair DPO builder, `build_gandhi_218k.py` | Verified (4.45M words ingested) |
| `training/` | Silicon benchmark, `CPT -> SFT -> Fair DPO` LoRA trainer, 4-stage proof suite, `sprint3_pipeline.py`, `sprint4_pipeline.py` | Sprint 4 complete, 8 adapters |
| `sim/` | 3-Round Split or Steal engine, hidden-thought parser, Multi-LoRA `round_robin_14b.py`, `sprint4_runner.py` | Sprint 4 complete, 220 games |
| `web/` | 6-chapter monograph, rerun primary, 280 lazy replays, `replay_index.json`, 124 hand-labeled first-run steals (`web/data/promise_labels.json`) | **Live at https://splitorsteal.ayushcchoudhary.com** (rerun version committed locally, awaiting deploy) |
| `results/` | Committed JSON/CSV experiment summaries, verification reports, Sprint 3 metrics, `sprint4_14b/`, `sprint4_adapters/` | Sprint 1 to 4 complete |
| `tools/qa/` | QA gate: `serve_csp.py`, `copy_lint.py` (static checks), `site_gate.mjs` (Playwright, 3 viewports x 2 themes) | Active (2026-12-10) |

---

## 3. Evolution Timeline (How the Project Built Up)

| Date (UTC) | Phase | Milestone | Key Changes / Decisions |
| :--- | :--- | :--- | :--- |
| 2026-11-25 | Phase 0 | Initial repo scaffold (`d941101`) | Established directory layout (`data/`, `training/`, `sim/`, `audio/`, `web/`, `results/`), `.gitignore` for large weights/datasets, `README.md`, and `PLAN.md`. |
| 2026-11-25 | Phase 0 | Cast selection tooling (`eff99e9`) | Added `CAST_BRAINSTORM_PROMPT.md` to run an unbiased, multi-model evaluation of candidate personas with explicit copyright/corpus scoring. |
| 2026-11-25 | Phase 0 | Local env + Colab CLI auth & docs framework (`a6a83a8`) | Verified Python 3.14.7 `.venv` + `google-colab-cli 0.8.0`, completed OAuth sign-in (`1,209.41 CUs` live balance), and initialized `docs/` (`DECISIONS.md`, `WORK_MAP.md`, `LAB_NOTEBOOK.md`). |
| 2026-11-25 | Phase 1 Prep | 3-model cast brainstorm synthesis (`ae58561`) | Synthesized independent Claude, Gemini, and GPT cast evaluations into `docs/CAST_RESEARCH.md` (unanimous 6-persona recommendation, rights/translation audit, proposed final roster). |
| 2026-11-25 | Sprint 1 | Layered plan & Sprint 1 vertical-slice core (`460dd56`, `ADR-005`) | Locked `Qwen/Qwen3-8B` + Machiavelli vs. Gandhi + full-corpus `CPT -> SFT -> DPO` pipeline. Implemented Layers 1 (`characters/`, `data/`), 2 (`training/`), and 3 (`sim/`) in parallel — **39/39 unit tests passing**. |
| 2026-11-25 | Sprint 1 | Corpus ingestion & prose quality filter (`6cdc142`) | Downloaded 12 PD volumes (1.47M words Gandhi, 480K words Machiavelli) via PGLAF mirror + IA; filtered DjVu OCR/index junk down to 0.00%–0.03% noise. |
| 2026-11-25 | Sprint 1 | L4 Silicon Benchmark & Iteration 1 (`8efabd8`, `08c4f27`) | Measured `Qwen/Qwen3-8B` on Colab L4 (`419.6 tok/s` train, `6.57 tok/s` 4-bit gen, `2.33 CUs/hr`). Iteration 1 proved cross-corpus PPL (`-33.1%` / `-25.1%`) while Proofs 3 & 4 caught EOS truncation & system-prompt conditioning leakage. |
| 2026-11-26 | Sprint 1 | Iteration 2 calibration & 14-game live tournament (`ccc552a`, `42df35b`) | Applied `ADR-006` fixes (EOS preservation, `--drop-system-prompt`, gentle CPT + calibrated DPO). Achieved **`+16.44 pp` zero-prompt `P(Defect)` spread** (`60.1%` vs `43.7%`) and ran 14 live 3-round games across 4 regimes (`prompt_only`, `cpt_sft`, `cpt_sft_dpo`, `turns4`). Total spend: **`9.24 CUs`**. |
| 2026-11-26 | Sprint 2A | Anonymous Unprompted Arena Control & 100% Primary-Source Fair DPO (`3f108be`..`a3a411b`, `ADR-008`) | Fixed XML `<decision>` n-gram blocking bug (`78% -> 0–2.8%` parse errors) and 4-turn echo contagion (`6/6` Gandhi SPLIT). Proved weights-only unprompted `machiavelli_dpo` steals `6/6` (`100%`) vs `machiavelli_sft` `2/6` (`33%` R3-only). Proved **100% Primary-Source Fair DPO** (`2.0` epochs) achieves best unseen book PPL (`15.42` / `14.54`) + `+3.63 pp` organic shift without synthetic prose drift. Spend: **`7.22 CUs`**. |
| 2026-11-26–27 | Sprint 2B | 6-Character Corpus (`4.45M` words) + `Qwen/Qwen3-14B` Breakthrough (`16fc1f6`, `988c57b`, `ADR-009`) | Onboarded **Oscar Wilde, Vincent van Gogh, Richard Nixon, Warren Buffett** (`4.45M` words total). Proved `Qwen3-14B` + 100% Fair DPO delivers **`+13.73 pp` (`d = +0.590`)** organic shift (4.5× stronger than `8B`), **6/6 perfect diagonal unseen-book specialization**, and dramatic Machiavelli vs. Nixon `1–1` `$1,000` robberies. Spend: **`19.80 CUs`**. |
| 2026-11-27 | Sprint 3 | 6 Persistent `Qwen3-14B` Fair DPO Adapters + 60-Game 15-Pair Round-Robin (`f871de3`..`ae9fd53`) | Enforced `ADR-009` via detached `training/sprint3_pipeline.py`: trained and streamed all **6 `123 MB` `.safetensors` adapters** to local `checkpoints/qwen14b/`, then ran all **15 pairings × 2 games × 2 regimes (`60` games, `360` decisions, `720` speeches)** in `sim/round_robin_14b.py`. Spend: **`27.41 CUs`**. |
| 2026-12-09 | Audit & Monograph | 124-Steal Hand Audit & Invariant-Checked Web Monograph (`c1e7259`..`64348d2`, `ADR-010`) | Audited `sim/parser.py` and discovered regex denominator drift (`9/54` vs `9/33` = `+10.6 pp`, `13/18` false positives, `21/26` missed). Hand-labeled all 124 STEAL rounds (`web/data/promise_labels.json`) → `+2.2 pp` (`11/180` vs `15/180`). Built `web/scripts/build_monograph_data.py` + 7-chapter editorial ledger + 6 WSJ hedcut portraits. |
| 2026-12-10 | Redesign & Launch | 6-Chapter Shadowbox + Graphic Novel Site Live at `splitorsteal.ayushcchoudhary.com` (`7b4aabf`..`f4cba88`, `ADR-011`) | Explored 4 visual prototypes (`experiments/visual-directions`), built & merged the **Shadowbox Proscenium + Graphic Novel** hybrid (`All` trust ladder + 6 tungsten spotlights, Split/Steal bars, `ligne-claire.jpg` cross-section reveal, Wilde–Nixon & Machiavelli–Wall plates, Hardware/LoRA/DPO recipe, Check 2/3 reading guides, compact Eval Note inside Ch 06). Attached `splitorsteal.ayushcchoudhary.com` + OG/Twitter cards. |
| 2026-12-10 | Sprint 4 (Complete) | Rerun: High-Power Confirmation, Truncation/Empty-Speech Fix, 2x2 Isolation & Equal-Corpus Probes (`b3fa963`, `ADR-012`, `ADR-013`) | 150-game round robin + 60 fixed-opponent + 10 `gandhi_218k` games, 8 adapters at exact 25/30/20 steps. Splits `267/450 → 238/450` (`-6.4` points `[-12.0, -0.7]`), both-stole `36/225 → 52/225` (`+7.1` `[+0.4, +13.8]`). Mixed tables: both-stole `16.0% / 16.1% / 23.1%`. All six per-player dollar ranges cross zero. Same zero-prompt order on the played adapters. Keyword detector drifted again (`+14.3 pp` reported, `+1.1` on a fixed base). Sprint 3 rank-flip headline did not replicate. Spend: **`36.18 CUs`**. |
| 2026-12-10 | Site v2 | Rerun-primary monograph | Rerun leads the site, first run kept as labelled history. New: held / did-not-hold scorecard, Check 4, 95% range leaderboard, mixed-table 2x2, Gandhi rerun wall and ledger, second eval-drift exhibit, four-set Replay over 280 games, `tools/qa/` gate. |

---

## 4. Compute & Cost Ledger (Silicon Receipt)

Target v1 budget: **~35–75 CUs** (kept well under 20% of a 1,000 CU/month Google AI Ultra allowance).

| Date (UTC) | Phase | Workload | Hardware | Duration | Live Rate (CU/hr) | CUs Spent | Balance After | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-11-25 | Phase 0 | Baseline OAuth & balance check | None (0 active) | — | 0.00 | 0.00 | **1,209.41** | Initial verified balance via `colab usage`. Supported CLI GPUs: `T4`, `L4`, `G4`, `A100`, `H100`. |
| 2026-11-25 | Sprint 1 | Allocation check (`A100`, `G4`) | None (`503` pool) | — | 0.00 | 0.00 | **1,209.41** | Temporary 503 capacity on A100/G4; guaranteed teardown logged `0.00` CUs spent. |
| 2026-11-25–26 | Sprint 1 | Full Vertical Slice: `Qwen3-8B` benchmark + v1 train/verify + v2 train/verify + 14 live 3-round games (`bench-l4-b78de`) | NVIDIA L4 (22 GB) | ~3h 58m | 2.33 | **9.24** | **1,200.17** | Single warm L4 session via `colab ssh`; terminated cleanly (`Active assignments: 0`). 0.76% of starting balance! |
| 2026-11-26 | Sprint 2A | Experiments A & B: Debugged + clean 12-game Anonymous Unprompted Arena + 293-prompt base harvest + 2× 100% Primary-Source Fair DPO + 7-model 4-stage verification (`s2a-14b`) | Tesla T4 (15 GB) | ~5h 49m | 1.24 | **7.22** | **1,192.95** | Terminated cleanly (`Active assignments: 0`). Cumulative spend: `16.46 CUs` (`1.36%`). |
| 2026-11-26 | Sprint 2A | Allocation probes (`L4`, `A100`, `G4`, `H100`) for `Qwen3-14B` | None (`503` pool) | — | 0.00 | 0.00 | **1,192.95** | All 4 high-VRAM pools temporarily at capacity (`15:50 UTC`); `0.00` CUs spent. |
| 2026-11-26–27 | Sprint 2B | `Qwen/Qwen3-14B` Scale-Up: 6 characters trained (CPT + SFT + 100% Fair DPO) + 2-cast & 6-cast 4-stage verification + 10-game Machiavelli/Gandhi arena + Machiavelli/Nixon & Buffett/Wilde matchups (`s2b-qwen14b`) | NVIDIA L4 (22 GB) | ~8h 30m | 2.33 | **19.80** | **1,173.15** | Auto-reclaimed at Colab ~8.5h session cap (`Active assignments: 0`). Cumulative project spend: **`36.26 CUs`** (**`3.00%`** of starting balance; `97.0%` untouched!). |
| 2026-11-27 | Sprint 3 | Full 6-Cast Persistence & 15-Pair Round-Robin: 6 `Qwen/Qwen3-14B` Fair DPO adapters streamed locally (`6 × 123 MB`) + 60 live 3-round games (`30 Prompt-Only` + `30 14B Fair DPO`, `360` decisions, `720` speeches) (`s3-14b`) | NVIDIA L4 (22 GB) | ~11h 46m | 2.33 | **27.41** | **1,145.74** | Includes ~45m (`1.78 CUs`) initial `colab exec` websocket hang diagnosed & fixed in `7f54933`. Terminated cleanly via `--stop-on-exit` (`Active assignments: 0`, `0.00/hr`). Cumulative project spend: **`63.67 CUs`** (**`5.26%`** of starting balance; **`94.7%`** untouched!). |

| 2026-12-10 | Sprint 4 | `s4-l4-1`: Machiavelli, Gandhi, Nixon adapters (3 stages each) | NVIDIA L4 (22 GB) | — | 2.73 | **7.10** | **1,137.27** | Sprint 4 baseline 1,144.37. |
| 2026-12-10 | Sprint 4 | `s4-l4-2`: Wilde, Buffett, Van Gogh adapters, 6x6 verify, smoke, `gandhi_218k`, `gandhi_full_seed2`, Gandhi probes, 10 control games | NVIDIA L4 (22 GB) | — | 2.73 | **14.96** | **1,122.31** | |
| 2026-12-10 | Sprint 4 | `s4-p2-prompt`, `s4-p2-trained`, `s4-p3-fixed-par`: 150-game round robin + 60-game fixed opponent on 2 concurrent L4s | 2 x NVIDIA L4 | — | 5.46 | **14.12** | **1,108.19** | Sprint 4 total **36.18 CUs** (`cu_receipt.json`), cap 120. |

**Reconciliation note.** Sprint 4 baseline was 1,144.37, which is 1.37 below the Sprint 3 closing balance of 1,145.74 (unlogged drift between sprints). Ledger rows sum to **99.85 CUs** (63.67 through Sprint 3 plus 36.18 in Sprint 4). Balance delta from the original 1,209.41 is **101.22 CUs** (8.37%).

*Every future Colab job will append a row here with before/after `colab usage` readings so total spend is auditable down to 0.01 CU.*
