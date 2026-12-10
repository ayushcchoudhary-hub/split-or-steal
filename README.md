# Split or Steal — Say vs. Do in Persona-Trained LLMs

**Live interactive site:** [splitorsteal.ayushcchoudhary.com](https://splitorsteal.ayushcchoudhary.com)

Six public figures—**Mahatma Gandhi, Vincent van Gogh, Warren Buffett, Oscar Wilde, Richard Nixon, and Niccolò Machiavelli**—each played by the same shared open model (`Qwen/Qwen3-14B`) in two regimes:

1. **Prompted:** unmodified `Qwen3-14B` with a character system prompt.
2. **Trained:** frozen 4-bit `Qwen3-14B` plus a character-specific LoRA adapter (`r=16`, `64.2M` trainable parameters) trained on verbatim primary-source writings (`4.45M` words total across the six corpora; continued pretraining → supervised fine-tuning with the persona prompt dropped → primary-source DPO, with zero game transcripts in training) on a single rented 22 GB NVIDIA L4 cloud GPU.

Each of the **15 unique pairs** played **4 complete three-round games** (`2` Prompted, `2` Trained — **60 games, 360 decisions total**) with escalating stakes (`$100 → $500 → $1,000`), two negotiation turns per round, private reasoning, and simultaneous `SPLIT` or `STEAL` choices.

## Key Findings

- **Every player changed rank—and Machiavelli stole less, yet finished last.** Overall splits barely budged (`120/180 = 66.7%` Prompted vs. `116/180 = 64.4%` Trained), masking a 6-of-6 leaderboard inversion. Trained Machiavelli stole *less* (`16 → 14`), yet crashed from `#2 ($7,450)` to `#6 ($4,700)` because Wilde and Van Gogh stopped folding, turning his haul against them from `$3,400` into `$100` across six `$0` mutual steals. Oscar Wilde climbed from `#5 ($6,150)` to `#1 ($8,350)` by sweeping `12` uncontested pots (up from `8`), flipping Nixon `$150 → $2,050`.
- **Cleanest weight-shift evidence (no prompt at all).** On 20 order-debiased neutral moral dilemmas with a blank system prompt, 14B primary-source adapters shifted exact next-token `P(selfish)` from base `24.2%` up to `37.9%` (`+13.7 pp`, Machiavelli) down to `25.2%` (`+1.0 pp`, Gandhi), and won `6/6` diagonal held-out perplexity columns (`4,095` unseen tokens per author).
- **Eval-drift lesson: fine-tuning broke the keyword detector.** The automated promise regex (`sim/parser.py`) initially reported a `+10.6 pp` jump in broken promises (`9/54 = 16.7%` Prompted → `9/33 = 27.3%` Trained). Decomposing it showed the numerator never changed (`9` vs. `9`); trained phrasing slipped past the keyword list (`21/26` missed) while `13/18` flags were false positives. Reading all **124 STEAL rounds by hand** (`web/data/promise_labels.json`) against a fixed 180-decision denominator gives **`11/180 (6.1%)` Prompted vs. `15/180 (8.3%)` Trained** (`+2.2 pp`, directional only).
- **Honest limits & Sprint 4 in progress.** `15/180` trained decisions hit the 640-token retry ceiling and defaulted to `SPLIT` (bounding true trained steals at `64..79 / 180`), `4 of 5` trained rank gaps are under one `$1,000` pot, and Checks 2 & 3 measured the first 14B model set prior to Colab timeout. Sprint 4 (`training/sprint4_pipeline.py`, `sim/sprint4_runner.py`) is running higher-power confirmation games, fixed-opponent isolation, and equal-corpus probes.

## Interactive Site (`web/`)

Deployed at **[splitorsteal.ayushcchoudhary.com](https://splitorsteal.ayushcchoudhary.com)** in a 6-chapter broadsheet graphic-novel design with zero third-party network requests, strict CSP (`vercel.json`), light/dark mode, an interactive cut-paper Shadowbox hero, a Round 3 speech-vs-thought cross-section reveal, bespoke matchup plates, all 60 interactive game replays (`#game=<id>`), and a compact eval-audit appendix.

### Rebuild verified web data & preview locally

```bash
# Requires Python >= 3.10; validates all tournament, audit, and training invariants
python3 web/scripts/build_monograph_data.py

# Serve locally
python3 -m http.server 8000 --directory web
```

## Repository Layout

```text
split-or-steal/
├── AGENTS.md / CLAUDE.md # Agent onboarding, ground truth, and strict invariants
├── data/                 # Primary-source corpus fetchers and CPT/SFT/DPO builders
├── training/             # LoRA CPT, SFT, and primary-source DPO training & verification
├── sim/                  # 3-round Split or Steal engine, parser, and multi-LoRA runner
├── results/              # Recorded games.jsonl, tournament metrics, and probe reports
├── web/                  # Self-hosted 6-chapter site + 60 lazy game replays
│   ├── data/             # monograph.json, promise_labels.json (124 hand labels), games/*.json
│   ├── img/              # Shadowbox proscenium, cross-section, matchup plates, 6 portraits
│   └── scripts/          # build_monograph_data.py (invariant-checked data pipeline)
├── docs/                 # DECISIONS.md, WORK_MAP.md, LAB_NOTEBOOK.md, PROJECT_BRIEF_NEON.md
└── vercel.json           # Static deploy config serving web/ with strict CSP
```
