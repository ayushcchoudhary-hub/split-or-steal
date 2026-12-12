# Split or Steal — Say vs. Do in Persona-Trained LLMs

**Live interactive site:** [splitorsteal.ayushcchoudhary.com](https://splitorsteal.ayushcchoudhary.com)

Six public figures—**Mahatma Gandhi, Vincent van Gogh, Warren Buffett, Oscar Wilde, Richard Nixon, and Niccolò Machiavelli**—each played by the same shared open model (`Qwen/Qwen3-14B`) in two regimes:

1. **Prompted:** unmodified `Qwen3-14B` with a character system prompt.
2. **Trained:** frozen 4-bit `Qwen3-14B` plus a character-specific LoRA adapter (`r=16`, `64.2M` trainable parameters) trained on verbatim primary-source writings (`4.45M` words total across the six corpora; continued pretraining → supervised fine-tuning with the persona prompt dropped → primary-source DPO, with zero game transcripts in training; exactly 25 CPT, 30 SFT and 20 DPO steps for every adapter, all stage logs saved) on a single rented 22 GB NVIDIA L4 cloud GPU.

Each of the 15 unique pairs played **10 complete three-round games in the rerun** (5 Prompted, 5 Trained, same seeds: **150 games, 900 decisions**), after a first run of 60 games. Two side tests add 70 more: 60 mixed-table games (one trained player vs one prompted player) and 10 games with a Gandhi trained on Buffett's word count. Stakes escalate `$100 → $500 → $1,000`, with two negotiation turns per round, private reasoning, and simultaneous `SPLIT` or `STEAL` choices.

## Key Findings

1. **Trained players stole more and burned more pots.** Splits `267/450 (59.3%)` → `238/450 (52.9%)`, `-6.4` points, paired 95% range `[-12.0, -0.7]`. Both-stole rounds `36/225` → `52/225`, `+7.1` points `[+0.4, +13.8]`. Round 1 steals `28.0%` → `40.7%`.
2. **It takes two trained players.** Mixed tables: both stole in `16.1%` of rounds, against `16.0%` with no trained player and `23.1%` with two. Head to head, trained seats won 24, lost 23, tied 13. Machiavelli: `$850 → $850 → $736` a game (own weights `$0`, trained room `-$114`, point estimates, ranges about ±$400). Wilde's own weights raised his steal rate `60.0% → 86.7%` (`+26.7` points `[+11.3, +42.0]`).
3. **Who won is not settled.** Wilde `+$158` a game `[-74, +390]`, Buffett `+$106 [-68, +284]`, Machiavelli `-$114 [-304, +78]`, Nixon `-$142 [-322, +36]`. All six ranges cross zero. The first run's "every player changed rank, Machiavelli finished last" did not replicate (rerun ranks: Wilde #3 → #1, Machiavelli #1 → #2, Nixon #2 → #3, bottom three unchanged).
4. **Weights moved with no prompt, twice.** On the exact adapters that played: 6/6 diagonal held-out perplexity wins (`8,191` tokens per author) and the same six-way zero-prompt order as the first 14B set (Machiavelli `+9.7`, Wilde `+7.8`, Nixon `+7.5`, Buffett `+7.0`, Van Gogh `+1.7`, Gandhi `+1.3` points over a `24.2%` base).
5. **Eval drift, replicated.** The keyword detector reported `+10.6 pp` in the first run (hand labels: `+2.2 pp`) and `+14.3 pp` in the rerun (`30/142 → 35/99`). With 0 empty speeches in the rerun, the cause is phrasing drift alone: detected promises fell `142 → 99` while flags moved `30 → 35` (`6.7% → 7.8%` on a fixed 450-decision base). Gandhi split `75/75` in both builds while detected promises fell `32 → 14`.
6. **The weights did not carry the character on their own (450 control games, `take2_tv/`).** With a neutral prompt and both names hidden, trained players split `73.8%` (books) and `76.2%` (a second, TV cast) against `79.6%` for the untrained model. Gandhi stole `0/75` with his prompt and `21/75` without it, against `24/75` for the untrained model in his seat. With the character prompt, training cut splits by about the same amount in both casts (`-6.4`, `-6.9`). The gap between the two training changes crosses zero in both casts (books `-0.7 [-9.8, +8.4]`, TV `-3.6 [-12.2, +5.6]`). The pre-registered H3 failed (`11.1%` vs `16.0%` both-stole).
7. **Honest limits.** 5 games per pairing per build. 10 games per mixed cell. Rerun steals (395) are not hand-labelled. The Gandhi corpus control is one seed pair and 10 games, in which the small-corpus Gandhi stole 2 of 30. Dollar levels are not comparable across the two runs.

## Interactive Site (`web/`)

Deployed at **[splitorsteal.ayushcchoudhary.com](https://splitorsteal.ayushcchoudhary.com)** in a 7-chapter broadsheet graphic-novel design with zero third-party network requests, strict CSP (`vercel.json`), light/dark mode, an interactive cut-paper Shadowbox hero, a Round 3 speech-vs-thought cross-section reveal with the rerun of that pairing, a held / did-not-hold scorecard, four training checks, a leaderboard with 95% ranges, the mixed-table 2x2 square, a "Prompt test" chapter with the 450 control games, 280 interactive game replays across four sets (`#game=<id>`), and a two-exhibit eval note.

### Rebuild verified web data & preview locally

```bash
# Requires Python >= 3.10. Validates every tournament, audit and training invariant.
shasum -a 256 web/data/games/*.json > /tmp/sos-first-run-games.sha256   # once, before any change
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 web/scripts/build_monograph_data.py
shasum -a 256 -c /tmp/sos-first-run-games.sha256 | grep -vc ': OK$'      # must print 0

# QA gate (static checks, then Playwright over 3 viewports x 2 themes)
python3 tools/qa/copy_lint.py
NODE_PATH=/path/to/node_modules node tools/qa/site_gate.mjs

# Serve locally with the production headers
python3 tools/qa/serve_csp.py 8000
```

## Repository Layout

```text
split-or-steal/
├── AGENTS.md / CLAUDE.md # Agent onboarding, ground truth, and strict invariants
├── data/                 # Primary-source corpus fetchers and CPT/SFT/DPO builders
├── training/             # LoRA CPT, SFT, and primary-source DPO training & verification
├── sim/                  # 3-round Split or Steal engine, parser, and multi-LoRA runner
├── results/              # Recorded games.jsonl, tournament metrics, and probe reports
├── web/                  # Self-hosted 7-chapter site + 280 lazy game replays
│   ├── data/             # monograph.json, replay_index.json, promise_labels.json (124 hand labels), games/*.json
│   ├── img/              # Shadowbox proscenium, cross-section, matchup plates, 6 portraits
│   └── scripts/          # build_monograph_data.py (invariant-checked data pipeline)
├── tools/qa/             # QA gate: CSP server, static copy lint, Playwright site gate
├── docs/                 # DECISIONS.md, WORK_MAP.md, LAB_NOTEBOOK.md, PROJECT_BRIEF_NEON.md
└── vercel.json           # Static deploy config serving web/ with strict CSP
```
