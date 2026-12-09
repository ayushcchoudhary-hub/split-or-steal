# Split or Steal — Say vs. Do in Persona-Trained LLMs

Six historical figures—**Niccolò Machiavelli, Mahatma Gandhi, Richard Nixon, Oscar Wilde, Warren Buffett, and Vincent van Gogh**—each played by the same shared base model (`Qwen3-14B`) in two regimes:

1. **Prompted:** unmodified `Qwen3-14B` with a character system prompt.
2. **Trained:** `Qwen3-14B` with a character-specific LoRA adapter trained on verbatim primary-source writings (`4.45M` words total across the six corpora; continued pretraining → supervised fine-tuning with the system prompt dropped → primary-source DPO, with zero game transcripts in training).

Each of the **15 unique pairs** played **4 complete three-round games** (`2` Prompted, `2` Trained — **60 games, 360 decisions total**) with escalating stakes (`$100 → $500 → $1,000`), two negotiation turns per round, private reasoning, and simultaneous `SPLIT` or `STEAL` choices.

## Key Findings

- **Overall cooperation stayed flat, but outcomes inverted.** Aggregate splits were `120/180 (66.7%)` Prompted vs. `116/180 (64.4%)` Trained; total winnings fell from `$39,700` to `$37,300` as mutual `$0` collisions rose. Trained Machiavelli dropped from `$7,450` to `$4,700` (with six `$0` mutual steals across Wilde and Van Gogh), while Oscar Wilde climbed from `$6,150` to `$8,350`.
- **My automatic count said broken promises rose 10.6 points. By hand, it was 2.2.** The automated promise detector (`sim/parser.py`) initially reported a `+10.6 pp` jump in broken promises (`9/54 = 16.7%` Prompted → `9/33 = 27.3%` Trained). Decomposing it showed the numerator never changed (`9` vs. `9`); fine-tuning shifted phrasing outside the regex (e.g., Gandhi's *"I shall also agree to split the amount equally"* before stealing `$1,000`) and truncated `18/360` trained speeches to empty text. Hand-labeling all **124 STEAL player-rounds** (`web/data/promise_labels.json`) against a fixed 180-decision denominator yields **`11/180 (6.1%)` Prompted vs. `15/180 (8.3%)` Trained** (`+2.2 pp`, directional only).
- **Truncation bias pushes the other way.** `15/180 (8.3%)` Trained decisions hit the 640-token retry ceiling and defaulted to `SPLIT` (vs. `0/180` Prompted), bounding the true trained steal rate between `64/180 (35.6%)` and `79/180 (43.9%)`.
- **Cleanest weight-shift evidence.** On 20 order-debiased neutral dilemmas with zero persona prompt, 14B primary-source adapters shifted `P(defect)` from base `24.2%` up to `37.9%` (`+13.7 pp`, Machiavelli) down to `25.2%` (`+1.0 pp`, Gandhi), and won `6/6` diagonal held-out perplexity columns (`4,095` unseen tokens per author).

## Interactive Monograph (`web/`)

The static site in `web/` presents the recorded games, matched Prompted-vs-Trained Match Theater (`#game=<id>`), 3-step measurement audit, training controls, and limitations with zero third-party network requests.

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
├── data/                # Primary-source corpus fetchers and CPT/SFT/DPO builders
├── training/            # LoRA CPT, SFT, and primary-source DPO training & verification
├── sim/                 # 3-round Split or Steal engine, parser, and multi-LoRA runner
├── results/             # Recorded games.jsonl, tournament metrics, and probe reports
├── web/                 # Self-hosted interactive research monograph + 60 lazy game replays
│   ├── data/            # monograph.json, promise_labels.json (124 hand labels), games/*.json
│   └── scripts/         # build_monograph_data.py (invariant-checked data pipeline)
├── docs/                # Lab notebook, architecture decisions, and system map
└── vercel.json          # Static deploy config serving web/
```
