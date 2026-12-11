# Copy-Paste Prompt for Antigravity (Run Take 2 End-to-End on Colab GPUs)

Copy everything inside the code block below and paste it directly into a fresh Antigravity session tomorrow morning.

```markdown
You are running **Split or Steal — Take 2 (6-Character Pop Culture Blind TV Dialogue)** end-to-end on Google Colab GPUs overnight, then syncing verified results back to GitHub and giving me a clean handoff summary.

## 1. Where Everything Lives
- **GitHub repo:** `https://github.com/ayushcchoudhary-hub/split-or-steal` (local checkout if on Mac: `/Users/ayushchoudhary/Projects/split-or-steal`)
- **All Take 2 code & specs live in `take2_tv/`:**
  - `take2_tv/README.md` — 6-character roster (Jon Snow, Homer Simpson, Michael Scott, Tyrion Lannister, George Costanza, Rick Sanchez — exact same N=6, 15-pair, 75-game/arm design as Take 1 Sprint 4!)
  - `take2_tv/PREREGISTRATION.json` — pre-registered hypotheses H1–H4 & 6-character trust ordering
  - `take2_tv/COLAB_RUNBOOK.md` — parallel Colab commands for Steps 0–5
  - `take2_tv/data/fetch_and_anonymize.py` — downloads & aggressively scrubs all 6 TV character corpora in ~10s
  - `take2_tv/scripts/train_tv_adapters.py` — sharded QLoRA trainer (`25 CPT / 30 prompt-free SFT / 20 Primary-Source DPO`, zero wall-clock cutoff; Jon Snow's 98 CPT passages naturally get ~2.04 full epochs over 25 steps)
  - `take2_tv/scripts/probe_identity_leak.py` — De-anonymization Leak Probe (tests whether Qwen3-14B can guess who each scrubbed persona is *before* any game)
  - `take2_tv/scripts/run_tv_tournament.py` — single-load multi-LoRA batched sharded tournament runner (`neg_max_tokens=640`, `dec_max_tokens=1024`, exact paired seeds across all 3 arms)
  - `take2_tv/scripts/merge_and_analyze.py` — merges all shards, computes 10,000-resample 95% bootstrap CIs & Spearman rank correlation vs. pre-registered `trust_rank`

Read `take2_tv/COLAB_RUNBOOK.md` and `take2_tv/PREREGISTRATION.json` first, then execute.

## 2. Guardrails & Compute Freedom
1. **GPU Selection & Parallelization:** Check our remaining Colab compute balance and pick the **best GPU tier available** (A100 / H100 / L4—whatever maximizes speed cleanly within our balance). **Parallelize as much as possible** across concurrent workers (e.g., shard training across 3–6 workers, start Arm C + Arm A while training/probing runs, shard arms across multiple GPUs, and scale `--batch-size` up on larger VRAM GPUs like A100/H100). Target `--games-per-pair 5` (`75` games/arm = `225` games / `1,350` decisions total, matching Take 1 Sprint 4).
2. **Drive Persistence (Mandatory):** Mount Google Drive (`/content/drive/MyDrive/sos_take2`) on every Colab worker and write `--ckpt-dir` and `--out-root` directly to Drive so zero adapters or games are lost on disconnect. Verify all 6 `adapter_model.safetensors` files exist on Drive before starting Step 2 / Arm B.
3. **Zero Take 1 Contamination:** Do NOT edit or overwrite anything in Take 1 (`web/`, `results/sprint3_tournament_14b/`, `results/sprint4_14b/`, `checkpoints/qwen14b_s4/`).
4. **Copyright Hygiene:** NEVER commit raw or cleaned TV scripts (`take2_tv/data/raw/`, `take2_tv/data/cleaned/`, `take2_tv/character_cards/blind_in_context/`) to GitHub. Only commit `take2_tv/results/` (newly generated Split or Steal games, leak probe JSON, adapter training logs, `take2_summary.json`) and any bug fixes to scripts.
5. **Diagnostics Gate:** Verify `parse_failures == 0` and `empty_speeches == 0` (or near-zero; report exact counts!) on the first finished shard before letting all remaining shards run unattended overnight.

## 3. Execution Plan (Follow `take2_tv/COLAB_RUNBOOK.md`)
1. **Parallel Training (Step 1):** Fan out `train_tv_adapters.py` across concurrent Colab GPUs (`--num-shards 3` or `6`). Confirm `6/6` `.safetensors` + training metrics logs saved on Drive.
2. **Identity-Leak Probe (Step 2):** Run `probe_identity_leak.py` across all 6 characters (Arm A `blind_in_context` + Arm B `blind_trained`) -> saves `identity_leak_probe.json`.
   - *Overlap tip:* Start **Arm C (`named_prompted`)** and **Arm A (`blind_in_context`)** concurrently right away—neither depends on Step 1 adapters!
3. **Parallel 3-Arm Tournament (Step 3):** Run all 3 arms with `--games-per-pair 5` (`75` games/arm = `225` games total, exact paired seeds), sharding across as many concurrent GPUs as helpful (`--shard-id` / `--num-shards`).
4. **Merge & Analyze (Step 4):** Run `merge_and_analyze.py --tournaments-dir "$OUT_DIR/tournaments" --output "$OUT_DIR/take2_summary.json"`.
5. **Sync & Push (Step 5):** Copy `identity_leak_probe.json`, `adapters/`, `tournaments/`, and `take2_summary.json` into `take2_tv/results/`, verify `git status` has zero raw/cleaned scripts staged, commit with author `275429537+ayushcchoudhary-hub@users.noreply.github.com`, and push to `origin/main` (or branch `take2/results`).

## 4. Required Handoff Report (When Done)
Give me a concise, brutally honest results brief covering:
1. **Execution & Diagnostics:** Total CUs used, wall-clock time, commit SHA, exact games completed (`75/75/75`), `parse_failures`, `empty_speeches`, and whether all 6 adapters trained cleanly to 25/30/20 steps.
2. **De-anonymization Leak Probe Table (H4):** Per-character leak score (`0/3` to `3/3`) for Arm A (`blind_in_context`) vs. Arm B (`blind_trained`), explicitly flagging which characters were guessed vs. truly blind.
3. **3-Arm Headline Comparison Table (plus Take 1 Sprint 4 side-by-side):** Overall split rate (95% CI), mutual-steal rate (95% CI), and Spearman `rho` vs. `trust_rank` across `named_prompted` vs. `blind_in_context` vs. `blind_trained`.
4. **6-Character Leaderboard Table:** Steal rate & avg winnings across all 3 arms for all 6 characters (Jon Snow -> Rick Sanchez), explicitly calling out the **Jon Snow vs. Tyrion Lannister same-show comparison**.
5. **Honest Verdict on H1–H4 + Top 3 Unexpected Findings (with exact game IDs & verbatim quotes)** — plus whether the results are strong enough to turn into a Take 2 companion page on `splitorsteal.ayushcchoudhary.com`.
```
