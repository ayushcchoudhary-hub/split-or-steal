# Copy-Paste Prompt for Antigravity (Run Take 2 End-to-End on Colab GPUs)

Copy everything inside the code block below and paste it directly into a fresh Antigravity session tomorrow morning.

```markdown
You are running **Split or Steal — Take 2 (10-Character Pop Culture Blind TV Dialogue)** end-to-end on Google Colab L4 GPUs in the background, then syncing verified results back to GitHub and giving me a clean handoff summary.

## 1. Where Everything Lives
- **GitHub repo:** `https://github.com/ayushcchoudhary-hub/split-or-steal` (local checkout if on Mac: `/Users/ayushchoudhary/Projects/split-or-steal`)
- **All Take 2 code & specs live in `take2_tv/`:**
  - `take2_tv/README.md` — experiment overview & 10-character roster (7 shows, 0 name leaks)
  - `take2_tv/PREREGISTRATION.json` — pre-registered hypotheses H1–H4 & 10-character trust ordering
  - `take2_tv/COLAB_RUNBOOK.md` — exact multi-GPU parallel Colab commands for Steps 0–5
  - `take2_tv/data/fetch_and_anonymize.py` — downloads & aggressively scrubs all 10 TV character corpora in ~15s
  - `take2_tv/scripts/train_tv_adapters.py` — sharded QLoRA trainer (`25 CPT / 30 prompt-free SFT / 20 Primary-Source DPO`, zero wall-clock cutoff)
  - `take2_tv/scripts/probe_identity_leak.py` — De-anonymization Leak Probe (tests whether Qwen3-14B can guess who each scrubbed persona is *before* any game)
  - `take2_tv/scripts/run_tv_tournament.py` — single-load multi-LoRA batched sharded tournament runner (`neg_max_tokens=640`, `dec_max_tokens=1024`, exact paired seeds across all 3 arms)
  - `take2_tv/scripts/merge_and_analyze.py` — merges all shards, computes 10,000-resample 95% bootstrap CIs & Spearman rank correlation vs. pre-registered `trust_rank`

Read `take2_tv/COLAB_RUNBOOK.md` and `take2_tv/PREREGISTRATION.json` first, then execute.

## 2. Hard Guardrails (Do Not Violate)
1. **Budget:** Target `~15–22 CUs` total on NVIDIA L4 GPUs (`~2.73 CUs/hr` each) using `--games-per-pair 2` (`45 pairs × 2 = 90 games/arm = 270 games` across 3 arms). Hard ceiling: **do not exceed 50 CUs**. If `n=2` finishes well under budget and results look noisy, stop and ask before expanding to `n=3`.
2. **Drive Persistence (Mandatory):** Mount Google Drive (`/content/drive/MyDrive/sos_take2`) on every Colab worker and write `--ckpt-dir` and `--out-root` directly to Drive so zero adapters or games are lost on disconnect. Verify all 10 `adapter_model.safetensors` files exist on Drive before starting Step 2 / Arm B.
3. **Zero Take 1 Contamination:** Do NOT edit or overwrite anything in Take 1 (`web/`, `results/sprint3_tournament_14b/`, `results/sprint4_14b/`, `checkpoints/qwen14b_s4/`).
4. **Copyright Hygiene:** NEVER commit raw or cleaned TV scripts (`take2_tv/data/raw/`, `take2_tv/data/cleaned/`, `take2_tv/character_cards/blind_in_context/`) to GitHub. Only commit `take2_tv/results/` (newly generated Split or Steal games, leak probe JSON, adapter training logs, `take2_summary.json`) and any bug fixes to scripts.
5. **Diagnostics Gate:** Verify `parse_failures == 0` and `empty_speeches == 0` (or near-zero; report exact counts!) on the first finished shard before letting all remaining shards run unattended.

## 3. Execution Plan (Follow `take2_tv/COLAB_RUNBOOK.md`)
1. **Parallel Training (Step 1):** Fan out `train_tv_adapters.py` across **3 to 5 concurrent Colab L4 GPUs** (`--num-shards 5` = 2 chars/GPU, ~18–20 min; or `--num-shards 3` = ~28–36 min). Confirm `10/10` `.safetensors` + training metrics logs saved on Drive.
2. **Identity-Leak Probe (Step 2):** Run `probe_identity_leak.py` across all 10 characters (Arm A `blind_in_context` + Arm B `blind_trained`) -> saves `identity_leak_probe.json`.
   - *Overlap tip:* While Worker 0 runs Step 2 (and even while Step 1 is finishing!), you can already start **Arm C (`named_prompted`)** and **Arm A (`blind_in_context`)** in parallel since neither needs trained adapters.
3. **Parallel 3-Arm Tournament (Step 3):** Run all 3 arms with `--games-per-pair 2` (`270` games total, exact paired seeds):
   - Arm C (`named_prompted`, `batch-size 6`): 1 GPU (or 2 shards)
   - Arm A (`blind_in_context`, `batch-size 4`): 2 shards (`--num-shards 2`)
   - Arm B (`blind_trained`, `batch-size 3`, `--adapters-dir "$CKPT_DIR"`): 2 shards (`--num-shards 2`)
4. **Merge & Analyze (Step 4):** Run `merge_and_analyze.py --tournaments-dir "$OUT_DIR/tournaments" --output "$OUT_DIR/take2_summary.json"`.
5. **Sync & Push (Step 5):** Copy `identity_leak_probe.json`, `adapters/`, `tournaments/`, and `take2_summary.json` into `take2_tv/results/`, verify `git status` has zero raw/cleaned scripts staged, commit with author `275429537+ayushcchoudhary-hub@users.noreply.github.com`, and push to `origin/main` (or branch `take2/results`).

## 4. Required Handoff Report (When Done)
Give me a concise, brutally honest results brief covering:
1. **Execution & Diagnostics:** Total CUs used, wall-clock time, commit SHA, exact games completed (`90/90/90`), `parse_failures`, `empty_speeches`, and whether all 10 adapters trained cleanly to 25/30/20 steps.
2. **De-anonymization Leak Probe Table (H4):** Per-character leak score (`0/3` to `3/3`) for Arm A (`blind_in_context`) vs. Arm B (`blind_trained`), explicitly flagging which characters were guessed vs. truly blind.
3. **3-Arm Headline Comparison Table:** Overall split rate (95% CI), mutual-steal rate (95% CI), and Spearman `rho` vs. `trust_rank` across `named_prompted` vs. `blind_in_context` vs. `blind_trained`.
4. **10-Character Leaderboard Table:** Steal rate & avg winnings across all 3 arms for all 10 characters (Homer Simpson -> Rick Sanchez).
5. **Honest Verdict on H1–H4 + Top 3 Unexpected Findings (with exact game IDs & verbatim quotes)** — plus whether the results are strong enough to turn into a Take 2 companion page on `splitorsteal.ayushcchoudhary.com`.
```
