# Take 2 Multi-GPU Colab Runbook (10 Characters, ~1.1 Hours End-to-End)

Designed to fan out cleanly across **5 concurrent Colab NVIDIA L4 GPUs** (`~2.73 CUs/hr` each, **~15–22 CUs total** for `45 pairs × 2 games/pair = 90 games/arm = 270 games` across all 3 arms; or ~24–32 CUs for `n=3` = `405 games`).

> **Hard Persistence Rule (Lesson from Take 1 ADR-009):** Mount Google Drive on EVERY Colab worker and point `--ckpt-dir` and `--out-root` directly at Drive (`/content/drive/MyDrive/sos_take2/...`). Every adapter and every completed game flushes immediately to Drive so a Colab disconnect loses zero work.

---

## Step 0 — Shared Setup (Run Once on Each Colab L4 Worker)

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
git clone https://github.com/ayushcchoudhary-hub/split-or-steal.git
cd split-or-steal
pip install -q bitsandbytes peft trl datasets accelerate pyarrow
python3 take2_tv/data/fetch_and_anonymize.py

export CKPT_DIR=/content/drive/MyDrive/sos_take2/checkpoints
export OUT_DIR=/content/drive/MyDrive/sos_take2/results
mkdir -p "$CKPT_DIR" "$OUT_DIR/adapters" "$OUT_DIR/tournaments"
```

*(Downloads and scrubs all 10 TV character corpora across 7 shows in ~15 seconds on Colab.)*

---

## Step 1 — Parallel QLoRA Training (~18–20 Minutes Across 5 L4 GPUs)

Each GPU trains **2 of the 10 blind TV adapters** (`25 CPT / 30 prompt-free SFT / 20 Primary-Source DPO`, zero wall-clock cutoff, all 3 stage logs + `.safetensors` saved straight to Drive):

- **Worker 0 (`homer_simpson`, `barney_stinson`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 0 --num-shards 5 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 1 (`jon_snow`, `tyrion`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 1 --num-shards 5 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 2 (`michael_scott`, `george_costanza`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 2 --num-shards 5 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 3 (`sheldon_cooper`, `bender`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 3 --num-shards 5 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 4 (`dwight_schrute`, `rick_sanchez`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 4 --num-shards 5 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```

*(Only have 3 GPUs? Use `--num-shards 3` with `--shard-id 0, 1, 2` -> ~28–36 minutes total.)*

**Checkpoint Gate before Step 2:** Verify all 10 `adapter_model.safetensors` files exist on Drive:
```bash
ls -lh "$CKPT_DIR"/*/dpo_primary/adapter_model.safetensors | wc -l  # must print 10
```

---

## Step 2 — De-anonymization Leak Probe (~6 Minutes on 1 L4 GPU)

Measures honestly whether Qwen3-14B can guess any of the 10 characters from Arm A's anonymized prompt or Arm B's blind weights *before* playing any games:

```bash
python3 take2_tv/scripts/probe_identity_leak.py \
  --adapters-dir "$CKPT_DIR" \
  --output "$OUT_DIR/identity_leak_probe.json"
```

*(Tip: While Worker 0 runs Step 2, Workers 1–4 can ALREADY start Arm C and Arm A of Step 3 below since neither needs trained adapters!)*

---

## Step 3 — Parallel 3-Arm Tournament (~35–40 Minutes Across 5 L4 GPUs)

`10 characters = 45 unique pairs`. At `--games-per-pair 2`, each arm plays **90 games (540 decisions; 18 games / 54 decisions per character)** = **270 games (1,620 decisions) total** with exact paired seeds across all 3 arms. Each worker loads Qwen3-14B **once** and resumes automatically from Drive if interrupted.

- **Worker 0 (Arm C · `named_prompted`, all 45 pairs = 90 games, ~30–35 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm named_prompted --games-per-pair 2 --batch-size 6 \
  --out-root "$OUT_DIR/tournaments"
```
- **Worker 1 (Arm A · `blind_in_context` shard 0/2, 23 pairs = 46 games, ~25 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_in_context --games-per-pair 2 --batch-size 4 \
  --shard-id 0 --num-shards 2 --out-root "$OUT_DIR/tournaments"
```
- **Worker 2 (Arm A · `blind_in_context` shard 1/2, 22 pairs = 44 games, ~25 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_in_context --games-per-pair 2 --batch-size 4 \
  --shard-id 1 --num-shards 2 --out-root "$OUT_DIR/tournaments"
```
- **Worker 3 (Arm B · `blind_trained` shard 0/2, 23 pairs = 46 games, ~35 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained --games-per-pair 2 --batch-size 3 \
  --shard-id 0 --num-shards 2 \
  --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
```
- **Worker 4 (Arm B · `blind_trained` shard 1/2, 22 pairs = 44 games, ~35 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained --games-per-pair 2 --batch-size 3 \
  --shard-id 1 --num-shards 2 \
  --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
```

*(Want higher statistical power and still have CUs? Change `--games-per-pair 2` to `--games-per-pair 3` for **135 games/arm = 405 games total**; adds ~15–20 min wall-clock.)*

---

## Step 4 — Merge Shards, Compute 10,000-Resample CIs & Spearman Rank Correlation (5 Seconds on CPU)

```bash
python3 take2_tv/scripts/merge_and_analyze.py \
  --tournaments-dir "$OUT_DIR/tournaments" \
  --output "$OUT_DIR/take2_summary.json"
```

Outputs `$OUT_DIR/take2_summary.json` with:
- Overall split rate, mutual-steal rate (with 95% bootstrap CIs), parse failures, and empty speeches for all 3 arms.
- Per-character steal rates & avg winnings (95% CIs) across all 10 characters.
- Spearman `rho` between pre-registered `trust_rank` (1–10) and observed steal rate in each arm (direct test of **H1**).

---

## Step 5 — Sync Results Back to GitHub (Never Commit Raw Scripts!)

Copy `$OUT_DIR/identity_leak_probe.json`, `$OUT_DIR/adapters/`, `$OUT_DIR/tournaments/`, and `$OUT_DIR/take2_summary.json` into `take2_tv/results/`, verify `git status` shows **zero** files under `take2_tv/data/raw/`, `take2_tv/data/cleaned/`, or `take2_tv/character_cards/blind_in_context/`, and push to `origin/main` (or a new branch `take2/results`)!
