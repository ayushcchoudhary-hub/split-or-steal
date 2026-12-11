# Take 2 Multi-GPU Colab Runbook (6 Characters · Parallel Overnight Ready)

Matches Take 1 Sprint 4's exact **6-character, 15-pair, 75-game-per-arm design** (`225` games / `1,350` decisions across all 3 arms; `25` games / `75` decisions per character per arm).

Use **whatever best Colab GPU is available** for the remaining compute budget (e.g., A100 / H100 / L4) and **parallelize across as many concurrent workers as Colab allows** (`--num-shards 3` or `6` for training; `--num-shards 2` or `3` per arm for tournaments). On A100/H100 you can also bump `--batch-size 8`–`12` for even faster throughput.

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

*(Downloads and scrubs all 6 TV character corpora across 5 shows in ~10 seconds on Colab.)*

---

## Step 1 — Parallel QLoRA Training (~18 Minutes Across 3 L4 GPUs)

Each GPU trains **2 of the 6 blind TV adapters** (`25 CPT / 30 prompt-free SFT / 20 Primary-Source DPO`, zero wall-clock cutoff; Jon Snow's 98 CPT passages naturally get ~2.04 full epochs over 25 steps):

- **Worker 0 (`jon_snow`, `tyrion`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 0 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 1 (`homer_simpson`, `george_costanza`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 1 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Worker 2 (`michael_scott`, `rick_sanchez`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 2 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```

**Checkpoint Gate before Step 2:** Verify all 6 `adapter_model.safetensors` files exist on Drive:
```bash
ls -lh "$CKPT_DIR"/*/dpo_primary/adapter_model.safetensors | wc -l  # must print 6
```

---

## Step 2 — De-anonymization Leak Probe (~4 Minutes on 1 L4 GPU)

Measures honestly whether Qwen3-14B can guess any of the 6 characters from Arm A's anonymized prompt or Arm B's blind weights *before* playing any games:

```bash
python3 take2_tv/scripts/probe_identity_leak.py \
  --adapters-dir "$CKPT_DIR" \
  --output "$OUT_DIR/identity_leak_probe.json"
```

*(Tip: While Worker 0 runs Step 2, Workers 1 & 2 can ALREADY start Arm C and Arm A of Step 3 below since neither needs trained adapters!)*

---

## Step 3 — Parallel 3-Arm Tournament (~30–40 Minutes Across 3–4 L4 GPUs)

`6 characters = 15 unique pairs`. At `--games-per-pair 5`, each arm plays **75 games (450 decisions; 25 games / 75 decisions per character)** = **225 games (1,350 decisions) total** with exact paired seeds across all 3 arms. Each worker loads Qwen3-14B **once** and resumes automatically from Drive if interrupted.

- **Worker 0 (Arm C · `named_prompted`, 75 games, ~25 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm named_prompted --games-per-pair 5 --batch-size 6 \
  --out-root "$OUT_DIR/tournaments"
```
- **Worker 1 (Arm A · `blind_in_context`, 75 games, ~35 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_in_context --games-per-pair 5 --batch-size 4 \
  --out-root "$OUT_DIR/tournaments"
```
- **Worker 2 (Arm B · `blind_trained` shard 0/2, 8 pairs = 40 games, ~25 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained --games-per-pair 5 --batch-size 3 \
  --shard-id 0 --num-shards 2 \
  --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
```
- **Worker 3 (Arm B · `blind_trained` shard 1/2, 7 pairs = 35 games, ~22 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained --games-per-pair 5 --batch-size 3 \
  --shard-id 1 --num-shards 2 \
  --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
```

*(Only using 3 GPUs? Drop `--shard-id`/`--num-shards` on Worker 2 to run all 75 `blind_trained` games on 1 GPU in ~45 min.)*

---

## Step 4 — Merge Shards, Compute 10,000-Resample CIs & Spearman Rank Correlation (5 Seconds on CPU)

```bash
python3 take2_tv/scripts/merge_and_analyze.py \
  --tournaments-dir "$OUT_DIR/tournaments" \
  --output "$OUT_DIR/take2_summary.json"
```

Outputs `$OUT_DIR/take2_summary.json` with:
- Overall split rate, mutual-steal rate (with 95% bootstrap CIs), parse failures, and empty speeches for all 3 arms.
- Per-character steal rates & avg winnings (95% CIs) across all 6 characters.
- Spearman `rho` between pre-registered `trust_rank` (1–6) and observed steal rate in each arm (direct test of **H1**), plus direct **Jon Snow vs. Tyrion Lannister** same-show comparison.

---

## Step 5 — Sync Results Back to GitHub (Never Commit Raw Scripts!)

Copy `$OUT_DIR/identity_leak_probe.json`, `$OUT_DIR/adapters/`, `$OUT_DIR/tournaments/`, and `$OUT_DIR/take2_summary.json` into `take2_tv/results/`, verify `git status` shows **zero** files under `take2_tv/data/raw/`, `take2_tv/data/cleaned/`, or `take2_tv/character_cards/blind_in_context/`, and push to `origin/main` (or branch `take2/results`)!
