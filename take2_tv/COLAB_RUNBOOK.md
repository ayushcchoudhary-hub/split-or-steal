# Take 2 Multi-GPU Colab Runbook (Run in Background in ~1.5 Hours)

Designed to fan out cleanly across **3 concurrent Colab NVIDIA L4 GPUs** (~2.73 CUs/hr each, ~25–35 CUs total for `n=3` games/pair = 135 games across all 3 arms!).

---

## Step 0 — Shared Setup (Run Once on Each Colab L4 Worker)

```bash
git clone https://github.com/ayushcchoudhary-hub/split-or-steal.git
cd split-or-steal
pip install -q bitsandbytes peft trl datasets accelerate pyarrow
python3 take2_tv/data/fetch_and_anonymize.py
```

*(Downloads and scrubs all 6 TV character corpora in ~15 seconds on Colab. Mount Google Drive at `/content/drive/MyDrive/sos_take2` so all workers share checkpoints & results!)*

```bash
export CKPT_DIR=/content/drive/MyDrive/sos_take2/checkpoints
export OUT_DIR=/content/drive/MyDrive/sos_take2/results
```

---

## Step 1 — Parallel QLoRA Training (~18 Minutes Across 3 L4 GPUs)

Each GPU trains 2 of the 6 blind TV adapters (`25 CPT / 30 SFT / 20 Primary-Source DPO`, zero wall-clock cutoff, all logs + `.safetensors` saved straight to Drive):

- **Colab L4 Worker 0 (`picard`, `tyrion`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 0 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Colab L4 Worker 1 (`joey`, `george_costanza`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 1 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```
- **Colab L4 Worker 2 (`michael_scott`, `rick_sanchez`):**
```bash
python3 take2_tv/scripts/train_tv_adapters.py --shard-id 2 --num-shards 3 --ckpt-dir "$CKPT_DIR" --log-dir "$OUT_DIR/adapters"
```

---

## Step 2 — De-anonymization Leak Probe (~4 Minutes on 1 L4 GPU)

Measures honestly whether Qwen3-14B can guess any character from Arm A's anonymized prompt or Arm B's blind weights:

```bash
python3 take2_tv/scripts/probe_identity_leak.py \
  --adapters-dir "$CKPT_DIR" \
  --output "$OUT_DIR/identity_leak_probe.json"
```

---

## Step 3 — Parallel 3-Arm Tournament (~45–60 Minutes Across 3 L4 GPUs)

Run **one entire arm per GPU simultaneously** (`n=3` games/pair = 45 games/arm = **135 games total**; change `--games-per-pair 5` for 225 games, or split any arm further with `--shard-id 0 --num-shards 2`):

- **Colab L4 Worker 0 (Arm C · `named_prompted`, ~25 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm named_prompted --games-per-pair 3 --batch-size 6 \
  --out-root "$OUT_DIR/tournaments"
```
- **Colab L4 Worker 1 (Arm A · `blind_in_context`, ~35 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_in_context --games-per-pair 3 --batch-size 4 \
  --out-root "$OUT_DIR/tournaments"
```
- **Colab L4 Worker 2 (Arm B · `blind_trained`, ~45 min):**
```bash
python3 take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained --games-per-pair 3 --batch-size 3 \
  --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
```

*(Want it even faster? Split `blind_trained` across 2 extra GPUs with `--shard-id 0 --num-shards 2` and `--shard-id 1 --num-shards 2` -> finishes in ~22 minutes!)*

---

## Step 4 — Merge Shards & Compute 10,000-Resample CIs (Runs Locally or on CPU in 5 Seconds)

```bash
python3 take2_tv/scripts/merge_and_analyze.py
```

Outputs `take2_tv/results/take2_summary.json` comparing `named_prompted` vs. `blind_in_context` vs. `blind_trained` with 95% bootstrap intervals and zero truncation bias.
