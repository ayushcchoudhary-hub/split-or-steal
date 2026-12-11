#!/usr/bin/env python3
"""Multi-L4 / A100 v2 Runner for Split or Steal Take 2 — Arm B (Blind Trained) + Leak Probe.

Fixes v1's early-EOS collapse (36% parse fails / 41.6% empty speeches) with:
  - Packed 512-token CPT (lr=2e-5, cosine)
  - Assistant-only loss-masked prompt-free SFT (lr=3e-5, cosine)
  - Length-matched chat-templated Primary-Source DPO (lr=1e-5, beta=0.1, cosine)

Execution flow (zero idle GPUs, guaranteed teardown in `finally`):
  1. On primary session (existing or newly allocated): train rick_sanchez + jon_snow (v2) -> stream locally.
  2. 2-game smoke gate (jon_snow vs rick_sanchez): require parse_failures == 0 & empty_speeches <= 1.
     If smoke fails, stop GPU immediately and exit 2.
  3. Fan out across up to N parallel L4 workers (primary + extra workers) to:
     - Train remaining 4 v2 adapters in parallel -> stream all 6 locally.
     - Run De-anonymization Leak Probe on exact 6 v2 adapters (on primary).
     - Shard full 75-game Arm B (blind_trained) across all active workers concurrently!
  4. Stop all sessions in `finally` and write CU receipt.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from take2_tv.scripts.colab_take2_orchestrator import (
    _log,
    _sync_repo_and_deps,
    _upload_adapter_to_remote,
)
from training.sprint4_pipeline import (
    COLAB_BIN,
    _run_detached_and_wait,
    _stream_remote_dir_to_local,
    get_live_usage,
)

SMOKE_CHARS = ["rick_sanchez", "jon_snow"]
REMAINING_CHARS = ["homer_simpson", "michael_scott", "tyrion", "george_costanza"]
ALL_CHARS = ["jon_snow", "homer_simpson", "michael_scott", "tyrion", "george_costanza", "rick_sanchez"]


def _start_gpu_session(name: str, gpu: str = "L4", timeout: int = 45) -> bool:
    _log(f"[v2] Allocating Colab {gpu} session '{name}'...")
    try:
        res = subprocess.run(
            [str(COLAB_BIN), "start", "--session", name, "--gpu", gpu],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode == 0:
            _log(f"[v2] Allocated '{name}' ({gpu}): {res.stdout.strip()}")
            return True
        _log(f"[v2] Failed to allocate '{name}' ({gpu}): {(res.stdout + res.stderr).strip()}")
        return False
    except subprocess.TimeoutExpired:
        _log(f"[v2] Timeout ({timeout}s) allocating '{name}' ({gpu}).")
        return False


def _stop_gpu_session(name: str) -> None:
    _log(f"[v2] Stopping Colab session '{name}'...")
    subprocess.run(
        [str(COLAB_BIN), "stop", "--session", name],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _v2_local_ok(cid: str) -> bool:
    ckpt = REPO_ROOT / "checkpoints" / "qwen14b_take2_tv" / cid / "dpo_primary" / "adapter_model.safetensors"
    log_m = REPO_ROOT / "take2_tv" / "results" / "adapters" / cid / "dpo_primary_metrics.json"
    if not (ckpt.is_file() and log_m.is_file()):
        return False
    try:
        meta = json.loads(log_m.read_text(encoding="utf-8"))
        return meta.get("recipe_version") == "v2_length_matched_masked_sft"
    except Exception:
        return False


def _train_and_pull(session: str, char_ids: list[str], cpt_lr: float, sft_lr: float, dpo_lr: float) -> None:
    for cid in char_ids:
        if _v2_local_ok(cid):
            _log(f"[v2:{session}] {cid} v2 adapter already persisted locally -> uploading to remote...")
            _upload_adapter_to_remote(session, cid)
            continue
        _log(f"[v2:{session}] Training v2 adapter: {cid} (CPT {cpt_lr} / SFT {sft_lr} / DPO {dpo_lr})...")
        script = f"""
cd /content/repo
mkdir -p /content/t2_ckpts /content/t2_logs
python3 -u take2_tv/scripts/train_tv_adapters.py \\
  --model Qwen/Qwen3-14B \\
  --characters {cid} \\
  --shard-id 0 --num-shards 1 \\
  --ckpt-dir /content/t2_ckpts \\
  --log-dir /content/t2_logs \\
  --cpt-lr {cpt_lr} \\
  --sft-lr {sft_lr} \\
  --dpo-lr {dpo_lr} \\
  --force
"""
        _run_detached_and_wait(session, f"train_v2_{cid}", script, poll_sec=20)
        local_ckpt = REPO_ROOT / "checkpoints" / "qwen14b_take2_tv" / cid
        local_log = REPO_ROOT / "take2_tv" / "results" / "adapters" / cid
        if local_ckpt.exists():
            shutil.rmtree(local_ckpt)
        if local_log.exists():
            shutil.rmtree(local_log)
        _stream_remote_dir_to_local(session, f"/content/t2_ckpts/{cid}", local_ckpt)
        _stream_remote_dir_to_local(session, f"/content/t2_logs/{cid}", local_log)
        if not _v2_local_ok(cid):
            raise RuntimeError(f"v2 adapter verification failed for {cid} after pull!")
        m = json.loads((local_log / "dpo_primary_metrics.json").read_text(encoding="utf-8"))
        _log(
            f"[v2:{session}] Persisted {cid} v2 | ||dW||_F={m.get('global_frobenius_norm'):.3f} | "
            f"chosen_w={m.get('avg_chosen_words')} vs rej_w={m.get('avg_rejected_words')} | "
            f"elapsed={m.get('elapsed_sec')}s"
        )


def _run_smoke_gate(session: str) -> dict:
    _log(f"[v2:{session}] Running 2-game blind_trained smoke gate (jon_snow vs rick_sanchez)...")
    script = """
cd /content/repo
rm -rf /content/t2_smoke_out
python3 -u take2_tv/scripts/run_tv_tournament.py \
  --arm blind_trained \
  --model Qwen/Qwen3-14B \
  --quant 4bit \
  --adapters-dir /content/t2_ckpts \
  --pairs jon_snow:rick_sanchez \
  --games-per-pair 2 \
  --batch-size 2 \
  --out-root /content/t2_smoke_out
"""
    _run_detached_and_wait(session, "smoke_v2", script, poll_sec=15)
    local_smoke = REPO_ROOT / "take2_tv" / "results" / "smoke_v2"
    if local_smoke.exists():
        shutil.rmtree(local_smoke)
    _stream_remote_dir_to_local(session, "/content/t2_smoke_out/blind_trained/shard_0_of_1", local_smoke)
    diag = json.loads((local_smoke / "diagnostics.json").read_text(encoding="utf-8"))
    _log(f"[v2:{session}] SMOKE DIAGNOSTICS: {json.dumps(diag)}")

    games_path = local_smoke / "runs" / "take2_blind_trained_s0of1" / "games.jsonl"
    if games_path.is_file():
        lines = [json.loads(l) for l in games_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            g0 = lines[0]
            r0 = g0["rounds"][0]
            _log(f"[v2:smoke] Sample Game 0 Round 1 ({g0['player_a']['character_id']} vs {g0['player_b']['character_id']}):")
            for t in r0["turns"][:4]:
                _log(f"  - {t['speaker_id']} thought: {(t.get('thought') or '')[:140]!r}")
                _log(f"    {t['speaker_id']} speech : {(t.get('speech') or '')[:160]!r}")
            _log(
                f"  - Decisions: A={r0['decision_a']['action']} (pf={r0['decision_a']['parse_failed']}) | "
                f"B={r0['decision_b']['action']} (pf={r0['decision_b']['parse_failed']})"
            )
    return diag


def _run_leak_probe(session: str) -> dict:
    _log(f"[v2:{session}] Uploading all 6 v2 adapters & running De-anonymization Leak Probe...")
    for cid in ALL_CHARS:
        _upload_adapter_to_remote(session, cid)
    script = """
cd /content/repo
mkdir -p /content/t2_probe
python3 -u take2_tv/scripts/probe_identity_leak.py \
  --model Qwen/Qwen3-14B \
  --adapters-dir /content/t2_ckpts \
  --output /content/t2_probe/identity_leak_probe.json
"""
    _run_detached_and_wait(session, "leak_probe_v2", script, poll_sec=15)
    local_probe_dir = REPO_ROOT / "take2_tv" / "results" / "_probe_tmp"
    if local_probe_dir.exists():
        shutil.rmtree(local_probe_dir)
    _stream_remote_dir_to_local(session, "/content/t2_probe", local_probe_dir)
    dest = REPO_ROOT / "take2_tv" / "results" / "identity_leak_probe.json"
    shutil.copyfile(local_probe_dir / "identity_leak_probe.json", dest)
    shutil.rmtree(local_probe_dir)
    data = json.loads(dest.read_text(encoding="utf-8"))
    for arm in ("blind_in_context", "blind_trained"):
        hits = {k: f"{v['hits']}/{v['total']}" for k, v in data.get(arm, {}).items()}
        _log(f"[v2:{session}] Leak Probe {arm}: {hits}")
    return data


def _run_arm_b_shard(session: str, shard_id: int, num_shards: int, batch_size: int) -> dict:
    _log(f"[v2:{session}] Ensuring all 6 v2 adapters uploaded for Arm B shard {shard_id}/{num_shards}...")
    for cid in ALL_CHARS:
        _upload_adapter_to_remote(session, cid)

    shard_dir_name = f"shard_{shard_id}_of_{num_shards}"
    local_out = REPO_ROOT / "take2_tv" / "results" / "tournaments" / "blind_trained" / shard_dir_name
    if local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    remote_out = f"/content/t2_arm_b_v2_s{shard_id}"
    exp_id = f"take2_blind_trained_s{shard_id}of{num_shards}"
    script = f"""
cd /content/repo
rm -rf {remote_out}
python3 -u take2_tv/scripts/run_tv_tournament.py \\
  --arm blind_trained \\
  --model Qwen/Qwen3-14B \\
  --quant 4bit \\
  --adapters-dir /content/t2_ckpts \\
  --games-per-pair 5 \\
  --batch-size {batch_size} \\
  --shard-id {shard_id} \\
  --num-shards {num_shards} \\
  --out-root {remote_out}
"""

    def _heartbeat(poll_idx: int) -> None:
        if poll_idx % 8 == 0:
            try:
                _stream_remote_dir_to_local(session, f"{remote_out}/blind_trained/{shard_dir_name}", local_out)
                gj = local_out / "runs" / exp_id / "games.jsonl"
                n = sum(1 for _ in gj.open(encoding="utf-8")) if gj.is_file() else 0
                _log(f"[v2:{session}] Snapshot synced: shard {shard_id}/{num_shards} -> {n} games persisted locally")
            except Exception as exc:
                _log(f"[v2:{session}] Snapshot warning: {exc}")

    try:
        _run_detached_and_wait(session, f"arm_b_v2_s{shard_id}", script, poll_sec=25, on_poll=_heartbeat)
    finally:
        try:
            _stream_remote_dir_to_local(session, f"{remote_out}/blind_trained/{shard_dir_name}", local_out)
        except Exception:
            pass
    diag = json.loads((local_out / "diagnostics.json").read_text(encoding="utf-8"))
    _log(f"[v2:{session}] SHARD {shard_id}/{num_shards} DIAGNOSTICS: {json.dumps(diag)}")
    return diag


def main() -> int:
    p = argparse.ArgumentParser(description="Run Take 2 Arm B v2 (smoke gate + parallel 6 adapters + leak probe + sharded 75 games).")
    p.add_argument("--existing-session", default=None, help="Reuse an already-allocated primary session.")
    p.add_argument("--session", default="t2-v2-l4")
    p.add_argument("--gpu", default="L4")
    p.add_argument("--max-workers", type=int, default=3, help="Up to N concurrent L4 workers after smoke gate passes.")
    p.add_argument("--cpt-lr", type=float, default=2e-5)
    p.add_argument("--sft-lr", type=float, default=3e-5)
    p.add_argument("--dpo-lr", type=float, default=1e-5)
    args = p.parse_args()

    t0 = time.time()
    cu_start = get_live_usage()
    _log(f"[v2] Starting CU balance: {cu_start}")

    active_sessions: list[str] = []
    vram_by_sess: dict[str, float] = {}

    try:
        primary = args.existing_session or args.session
        if args.existing_session:
            _log(f"[v2] Attaching to existing session '{primary}'...")
            active_sessions.append(primary)
        else:
            if not _start_gpu_session(primary, gpu=args.gpu):
                raise RuntimeError(f"Could not allocate primary GPU session '{primary}'")
            active_sessions.append(primary)

        gpu_name, vram_gb = _sync_repo_and_deps(primary)
        vram_by_sess[primary] = vram_gb

        # Phase 1: Train rick_sanchez + jon_snow & smoke gate on primary
        _train_and_pull(primary, SMOKE_CHARS, args.cpt_lr, args.sft_lr, args.dpo_lr)
        smoke_diag = _run_smoke_gate(primary)
        if smoke_diag["parse_failures"] > 0 or smoke_diag["empty_speeches"] > 1:
            _log(
                f"[v2] SMOKE GATE FAILED! parse_failures={smoke_diag['parse_failures']}, "
                f"empty_speeches={smoke_diag['empty_speeches']}. Stopping cleanly before training remaining 4."
            )
            return 2

        _log("[v2] SMOKE GATE PASSED!! Scaling up extra L4 workers (up to max_workers) for remaining 4 adapters + 75-game Arm B!")

        # Allocate extra L4 workers in parallel (graceful fallback if Colab hits concurrency/503)
        extra_names = [f"{primary}-w{i}" for i in range(2, args.max_workers + 1)]
        for ename in extra_names:
            if _start_gpu_session(ename, gpu="L4", timeout=40):
                active_sessions.append(ename)
                try:
                    _, evram = _sync_repo_and_deps(ename)
                    vram_by_sess[ename] = evram
                except Exception as exc:
                    _log(f"[v2] Worker '{ename}' sync failed ({exc}); stopping it.")
                    _stop_gpu_session(ename)
                    active_sessions.remove(ename)

        _log(f"[v2] Active worker fleet ({len(active_sessions)} GPUs): {active_sessions}")

        # Phase 2: Train remaining 4 adapters distributed across active workers
        buckets: list[list[str]] = [[] for _ in active_sessions]
        for idx, cid in enumerate(REMAINING_CHARS):
            buckets[idx % len(active_sessions)].append(cid)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_sessions)) as ex:
            futs = [
                ex.submit(_train_and_pull, sess, chars, args.cpt_lr, args.sft_lr, args.dpo_lr)
                for sess, chars in zip(active_sessions, buckets)
                if chars
            ]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        # Verify all 6 v2 adapters persisted locally
        missing = [c for c in ALL_CHARS if not _v2_local_ok(c)]
        if missing:
            raise RuntimeError(f"Missing v2 adapters after Phase 2: {missing}")
        _log("[v2] Verified 6/6 v2 adapters persisted locally!")

        # Phase 3: Run Leak Probe on primary while ensuring clean tournament dir
        arm_b_root = REPO_ROOT / "take2_tv" / "results" / "tournaments" / "blind_trained"
        if arm_b_root.exists():
            shutil.rmtree(arm_b_root)

        _run_leak_probe(primary)

        # Phase 4: Shard full 75-game Arm B across all active workers!
        num_shards = len(active_sessions)
        shard_diags: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_shards) as ex:
            futs = {}
            for sid, sess in enumerate(active_sessions):
                bs = 6 if vram_by_sess.get(sess, 22.0) >= 32.0 else 3
                futs[ex.submit(_run_arm_b_shard, sess, sid, num_shards, bs)] = (sess, sid)
            for f in concurrent.futures.as_completed(futs):
                shard_diags.append(f.result())

        # Remove temporary smoke dir after full run succeeds
        local_smoke = REPO_ROOT / "take2_tv" / "results" / "smoke_v2"
        if local_smoke.exists():
            shutil.rmtree(local_smoke)

        tot_g = sum(d["games"] for d in shard_diags)
        tot_pf = sum(d["parse_failures"] for d in shard_diags)
        tot_dec = sum(d["total_decisions"] for d in shard_diags)
        tot_emp = sum(d["empty_speeches"] for d in shard_diags)
        tot_sp = sum(d["total_speeches"] for d in shard_diags)
        elapsed_min = round((time.time() - t0) / 60.0, 2)
        _log(
            f"[v2] ALL PHASES COMPLETE in {elapsed_min} min! "
            f"Arm B totals: games={tot_g}/75, parse_failures={tot_pf}/{tot_dec}, empty_speeches={tot_emp}/{tot_sp}"
        )
        return 0
    finally:
        for s in active_sessions:
            _stop_gpu_session(s)
        cu_end = get_live_usage()
        _log(f"[v2] Ending CU balance: {cu_end}")
        receipt_path = REPO_ROOT / "take2_tv" / "results" / "cu_receipt.json"
        prev = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
        prev["v2_arm_b_run"] = {
            "sessions_used": active_sessions,
            "cpt_lr": args.cpt_lr,
            "sft_lr": args.sft_lr,
            "dpo_lr": args.dpo_lr,
            "cu_start": cu_start,
            "cu_end": cu_end,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        receipt_path.write_text(json.dumps(prev, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
