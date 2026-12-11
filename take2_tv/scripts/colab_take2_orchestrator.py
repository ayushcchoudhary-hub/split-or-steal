#!/usr/bin/env python3
"""Parallel Multi-GPU Colab Orchestrator for Split or Steal — Take 2 (Blind TV Dialogue).

Runs Take 2 end-to-end across concurrent Colab GPUs (A100/H100/L4) with:
  - ADR-009 immediate per-character local persistence (`checkpoints/qwen14b_take2_tv/` + `take2_tv/results/adapters/`)
  - Periodic local snapshots every 10 polls during tournaments (`take2_tv/results/tournaments/`)
  - Diagnostics Gate check on first finished tournament arm before continuing remaining arms
  - Automatic VRAM-aware batch sizing (A100/H100 >=36GB vs L4 22GB)
  - Guaranteed `colab stop` teardown in `finally` blocks + live CU receipt (`take2_tv/results/cu_receipt.json`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from take2_tv.characters import TV_CHARACTERS
from training.sprint4_pipeline import (
    COLAB_BIN,
    _colab_exec_py,
    _run_detached_and_wait,
    _stream_dir_to_remote,
    _stream_remote_dir_to_local,
    get_live_usage,
)

CAST_IDS = [c.character_id for c in TV_CHARACTERS]
LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with LOG_LOCK:
        print(msg, flush=True)


def _local_adapter_ok(char_id: str) -> bool:
    ckpt = REPO_ROOT / "checkpoints" / "qwen14b_take2_tv" / char_id / "dpo_primary" / "adapter_model.safetensors"
    log_m = REPO_ROOT / "take2_tv" / "results" / "adapters" / char_id / "dpo_primary_metrics.json"
    return ckpt.is_file() and log_m.is_file()


def _detect_gpu_vram(session: str) -> tuple[str, float]:
    out = _colab_exec_py(
        session,
        "import torch; p = torch.cuda.get_device_properties(0); print(f'GPU_INFO|{p.name}|{p.total_memory/(1024**3):.2f}', flush=True)",
        timeout=45,
        retries=5,
    )
    for ln in out.splitlines():
        if ln.startswith("GPU_INFO|"):
            _, name, vram = ln.split("|", 2)
            return name.strip(), float(vram.strip())
    return "Unknown GPU", 22.0


def _sync_repo_and_deps(session: str) -> tuple[str, float]:
    gpu_name, vram_gb = _detect_gpu_vram(session)
    _log(f"[t2:{session}] Detected {gpu_name} ({vram_gb:.1f} GB VRAM) — syncing Take 2 repo & datasets...")
    paths = [
        "sim",
        "training",
        "take2_tv/characters.py",
        "take2_tv/PREREGISTRATION.json",
        "take2_tv/character_cards",
        "take2_tv/data/cleaned",
        "take2_tv/scripts",
    ]
    _stream_dir_to_remote(session, paths, "/content/repo")
    _run_detached_and_wait(
        session,
        f"pip_{session}",
        """
python3 -c 'import peft, trl, bitsandbytes, datasets, accelerate, safetensors; print("ALREADY_OK", peft.__version__, trl.__version__)' 2>/dev/null || (
  pip install -q -U bitsandbytes peft trl datasets accelerate safetensors &&
  python3 -c 'import peft, trl, bitsandbytes; print("INSTALLED_OK", peft.__version__, trl.__version__)'
)
""",
        poll_sec=15,
    )
    return gpu_name, vram_gb


def _upload_adapter_to_remote(session: str, char_id: str) -> None:
    rel = f"checkpoints/qwen14b_take2_tv/{char_id}/dpo_primary"
    _stream_dir_to_remote(session, [rel], "/content/t2_ckpt_sync")
    _colab_exec_py(
        session,
        f"import subprocess; subprocess.run('mkdir -p /content/t2_ckpts/{char_id} && rm -rf /content/t2_ckpts/{char_id}/dpo_primary && cp -r /content/t2_ckpt_sync/{rel} /content/t2_ckpts/{char_id}/', shell=True, check=True); print('UPLOAD_AD_OK', flush=True)",
        timeout=60,
        retries=5,
    )


def train_shard_on_session(session: str, char_ids: Sequence[str], model: str = "Qwen/Qwen3-14B") -> None:
    """Train each character sequentially on `session`, immediately streaming weights + all 3 stage logs locally."""
    for cid in char_ids:
        if _local_adapter_ok(cid):
            _log(f"[t2:{session}] {cid} already persisted locally -> uploading to remote...")
            _upload_adapter_to_remote(session, cid)
            continue
        _log(f"[t2:{session}] Training blind TV adapter: {cid} (25 CPT / 30 SFT / 20 DPO)...")
        script = f"""
cd /content/repo
mkdir -p /content/t2_ckpts /content/t2_logs
python3 -u take2_tv/scripts/train_tv_adapters.py \\
  --model {model} \\
  --characters {cid} \\
  --shard-id 0 --num-shards 1 \\
  --ckpt-dir /content/t2_ckpts \\
  --log-dir /content/t2_logs
"""
        _run_detached_and_wait(session, f"train_{cid}", script, poll_sec=30)

        # ADR-009: Stream dpo_primary adapter + all 3 stage metrics straight to local Mac disk!
        local_ad = REPO_ROOT / "checkpoints" / "qwen14b_take2_tv" / cid / "dpo_primary"
        local_log = REPO_ROOT / "take2_tv" / "results" / "adapters" / cid
        _log(f"[t2:{session}] Streaming {cid} dpo_primary adapter -> {local_ad}")
        _stream_remote_dir_to_local(session, f"/content/t2_ckpts/{cid}/dpo_primary", local_ad)
        _stream_remote_dir_to_local(session, f"/content/t2_logs/{cid}", local_log)

        # Verify exact 25 / 30 / 20 steps & zero cutoff!
        for fname, exp in (("cpt_metrics.json", 25), ("sft_metrics.json", 30), ("dpo_primary_metrics.json", 20)):
            m = json.loads((local_log / fname).read_text(encoding="utf-8"))
            assert int(m["steps"]) == exp and not m.get("wall_clock_cutoff_triggered", False), (
                f"Training verification failed for {cid}/{fname}: {m}"
            )
        _log(f"[t2:{session}] PERSISTED & VERIFIED {cid} (25/30/20, cutoff=False)!")


def run_leak_probe_on_session(session: str, model: str = "Qwen/Qwen3-14B") -> Dict[str, Any]:
    """Ensure all 6 adapters are on `session` and run probe_identity_leak.py."""
    for cid in CAST_IDS:
        assert _local_adapter_ok(cid), f"Missing local adapter for {cid} before leak probe!"
        _upload_adapter_to_remote(session, cid)

    script = f"""
cd /content/repo
mkdir -p /content/t2_probe
python3 -u take2_tv/scripts/probe_identity_leak.py \\
  --model {model} \\
  --adapters-dir /content/t2_ckpts \\
  --output /content/t2_probe/identity_leak_probe.json
"""
    _run_detached_and_wait(session, "leak_probe", script, poll_sec=20)
    local_dir = REPO_ROOT / "take2_tv" / "results"
    local_dir.mkdir(parents=True, exist_ok=True)
    txt = _colab_exec_py(
        session,
        "import pathlib; print(pathlib.Path('/content/t2_probe/identity_leak_probe.json').read_text(encoding='utf-8'))",
        timeout=45,
        retries=5,
    )
    out_path = local_dir / "identity_leak_probe.json"
    out_path.write_text(txt.strip() + "\n", encoding="utf-8")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    _log(f"[t2:{session}] Saved De-anonymization Leak Probe -> {out_path}")
    return data


def run_tournament_shard_on_session(
    session: str,
    arm: str,
    *,
    shard_id: int = 0,
    num_shards: int = 1,
    games_per_pair: int = 5,
    batch_size: int = 6,
    model: str = "Qwen/Qwen3-14B",
) -> Dict[str, Any]:
    """Run one resumable tournament shard on `session`, snapshotting locally every 10 polls."""
    local_shard_dir = REPO_ROOT / "take2_tv" / "results" / "tournaments" / arm / f"shard_{shard_id}_of_{num_shards}"
    exp_id = f"take2_{arm}_s{shard_id}of{num_shards}"

    # Check if already complete locally
    all_pairs_n = 15
    my_pairs_n = sum(1 for i in range(all_pairs_n) if i % num_shards == shard_id)
    target_games = my_pairs_n * games_per_pair
    existing_jsonl = local_shard_dir / "runs" / exp_id / "games.jsonl"
    if existing_jsonl.is_file():
        have = sum(1 for ln in existing_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
        if have >= target_games and (local_shard_dir / "diagnostics.json").is_file():
            diag = json.loads((local_shard_dir / "diagnostics.json").read_text(encoding="utf-8"))
            _log(f"[t2:{session}] {arm} s{shard_id}/{num_shards} already complete ({have}/{target_games}) — skipping!")
            return diag

    if arm == "blind_trained":
        for cid in CAST_IDS:
            assert _local_adapter_ok(cid), f"Missing adapter {cid} for blind_trained!"
            _upload_adapter_to_remote(session, cid)

    remote_root = "/content/t2_tournaments"
    remote_shard_dir = f"{remote_root}/{arm}/shard_{shard_id}_of_{num_shards}"

    # Resume any partial local shard state
    if existing_jsonl.is_file():
        rel = str(local_shard_dir.relative_to(REPO_ROOT))
        _log(f"[t2:{session}] Uploading partial {arm} s{shard_id}/{num_shards} for seamless resume...")
        _stream_dir_to_remote(session, [rel], "/content/t2_resume_tmp")
        _colab_exec_py(
            session,
            f"import subprocess; subprocess.run('mkdir -p {remote_shard_dir} && cp -r /content/t2_resume_tmp/{rel}/* {remote_shard_dir}/', shell=True, check=True); print('RESUME_OK', flush=True)",
            timeout=60,
            retries=5,
        )

    ad_arg = "--adapters-dir /content/t2_ckpts" if arm == "blind_trained" else ""
    script = f"""
cd /content/repo
mkdir -p {remote_root}
python3 -u take2_tv/scripts/run_tv_tournament.py \\
  --arm {arm} \\
  --model {model} --quant 4bit \\
  {ad_arg} \\
  --games-per-pair {games_per_pair} \\
  --batch-size {batch_size} \\
  --shard-id {shard_id} --num-shards {num_shards} \\
  --neg-max-tokens 640 --dec-max-tokens 1024 \\
  --out-root {remote_root}
"""

    def _snapshot(poll_idx: int) -> None:
        if poll_idx % 10 == 0:
            _log(f"[t2:{session}] Snapshot {arm} s{shard_id}/{num_shards} (poll #{poll_idx}) -> {local_shard_dir}")
            _stream_remote_dir_to_local(session, remote_shard_dir, local_shard_dir)

    try:
        _run_detached_and_wait(
            session, f"{arm}_s{shard_id}of{num_shards}", script, poll_sec=30, on_poll=_snapshot
        )
    finally:
        try:
            _stream_remote_dir_to_local(session, remote_shard_dir, local_shard_dir)
        except Exception as exc:
            _log(f"[t2:{session}] Partial download warning for {arm}: {exc}")

    diag_path = local_shard_dir / "diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
    _log(f"[t2:{session}] DONE {arm} s{shard_id}/{num_shards} | diag={diag}")
    return diag


def _stop_sessions(sessions: Sequence[str]) -> None:
    for s in sessions:
        _log(f"[t2] Guaranteed teardown: colab stop -s {s}")
        subprocess.run([str(COLAB_BIN), "stop", "-s", s], check=False, timeout=90)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="End-to-end multi-GPU Take 2 Colab orchestrator.")
    p.add_argument("--sessions", nargs="+", required=True, help="Active Colab sessions (1 or 2+, e.g. t2-w0 t2-w1).")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--games-per-pair", type=int, default=5)
    p.add_argument("--baseline-cus", type=float, default=1108.19)
    p.add_argument("--stop-on-exit", action="store_true")
    args = p.parse_args(argv)

    sessions = list(args.sessions)
    t_start = time.monotonic()
    receipt_events: List[Dict[str, Any]] = [{"event": "start", "usage": get_live_usage()}]

    try:
        # Step 0: Sync repo, cleaned corpora, and pip deps on all active workers in parallel
        gpu_info: Dict[str, tuple[str, float]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as ex:
            futs = {ex.submit(_sync_repo_and_deps, s): s for s in sessions}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                gpu_info[s] = fut.result()

        def _bs(sess: str, arm: str) -> int:
            vram = gpu_info[sess][1]
            if vram >= 35.0:  # A100 / H100
                return {"named_prompted": 12, "blind_in_context": 8, "blind_trained": 5}[arm]
            return {"named_prompted": 6, "blind_in_context": 4, "blind_trained": 3}[arm]

        # Step 1: Load-balanced Parallel Training + Overlapping Arm C Diagnostics Gate!
        # If we have an A100 (>=35GB) + L4 (<35GB), give A100 4 chars and L4 2 chars so
        # both finish nearly simultaneously, AND start Arm C on A100 immediately if it finishes first!
        _log(f"\n=== STEP 1: LOAD-BALANCED PARALLEL TRAINING ({len(CAST_IDS)} chars across {len(sessions)} worker(s)) ===")
        if len(sessions) == 2 and gpu_info[sessions[0]][1] >= 35.0 and gpu_info[sessions[1]][1] < 35.0:
            w_fast, w_slow = sessions[0], sessions[1]
            fast_chars = CAST_IDS[:4]   # jon_snow, homer_simpson, michael_scott, tyrion
            slow_chars = CAST_IDS[4:]   # george_costanza, rick_sanchez
            _log(f"[t2] Fast A100 ({w_fast}) -> {fast_chars} + Arm C gate | L4 ({w_slow}) -> {slow_chars}")

            def _fast_wave1() -> Dict[str, Any]:
                train_shard_on_session(w_fast, fast_chars, args.model)
                _log(f"[t2:{w_fast}] Fast worker done training 4/6 -> starting Arm C (named_prompted) Diagnostics Gate immediately!")
                return run_tournament_shard_on_session(
                    w_fast,
                    "named_prompted",
                    shard_id=0,
                    num_shards=1,
                    games_per_pair=args.games_per_pair,
                    batch_size=_bs(w_fast, "named_prompted"),
                    model=args.model,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_fast = ex.submit(_fast_wave1)
                f_slow = ex.submit(train_shard_on_session, w_slow, slow_chars, args.model)
                armc_diag = f_fast.result()
                f_slow.result()
            armc_already_done = True
        else:
            shards_chars: List[List[str]] = [[] for _ in sessions]
            for idx, cid in enumerate(CAST_IDS):
                shards_chars[idx % len(sessions)].append(cid)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as ex:
                futs = [
                    ex.submit(train_shard_on_session, s, chars, args.model)
                    for s, chars in zip(sessions, shards_chars)
                    if chars
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            armc_already_done = False

        # Checkpoint Gate: Verify 6/6 adapters persisted locally!
        missing = [c for c in CAST_IDS if not _local_adapter_ok(c)]
        assert not missing, f"Checkpoint gate FAILED! Missing adapters: {missing}"
        receipt_events.append({"event": "after_train_6", "usage": get_live_usage()})
        _log("=== CHECKPOINT GATE PASSED: 6/6 TV adapters persisted locally! ===")

        # Step 2 (Leak Probe) + Arm C (if not already completed in hybrid wave 1)
        _log("\n=== STEP 2: DE-ANONYMIZATION LEAK PROBE + DIAGNOSTICS GATE ===")
        if armc_already_done:
            probe_res = run_leak_probe_on_session(sessions[0], args.model)
        elif len(sessions) >= 2:
            w0, w1 = sessions[0], sessions[1]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_probe = ex.submit(run_leak_probe_on_session, w0, args.model)
                f_armc = ex.submit(
                    run_tournament_shard_on_session,
                    w1,
                    "named_prompted",
                    shard_id=0,
                    num_shards=1,
                    games_per_pair=args.games_per_pair,
                    batch_size=_bs(w1, "named_prompted"),
                    model=args.model,
                )
                probe_res = f_probe.result()
                armc_diag = f_armc.result()
        else:
            w0 = sessions[0]
            probe_res = run_leak_probe_on_session(w0, args.model)
            armc_diag = run_tournament_shard_on_session(
                w0,
                "named_prompted",
                shard_id=0,
                num_shards=1,
                games_per_pair=args.games_per_pair,
                batch_size=_bs(w0, "named_prompted"),
                model=args.model,
            )

        # DIAGNOSTICS GATE CHECK on first completed arm (Arm C: 75 games, 450 decisions, 900 speeches)!
        pf_rate = float(armc_diag.get("parse_failure_rate", 1.0))
        emp_rate = float(armc_diag.get("empty_speech_rate", 1.0))
        _log(
            f"=== DIAGNOSTICS GATE (Arm C): games={armc_diag.get('games')}, "
            f"parse_failures={armc_diag.get('parse_failures')} ({pf_rate*100:.2f}%), "
            f"empty_speeches={armc_diag.get('empty_speeches')} ({emp_rate*100:.2f}%) ==="
        )
        if pf_rate > 0.02 or emp_rate > 0.02:
            raise RuntimeError(f"Diagnostics Gate FAILED on Arm C! diag={armc_diag}")
        receipt_events.append({"event": "after_probe_and_arm_c", "usage": get_live_usage(), "arm_c_diag": armc_diag})

        # Step 3B: Run Arm A (blind_in_context, 75 games) + Arm B (blind_trained, 75 games) in parallel!
        _log("\n=== STEP 3B: PARALLEL ARM A (blind_in_context) + ARM B (blind_trained) ===")
        if len(sessions) >= 2:
            w0, w1 = sessions[0], sessions[1]
            # First wave: w0 runs Arm A (75g), w1 runs Arm B shard 0/2 (40g)
            # Then whichever finishes first runs Arm B shard 1/2 (35g)!
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_arma = ex.submit(
                    run_tournament_shard_on_session,
                    w0,
                    "blind_in_context",
                    shard_id=0,
                    num_shards=1,
                    games_per_pair=args.games_per_pair,
                    batch_size=_bs(w0, "blind_in_context"),
                    model=args.model,
                )
                f_armb0 = ex.submit(
                    run_tournament_shard_on_session,
                    w1,
                    "blind_trained",
                    shard_id=0,
                    num_shards=2,
                    games_per_pair=args.games_per_pair,
                    batch_size=_bs(w1, "blind_trained"),
                    model=args.model,
                )
                done_set, pending_set = concurrent.futures.wait(
                    [f_arma, f_armb0], return_when=concurrent.futures.FIRST_COMPLETED
                )
                first_done = next(iter(done_set))
                first_done.result()
                free_sess = w0 if first_done is f_arma else w1
                f_armb1 = ex.submit(
                    run_tournament_shard_on_session,
                    free_sess,
                    "blind_trained",
                    shard_id=1,
                    num_shards=2,
                    games_per_pair=args.games_per_pair,
                    batch_size=_bs(free_sess, "blind_trained"),
                    model=args.model,
                )
                for fut in list(pending_set) + [f_armb1]:
                    fut.result()
        else:
            w0 = sessions[0]
            run_tournament_shard_on_session(
                w0, "blind_in_context", shard_id=0, num_shards=1, games_per_pair=args.games_per_pair,
                batch_size=_bs(w0, "blind_in_context"), model=args.model
            )
            run_tournament_shard_on_session(
                w0, "blind_trained", shard_id=0, num_shards=1, games_per_pair=args.games_per_pair,
                batch_size=_bs(w0, "blind_trained"), model=args.model
            )

        receipt_events.append({"event": "all_complete", "usage": get_live_usage()})
        _log("\n=== ALL TAKE 2 GPU WORK COMPLETE! Running merge_and_analyze.py locally... ===")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "take2_tv" / "scripts" / "merge_and_analyze.py"),
                "--tournaments-dir",
                str(REPO_ROOT / "take2_tv" / "results" / "tournaments"),
                "--output",
                str(REPO_ROOT / "take2_tv" / "results" / "take2_summary.json"),
            ],
            check=True,
        )
    finally:
        if args.stop_on_exit:
            _stop_sessions(sessions)
        final_u = get_live_usage()
        elapsed_min = round((time.monotonic() - t_start) / 60.0, 2)
        receipt = {
            "sessions": sessions,
            "gpu_info": {k: {"name": v[0], "vram_gb": v[1]} for k, v in gpu_info.items()} if "gpu_info" in locals() else {},
            "baseline_cus": args.baseline_cus,
            "final_usage": final_u,
            "total_cus_spent": round(args.baseline_cus - (final_u["balance"] or args.baseline_cus), 3),
            "wall_clock_minutes": elapsed_min,
            "events": receipt_events,
        }
        rpath = REPO_ROOT / "take2_tv" / "results" / "cu_receipt.json"
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _log(
            f"[t2] FINAL CU RECEIPT: spent={receipt['total_cus_spent']:.2f} CUs | "
            f"balance={final_u.get('balance')} | active={final_u.get('active_assignments')} | "
            f"elapsed={elapsed_min:.1f} min"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
