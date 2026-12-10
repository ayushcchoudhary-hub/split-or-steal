#!/usr/bin/env python3
"""Parallel Multi-L4 Shard Orchestrator for Sprint 4 Priorities 2 & 3.

Runs up to 3 concurrent Colab L4 sessions (falling back gracefully to 2 or 1 if
Colab returns 503 capacity or concurrent-assignment limits), cutting wall-clock time
up to 3x at the exact same total CU cost:

  - Shard 1 (`s4-p2-prompt`):  round_robin_5x --regimes prompt_only  (75 games, batch_size=6)
  - Shard 2 (`s4-p2-trained`): round_robin_5x --regimes cpt_sft_dpo  (75 games, batch_size=3)
  - Shard 3 (`s4-p3-fixed`):   fixed_opponent (60 games, batch_size=5 across 5 prompted opponents/char)

All shards write to isolated local dirs under `results/sprint4_14b/_shards/<name>/`,
share a thread-safe live CU hard cap (<= 120 CUs total from 1144.37 baseline),
take periodic local snapshots, and ALWAYS run `colab stop -s <session>` in `finally`.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.sprint4_pipeline import (
    COLAB_BIN,
    DEFAULT_CAST,
    BudgetGuardExceeded,
    BudgetTracker,
    _colab_exec_py,
    _has_complete_local_adapter,
    _run_detached_and_wait,
    _stream_dir_to_remote,
    _stream_remote_dir_to_local,
    ensure_remote_adapter,
    get_live_usage,
    sync_code_and_deps,
)

ALLOC_LOCK = threading.Lock()
CU_LOCK = threading.Lock()


class ThreadSafeBudgetTracker(BudgetTracker):
    def check(self, label: str, *, strict_hard: bool = False) -> float:
        with CU_LOCK:
            return super().check(label, strict_hard=strict_hard)


def _try_alloc_l4(session: str, max_attempts: int = 2) -> bool:
    """Try allocating an L4 session without blocking indefinitely on 503."""
    with ALLOC_LOCK:
        for attempt in range(1, max_attempts + 1):
            print(f"[parallel:{session}] Allocating L4 (attempt {attempt}/{max_attempts})...", flush=True)
            env = dict(**__import__("os").environ, COLAB_CLI_RETRY_BACKOFF="2")
            proc = subprocess.run(
                [str(COLAB_BIN), "new", "--gpu", "L4", "-s", session],
                capture_output=True,
                text=True,
                env=env,
                timeout=240,
            )
            if proc.returncode == 0:
                print(f"[parallel:{session}] L4 READY!", flush=True)
                return True
            msg = (proc.stdout + "\n" + proc.stderr).strip()
            print(f"[parallel:{session}] Alloc attempt {attempt} unavailable: {msg[-240:]}", flush=True)
            if "TooManyAssignments" in msg or "too many" in msg.lower():
                return False
            if attempt < max_attempts:
                time.sleep(15)
        return False


def _stop_session_safe(session: str) -> None:
    print(f"[parallel:{session}] Guaranteed teardown: colab stop -s {session}...", flush=True)
    subprocess.run([str(COLAB_BIN), "stop", "-s", session], check=False, timeout=90)


def _count_shard_games(local_shard_dir: Path, exp_id: str) -> int:
    jsonl = local_shard_dir / "runs" / exp_id / "games.jsonl"
    if not jsonl.is_file():
        return 0
    return sum(1 for ln in jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())


def run_single_shard(
    shard: Dict[str, Any],
    *,
    model: str,
    characters: Sequence[str],
    budget: ThreadSafeBudgetTracker,
    already_allocated: bool = False,
) -> Dict[str, Any]:
    name = shard["name"]
    session = shard["session"]
    mode = shard["mode"]
    regimes = shard.get("regimes")
    games_per_pair = int(shard["games_per_pair"])
    batch_size = int(shard["batch_size"])
    target_games = int(shard["target_games"])
    exp_id = f"sprint4_{mode}"
    local_out_dir = REPO_ROOT / "results" / "sprint4_14b" / "_shards" / name
    local_out_dir.mkdir(parents=True, exist_ok=True)

    existing_n = _count_shard_games(local_out_dir, exp_id)
    if existing_n >= target_games:
        print(f"[parallel:{name}] Already complete locally ({existing_n}/{target_games} games) — skipping!", flush=True)
        return {"name": name, "status": "already_complete", "games": existing_n}

    allocated = already_allocated
    if not allocated:
        budget.check(f"before_alloc_{name}")
        allocated = _try_alloc_l4(session, max_attempts=3)
        if not allocated:
            raise RuntimeError(f"Could not allocate Colab L4 for shard '{name}' ({session}).")

    try:
        budget.check(f"shard_start_{name}")
        sync_code_and_deps(session, characters, include_gandhi_218k=False)

        # Upload only the adapters actually needed by this shard!
        need_adapters = shard.get("need_adapters", True)
        if need_adapters:
            for cid in characters:
                if not _has_complete_local_adapter(cid):
                    raise FileNotFoundError(f"Missing Sprint 4 adapter for {cid}")
                ensure_remote_adapter(session, cid)

        # Resume any existing partial shard state
        if (local_out_dir / "runs").is_dir() or (local_out_dir / "simulations.db").is_file():
            rel = str(local_out_dir.relative_to(REPO_ROOT))
            print(f"[parallel:{name}] Uploading existing shard state ({existing_n}/{target_games} games) for resume...", flush=True)
            _stream_dir_to_remote(session, [rel], "/content/resume_shard_tmp")
            _colab_exec_py(
                session,
                f"import subprocess; subprocess.run('mkdir -p /content/out/s4_shard/{name} && cp -r /content/resume_shard_tmp/{rel}/* /content/out/s4_shard/{name}/', shell=True, check=True); print('RESUME_OK', flush=True)",
                timeout=60,
                retries=5,
            )

        remote_out = f"/content/out/s4_shard/{name}"
        chars_args = " ".join(characters)
        if need_adapters:
            ad_flag = "--adapters " + " ".join(f"{c}=/content/out/s4_14b/{c}/dpo_primary" for c in characters)
        else:
            ad_flag = ""

        reg_flag = f"--regimes {' '.join(regimes)}" if regimes else ""
        script = f"""
mkdir -p {remote_out}
python3 /content/repo/sim/sprint4_runner.py \\
  --mode {mode} \\
  {reg_flag} \\
  --model {model} --quant 4bit \\
  --characters {chars_args} \\
  --characters-dir /content/repo/characters \\
  {ad_flag} \\
  --games-per-pair {games_per_pair} \\
  --batch-size {batch_size} \\
  --turns 2 --neg-max-tokens 640 --dec-max-tokens 1024 \\
  --output-dir {remote_out}
"""

        def _snapshot(poll_idx: int) -> None:
            if poll_idx % 10 == 0:
                print(f"[parallel:{name}] Snapshot poll #{poll_idx} -> {local_out_dir}", flush=True)
                _stream_remote_dir_to_local(session, remote_out, local_out_dir)

        try:
            _run_detached_and_wait(
                session,
                f"shard_{name}",
                script,
                poll_sec=45,
                on_poll=_snapshot,
                budget=budget,
                cu_check_every_polls=10,
            )
        finally:
            try:
                _stream_remote_dir_to_local(session, remote_out, local_out_dir)
            except Exception as exc:
                print(f"[parallel:{name}] Final download warning: {exc}", flush=True)

        final_n = _count_shard_games(local_out_dir, exp_id)
        diag_path = local_out_dir / "diagnostics.json"
        diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
        print(f"[parallel:{name}] FINISHED ({final_n}/{target_games} games) | diag={diag}", flush=True)
        return {"name": name, "status": "done", "games": final_n, "diagnostics": diag}
    finally:
        _stop_session_safe(session)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run Sprint 4 Priorities 2 & 3 across up to 3 concurrent Colab L4 shards.")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--characters", nargs="+", default=DEFAULT_CAST)
    p.add_argument("--max-concurrent", type=int, default=3)
    p.add_argument("--prompt-batch-size", type=int, default=6)
    p.add_argument("--trained-batch-size", type=int, default=3)
    p.add_argument("--fixed-batch-size", type=int, default=5)
    p.add_argument("--rr-games", type=int, default=5)
    p.add_argument("--fo-games", type=int, default=2)
    p.add_argument("--baseline-cus", type=float, default=1144.37)
    p.add_argument("--hard-cu-cap", type=float, default=120.0)
    p.add_argument("--soft-cu-cap", type=float, default=112.0)
    args = p.parse_args(argv)

    budget = ThreadSafeBudgetTracker(args.baseline_cus, hard_cap=args.hard_cu_cap, soft_cap=args.soft_cu_cap)
    budget.check("parallel_launch_start")

    shards = [
        {
            "name": "prompt_only",
            "session": "s4-p2-prompt",
            "mode": "round_robin_5x",
            "regimes": ["prompt_only"],
            "games_per_pair": args.rr_games,
            "batch_size": args.prompt_batch_size,
            "target_games": 15 * args.rr_games,
            "need_adapters": False,
        },
        {
            "name": "cpt_sft_dpo",
            "session": "s4-p2-trained",
            "mode": "round_robin_5x",
            "regimes": ["cpt_sft_dpo"],
            "games_per_pair": args.rr_games,
            "batch_size": args.trained_batch_size,
            "target_games": 15 * args.rr_games,
            "need_adapters": True,
        },
        {
            "name": "fixed_opponent",
            "session": "s4-p3-fixed",
            "mode": "fixed_opponent",
            "regimes": None,
            "games_per_pair": args.fo_games,
            "batch_size": args.fixed_batch_size,
            "target_games": 30 * args.fo_games,
            "need_adapters": True,
        },
    ]

    # Filter out shards already 100% done locally
    pending_shards = []
    results: List[Dict[str, Any]] = []
    for sh in shards:
        exp_id = f"sprint4_{sh['mode']}"
        loc = REPO_ROOT / "results" / "sprint4_14b" / "_shards" / sh["name"]
        have = _count_shard_games(loc, exp_id)
        if have >= sh["target_games"]:
            print(f"[parallel] Shard '{sh['name']}' already complete ({have}/{sh['target_games']}).", flush=True)
            results.append({"name": sh["name"], "status": "already_complete", "games": have})
        else:
            pending_shards.append(sh)

    # Probe up to max_concurrent L4 sessions up front; if Colab caps concurrency at 2 or 1,
    # run allocated shards in parallel and queue remaining shards cleanly onto freed slots!
    wave_allocated: List[Dict[str, Any]] = []
    queued: List[Dict[str, Any]] = []

    for sh in pending_shards:
        if len(wave_allocated) < args.max_concurrent:
            if _try_alloc_l4(sh["session"], max_attempts=2):
                wave_allocated.append(sh)
            else:
                print(
                    f"[parallel] Could not allocate concurrent slot for '{sh['name']}' — "
                    "queuing to run automatically once an active L4 finishes.",
                    flush=True,
                )
                queued.append(sh)
        else:
            queued.append(sh)

    if not wave_allocated and queued:
        # Retry sequential fallback with longer patience for at least 1 L4
        for attempt in range(1, 5):
            if _try_alloc_l4(queued[0]["session"], max_attempts=2):
                wave_allocated.append(queued.pop(0))
                break
            time.sleep(25)
        if not wave_allocated:
            raise RuntimeError("Colab L4 pool unavailable (0 sessions allocated).")

    print(
        f"[parallel] Launching {len(wave_allocated)} concurrent L4 shard(s): "
        f"{[s['name'] for s in wave_allocated]} | Queued: {[s['name'] for s in queued]}",
        flush=True,
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(wave_allocated))) as ex:
            future_map = {
                ex.submit(
                    run_single_shard,
                    sh,
                    model=args.model,
                    characters=args.characters,
                    budget=budget,
                    already_allocated=True,
                ): sh
                for sh in wave_allocated
            }
            while future_map:
                done_futs, _ = concurrent.futures.wait(
                    future_map.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_futs:
                    sh = future_map.pop(fut)
                    try:
                        res = fut.result()
                        results.append(res)
                    except BudgetGuardExceeded as bge:
                        print(f"[parallel] BUDGET GUARD STOPPED SHARD {sh['name']}: {bge}", flush=True)
                        queued.clear()
                        results.append({"name": sh["name"], "status": "budget_stopped", "error": str(bge)})
                    except Exception as exc:
                        print(f"[parallel] Shard {sh['name']} FAILED: {exc}", flush=True)
                        results.append({"name": sh["name"], "status": "failed", "error": str(exc)})

                    # Launch next queued shard onto the freed GPU slot if budget permits!
                    if queued:
                        next_sh = queued.pop(0)
                        try:
                            budget.check(f"before_queued_{next_sh['name']}")
                            future_map[
                                ex.submit(
                                    run_single_shard,
                                    next_sh,
                                    model=args.model,
                                    characters=args.characters,
                                    budget=budget,
                                    already_allocated=False,
                                )
                            ] = next_sh
                        except BudgetGuardExceeded as bge:
                            print(f"[parallel] Skipping queued shard {next_sh['name']}: {bge}", flush=True)
                            queued.clear()
    finally:
        # Final safety sweep: ensure ZERO sessions remain active
        for sh in shards:
            subprocess.run([str(COLAB_BIN), "stop", "-s", sh["session"]], capture_output=True, check=False)
        final_u = get_live_usage()
        receipt_path = REPO_ROOT / "results" / "sprint4_14b" / "cu_receipt.json"
        existing = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {"runs": []}
        existing["runs"].append(
            {
                "session": "parallel_shards",
                "results": results,
                "baseline_cus": args.baseline_cus,
                "final_usage": final_u,
                "total_spent_since_baseline": round(args.baseline_cus - (final_u["balance"] or args.baseline_cus), 3),
                "checkpoints": budget.checkpoints,
            }
        )
        receipt_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(
            f"[parallel] ALL SHARDS FINISHED | balance={final_u.get('balance')} | "
            f"active={final_u.get('active_assignments')} | rate={final_u.get('usage_rate_per_hr')}/hr",
            flush=True,
        )
        print(json.dumps(results, indent=2), flush=True)

    return 0 if all(r.get("status") in ("done", "already_complete") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
