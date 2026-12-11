#!/usr/bin/env python3
"""Maximum-Parallelization Multi-GPU Colab Runner for Split or Steal — Complete 2x2 Controls.

Zero retraining — inference & probes ONLY using already-saved local LoRA adapters:
  1. Arm D (`named_trained`, 75 games)      — TV cast + named prompts + saved Take 2 v2 LoRAs
  2. Arm E (`blind_base`, 75 games)         — Neutral Player Alpha..Zeta + frozen Qwen3-14B (no LoRA)
  3. Exp 1 Blind (`exp1_blind_trained`, 75) — Public Figures + neutral blind prompt + saved Exp 1 LoRAs
  4. All 4 Probes (`run_2x2_probes.py`)     — 6x6 Take 2 PPL, Exp 1 + Base Leak Probe, 20-Dilemma
                                              Zero-Prompt (both casts), and Exact Weight Geometry.

Aggressively allocates up to --max-gpus concurrent Colab GPUs (A100 -> H100 -> L4),
shards arms across workers, stops each worker the instant its work finishes, streams snapshots
locally via ADR-009, and guarantees Active assignments: 0 in `finally`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from take2_tv.scripts.colab_take2_orchestrator import _detect_gpu_vram, _log
from training.sprint4_pipeline import (
    COLAB_BIN,
    _colab_exec_py,
    _run_detached_and_wait,
    _stream_dir_to_remote,
    _stream_remote_dir_to_local,
    get_live_usage,
)

TV_CHARS = ["jon_snow", "homer_simpson", "michael_scott", "tyrion", "george_costanza", "rick_sanchez"]
EXP1_CHARS = ["gandhi", "van_gogh", "warren_buffett", "oscar_wilde", "richard_nixon", "machiavelli"]

SMOKE_PAIRS = {
    "blind_base": "jon_snow:rick_sanchez",
    "named_trained": "jon_snow:george_costanza",
    "exp1_blind_trained": "gandhi:machiavelli",
}


def _try_start_session(name: str, gpu_order: Sequence[str] = ("A100", "H100", "L4"), timeout: int = 35) -> Optional[str]:
    for gpu in gpu_order:
        _log(f"[2x2] Attempting Colab {gpu} allocation for '{name}' (timeout={timeout}s)...")
        try:
            res = subprocess.run(
                [str(COLAB_BIN), "start", "--session", name, "--gpu", gpu],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if res.returncode == 0:
                _log(f"[2x2] Allocated '{name}' ({gpu}): {res.stdout.strip()}")
                return gpu
            err = (res.stdout + " " + res.stderr).strip().replace("\n", " ")[:180]
            _log(f"[2x2] {gpu} unavailable for '{name}': {err}")
        except subprocess.TimeoutExpired:
            _log(f"[2x2] {gpu} timed out ({timeout}s) for '{name}'.")
            # Cleanup any half-created session of same name before falling back
            subprocess.run(
                [str(COLAB_BIN), "stop", "--session", name],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
    return None


def _stop_session(name: str) -> None:
    _log(f"[2x2] Stopping Colab session '{name}'...")
    try:
        subprocess.run(
            [str(COLAB_BIN), "stop", "--session", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:
        _log(f"[2x2] Stop warning for '{name}': {exc}")


def _sync_worker_code(session: str, include_cleaned: bool = False) -> Tuple[str, float]:
    gpu_name, vram_gb = _detect_gpu_vram(session)
    _log(f"[2x2:{session}] Detected {gpu_name} ({vram_gb:.1f} GB VRAM) — syncing code & deps...")
    paths = [
        "sim",
        "training",
        "take2_tv/characters.py",
        "take2_tv/PREREGISTRATION.json",
        "take2_tv/character_cards/named_prompted",
        "take2_tv/character_cards/blind_trained",
        "take2_tv/scripts",
    ]
    if include_cleaned:
        paths.append("take2_tv/data/cleaned")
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


def _upload_adapter_set(session: str, kind: str) -> None:
    """Upload all 6 `dpo_primary` adapters for `tv` or `exp1`, ONE adapter at a time with retry."""
    if kind == "tv":
        chars = TV_CHARS
        base_rel = "checkpoints/qwen14b_take2_tv"
    elif kind == "exp1":
        chars = EXP1_CHARS
        base_rel = "checkpoints/qwen14b_s4"
    else:
        raise ValueError(kind)
    _log(f"[2x2:{session}] Uploading 6 '{kind}' dpo_primary LoRA adapters (1-by-1 with retries)...")
    for idx, c in enumerate(chars, start=1):
        rel = f"{base_rel}/{c}/dpo_primary"
        last_err = None
        for attempt in range(1, 4):
            try:
                _stream_dir_to_remote(session, [rel], "/content/repo")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                _log(f"[2x2:{session}] Upload retry {attempt}/3 for {c} ({exc})")
                time.sleep(5)
        if last_err is not None:
            raise last_err
        _log(f"[2x2:{session}] Uploaded '{kind}' adapter {idx}/6: {c}")
    _log(f"[2x2:{session}] Uploaded all 6 '{kind}' adapters cleanly.")


def _choose_batch_size(arm: str, vram_gb: float) -> int:
    if arm == "blind_base":
        if vram_gb >= 70.0:
            return 16
        if vram_gb >= 32.0:
            return 12
        return 8
    else:
        if vram_gb >= 70.0:
            return 10
        if vram_gb >= 32.0:
            return 8
        return 4


def _run_smoke_gate(session: str, arm: str) -> Dict[str, Any]:
    pair = SMOKE_PAIRS[arm]
    _log(f"[2x2:{session}] Running 2-game smoke gate for arm={arm} ({pair})...")
    remote_out = f"/content/smoke_{arm}"
    script = f"""
cd /content/repo
rm -rf {remote_out}
python3 -u take2_tv/scripts/run_tv_tournament.py \\
  --arm {arm} \\
  --model Qwen/Qwen3-14B \\
  --quant 4bit \\
  --pairs {pair} \\
  --games-per-pair 2 \\
  --batch-size 2 \\
  --out-root {remote_out}
"""
    _run_detached_and_wait(session, f"smoke_{arm}", script, poll_sec=15)
    local_smoke = REPO_ROOT / "take2_tv" / "results" / f"_smoke_{arm}"
    if local_smoke.exists():
        shutil.rmtree(local_smoke)
    _stream_remote_dir_to_local(session, f"{remote_out}/{arm}/shard_0_of_1", local_smoke)
    diag = json.loads((local_smoke / "diagnostics.json").read_text(encoding="utf-8"))
    shutil.rmtree(local_smoke, ignore_errors=True)
    _log(f"[2x2:{session}] SMOKE {arm}: {json.dumps(diag)}")
    if diag["parse_failures"] > 0 or diag["empty_speeches"] > 1:
        raise RuntimeError(f"Smoke gate FAILED for {arm}: {diag}")
    return diag


def _run_tournament_shard(
    session: str,
    arm: str,
    shard_id: int,
    num_shards: int,
    vram_gb: float,
    smoke_event: Optional[threading.Event] = None,
    do_smoke: bool = False,
) -> Dict[str, Any]:
    if do_smoke:
        _run_smoke_gate(session, arm)
        if smoke_event is not None:
            smoke_event.set()
    elif smoke_event is not None:
        _log(f"[2x2:{session}] Waiting for {arm} smoke gate before launching shard {shard_id}/{num_shards}...")
        ok = smoke_event.wait(timeout=1200)
        if not ok:
            raise RuntimeError(f"Timed out waiting for {arm} smoke gate!")

    bs = _choose_batch_size(arm, vram_gb)
    shard_dir_name = f"shard_{shard_id}_of_{num_shards}"
    local_out = REPO_ROOT / "take2_tv" / "results" / "tournaments" / arm / shard_dir_name
    local_out.mkdir(parents=True, exist_ok=True)
    remote_out = f"/content/out_{arm}_s{shard_id}"
    exp_id = f"take2_{arm}_s{shard_id}of{num_shards}"

    _log(f"[2x2:{session}] Starting {arm} shard {shard_id}/{num_shards} (batch_size={bs}, VRAM={vram_gb:.1f}GB)...")
    script = f"""
cd /content/repo
rm -rf {remote_out}
python3 -u take2_tv/scripts/run_tv_tournament.py \\
  --arm {arm} \\
  --model Qwen/Qwen3-14B \\
  --quant 4bit \\
  --games-per-pair 5 \\
  --batch-size {bs} \\
  --shard-id {shard_id} \\
  --num-shards {num_shards} \\
  --out-root {remote_out}
"""

    def _on_poll(poll_idx: int) -> None:
        if poll_idx % 6 == 0:
            try:
                _stream_remote_dir_to_local(session, f"{remote_out}/{arm}/{shard_dir_name}", local_out)
                gj = local_out / "runs" / exp_id / "games.jsonl"
                n = sum(1 for _ in gj.open(encoding="utf-8")) if gj.is_file() else 0
                _log(f"[2x2:{session}] Snapshot {arm} s{shard_id}/{num_shards}: {n} games persisted locally")
            except Exception as exc:
                _log(f"[2x2:{session}] Snapshot warning: {exc}")

    try:
        _run_detached_and_wait(session, f"{arm}_s{shard_id}", script, poll_sec=20, on_poll=_on_poll)
    finally:
        try:
            _stream_remote_dir_to_local(session, f"{remote_out}/{arm}/{shard_dir_name}", local_out)
        except Exception:
            pass

    diag = json.loads((local_out / "diagnostics.json").read_text(encoding="utf-8"))
    _log(f"[2x2:{session}] FINISHED {arm} shard {shard_id}/{num_shards}: {json.dumps(diag)}")
    return diag


def _run_probes_on_session(session: str, already_has_tv: bool, already_has_exp1: bool, already_has_cleaned: bool) -> None:
    _log(f"[2x2:{session}] Preparing all 4 probes (PPL 6x6 + Leak + 20-Dilemma + Weight Geometry)...")
    if not already_has_cleaned:
        _stream_dir_to_remote(session, ["take2_tv/data/cleaned"], "/content/repo")
    if not already_has_tv:
        _upload_adapter_set(session, "tv")
    if not already_has_exp1:
        _upload_adapter_set(session, "exp1")

    script = """
cd /content/repo
rm -rf /content/probes_out
mkdir -p /content/probes_out
python3 -u take2_tv/scripts/run_2x2_probes.py \
  --model Qwen/Qwen3-14B \
  --tv-adapters-dir /content/repo/checkpoints/qwen14b_take2_tv \
  --exp1-adapters-dir /content/repo/checkpoints/qwen14b_s4 \
  --out-dir /content/probes_out
"""
    _run_detached_and_wait(session, "probes_2x2", script, poll_sec=15)
    local_tmp = REPO_ROOT / "take2_tv" / "results" / "_probes_tmp"
    if local_tmp.exists():
        shutil.rmtree(local_tmp)
    _stream_remote_dir_to_local(session, "/content/probes_out", local_tmp)
    for fname in [
        "take2_perplexity_matrix.json",
        "exp1_blind_leak_probe.json",
        "zero_prompt_dilemmas_both_casts.json",
        "adapter_weight_geometry.json",
    ]:
        src = local_tmp / fname
        if not src.is_file():
            raise FileNotFoundError(f"Expected probe output missing: {src}")
        shutil.copyfile(src, REPO_ROOT / "take2_tv" / "results" / fname)
    shutil.rmtree(local_tmp, ignore_errors=True)
    _log(f"[2x2:{session}] ALL 4 PROBE JSONs PERSISTED LOCALLY!")


def main() -> int:
    p = argparse.ArgumentParser(description="Maximum-parallelization Colab runner for Split or Steal 2x2 controls.")
    p.add_argument("--max-gpus", type=int, default=6, help="Try to allocate up to N concurrent GPUs.")
    p.add_argument("--gpu-order", nargs="+", default=["A100", "H100", "L4"], help="Preference order per worker.")
    p.add_argument("--existing-sessions", nargs="*", default=None, help="Attach directly to already-allocated Colab session names.")
    p.add_argument(
        "--single-worker-plan",
        default=None,
        choices=["tv_plus_exp1_s1", "exp1_s0_plus_probes", "probes_only"],
        help="Optional explicit plan for a single recovery/parallel worker (does not wipe other arms!).",
    )
    p.add_argument("--prefix", default="c2x2", help="Colab session name prefix.")
    args = p.parse_args()

    t0 = time.time()
    cu_start = get_live_usage()
    _log(f"[2x2] Starting CU balance: {cu_start}")

    # Clean destination dirs ONLY when running full fleet (NOT in single-worker recovery mode!)
    if not args.single_worker_plan:
        for new_arm in ("named_trained", "blind_base", "exp1_blind_trained"):
            d = REPO_ROOT / "take2_tv" / "results" / "tournaments" / new_arm
            if d.exists():
                shutil.rmtree(d)

    allocated: List[Tuple[str, str]] = []  # (session_name, gpu_tier)
    stopped_set: set[str] = set()
    stop_lock = threading.Lock()

    def _safe_stop(sess: str) -> None:
        with stop_lock:
            if sess in stopped_set:
                return
            stopped_set.add(sess)
        _stop_session(sess)

    try:
        # Step 1: Attach to existing sessions OR allocate up to --max-gpus concurrent GPUs
        if args.existing_sessions:
            for sname in args.existing_sessions:
                allocated.append((sname, "EXISTING"))
            _log(f"[2x2] Attached to {len(allocated)} existing GPU session(s): {args.existing_sessions}")
        else:
            live_tiers = list(args.gpu_order)
            for idx in range(args.max_gpus):
                if not live_tiers:
                    break
                sname = f"{args.prefix}-w{idx}"
                tier = None
                for gpu in list(live_tiers):
                    t_res = _try_start_session(sname, gpu_order=(gpu,), timeout=25)
                    if t_res is not None:
                        tier = t_res
                        break
                    live_tiers.remove(gpu)
                if tier is None:
                    _log(f"[2x2] Concurrency/capacity limit reached after {len(allocated)} GPU(s).")
                    break
                allocated.append((sname, tier))

        if not allocated:
            raise RuntimeError("Could not allocate any Colab GPU session!")

        _log(f"[2x2] Allocated {len(allocated)} concurrent GPU worker(s): {allocated}")

        # Step 2: Sync code & pip deps on ALL workers in parallel
        worker_meta: Dict[str, Tuple[str, float]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(allocated)) as ex:
            futs = {ex.submit(_sync_worker_code, s, False): s for s, _ in allocated}
            for fut in concurrent.futures.as_completed(futs):
                s = futs[fut]
                worker_meta[s] = fut.result()

        # Sort workers by VRAM descending so fastest GPUs take the heaviest jobs
        workers = sorted([s for s, _ in allocated], key=lambda s: worker_meta[s][1], reverse=True)
        n = len(workers)
        _log(f"[2x2] Worker fleet ready (N={n}): {[(w, worker_meta[w]) for w in workers]}")

        smoke_events = {arm: threading.Event() for arm in ("named_trained", "blind_base", "exp1_blind_trained")}
        results_summary: Dict[str, Any] = {"shards": []}
        res_lock = threading.Lock()

        def _record(diag: Dict[str, Any]) -> None:
            with res_lock:
                results_summary["shards"].append(diag)

        # Build optimal parallel worker plans based on N allocated GPUs
        def run_worker_plan(sess: str, tasks: List[Dict[str, Any]]) -> None:
            vram = worker_meta[sess][1]
            has_tv = False
            has_exp1 = False
            has_cleaned = False
            try:
                # Pre-upload needed adapter sets once
                need_tv = any(t.get("arm") == "named_trained" or t.get("kind") == "probes" for t in tasks)
                need_exp1 = any(t.get("arm") == "exp1_blind_trained" or t.get("kind") == "probes" for t in tasks)
                # Only pre-upload what the FIRST task needs so blind_base starts at t=0!
                for t in tasks:
                    if t["kind"] == "arm":
                        arm = t["arm"]
                        if arm == "named_trained" and not has_tv:
                            _upload_adapter_set(sess, "tv")
                            has_tv = True
                        elif arm == "exp1_blind_trained" and not has_exp1:
                            _upload_adapter_set(sess, "exp1")
                            has_exp1 = True
                        diag = _run_tournament_shard(
                            sess,
                            arm,
                            t["shard_id"],
                            t["num_shards"],
                            vram,
                            smoke_event=smoke_events[arm],
                            do_smoke=t["do_smoke"],
                        )
                        _record(diag)
                    elif t["kind"] == "probes":
                        _run_probes_on_session(sess, has_tv, has_exp1, has_cleaned)
                        has_tv = has_exp1 = has_cleaned = True
            finally:
                # Stop THIS worker immediately as soon as its tasks finish so zero idle burn!
                _safe_stop(sess)

        plans: Dict[str, List[Dict[str, Any]]] = {w: [] for w in workers}
        if args.single_worker_plan:
            w0 = workers[0]
            if args.single_worker_plan == "tv_plus_exp1_s1":
                plans[w0] = [
                    {"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                    {"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 1, "num_shards": 2, "do_smoke": True},
                ]
            elif args.single_worker_plan == "exp1_s0_plus_probes":
                plans[w0] = [
                    {"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True},
                    {"kind": "probes"},
                ]
            elif args.single_worker_plan == "probes_only":
                plans[w0] = [{"kind": "probes"}]
        elif n >= 6:
            plans[workers[0]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True}]
            plans[workers[1]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False}]
            plans[workers[2]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True}]
            plans[workers[3]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False}]
            plans[workers[4]] = [{"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True}]
            plans[workers[5]] = [{"kind": "probes"}]
        elif n == 5:
            plans[workers[0]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True}]
            plans[workers[1]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False}]
            plans[workers[2]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True}]
            plans[workers[3]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False}]
            plans[workers[4]] = [
                {"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "probes"},
            ]
        elif n == 4:
            plans[workers[0]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True}]
            plans[workers[1]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False}]
            plans[workers[2]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True}]
            plans[workers[3]] = [
                {"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "probes"},
            ]
        elif n == 3:
            plans[workers[0]] = [{"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True}]
            plans[workers[1]] = [{"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True}]
            plans[workers[2]] = [
                {"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "probes"},
            ]
        elif n == 2:
            # Zero-wait balanced 2-GPU plan (~150-185m wall-clock on 2x L4):
            # W0: blind_base (75g, no upload -> t=0!) -> exp1_blind_trained s0/2 (40g + smoke) -> probes (~8m)
            # W1: named_trained (75g + smoke) -> exp1_blind_trained s1/2 (35g, smoke already cleared by W0!)
            plans[workers[0]] = [
                {"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 2, "do_smoke": True},
                {"kind": "probes"},
            ]
            plans[workers[1]] = [
                {"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 1, "num_shards": 2, "do_smoke": False},
            ]
        else:
            plans[workers[0]] = [
                {"kind": "arm", "arm": "blind_base", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "arm", "arm": "named_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "arm", "arm": "exp1_blind_trained", "shard_id": 0, "num_shards": 1, "do_smoke": True},
                {"kind": "probes"},
            ]

        _log(f"[2x2] Dispatching parallel worker plans: {json.dumps(plans)}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = {ex.submit(run_worker_plan, w, plans[w]): w for w in workers}
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        elapsed_min = round((time.time() - t0) / 60.0, 2)
        _log(f"[2x2] ALL WORKER PLANS COMPLETE in {elapsed_min} min!")
        return 0
    finally:
        for s, _ in allocated:
            _safe_stop(s)
        cu_end = get_live_usage()
        _log(f"[2x2] Ending CU balance: {cu_end}")
        receipt = {
            "run": "2x2_controls_inference_only",
            "allocated_workers": [{"session": s, "tier": t} for s, t in allocated],
            "cu_start": cu_start,
            "cu_end": cu_end,
            "cus_spent": round(float(cu_start.get("balance", 0)) - float(cu_end.get("balance", 0)), 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        (REPO_ROOT / "take2_tv" / "results" / "cu_receipt_2x2.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    raise SystemExit(main())
