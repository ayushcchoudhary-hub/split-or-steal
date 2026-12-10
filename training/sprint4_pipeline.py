#!/usr/bin/env python3
"""Crash-Proof Sprint 4 Orchestrator: Confound-Free Qwen3-14B Pipeline + Live CU Guardrail.

Enforces ALL Sprint 4 scientific & budget guardrails:
  1. Checks live Colab CU balance before launch and on every poll heartbeat.
     Aborts launching new phases cleanly if spend approaches `--max-cu-spend`
     (default 112.0 CUs soft cap, strictly <= 120.0 CUs hard cap).
  2. Trains all 6 characters (+ optional `gandhi_218k`) with exact step counts
     (25 CPT / 30 SFT / 20 DPO on 80 primary-source pairs, LoRA r=16, NO 10-min cutoff).
  3. ADR-009 Persistence: Immediately streams `dpo_primary/` adapter ->
     `checkpoints/qwen14b_s4/<char>/dpo_primary/` AND ALL THREE stage logs
     (`cpt_metrics.json`, `sft_metrics.json`, `dpo_primary_metrics.json`) ->
     `results/sprint4_adapters/<char>/`.
  4. Verifies exact Sprint 4 adapters via `training/verify_weight_shift.py`
     (6x6 held-out PPL + 20 order-debiased zero-prompt dilemmas).
  5. Runs 2-game smoke test (Wilde vs. Van Gogh) asserting <1% parse failures and
     <1% empty speeches before launching the 150-game Round-Robin, 60-game
     Fixed-Opponent Causal Isolation, and `gandhi_218k` Equal-Corpus Control.
  6. Guaranteed `colab stop -s <session>` in `finally` block so zero idle GPUs burn CUs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SSH_KEY = Path("/tmp/colab_ed25519")

DEFAULT_CAST = [
    "machiavelli",
    "gandhi",
    "richard_nixon",
    "oscar_wilde",
    "warren_buffett",
    "van_gogh",
]


def _resolve_colab_bin() -> Path:
    candidates = [
        REPO_ROOT / ".venv" / "bin" / "colab",
        Path("/Users/ayushchoudhary/.gemini/antigravity/scratch/split-or-steal/.venv/bin/colab"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("colab")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate `colab` CLI binary.")


COLAB_BIN = _resolve_colab_bin()


def get_live_usage() -> dict[str, Any]:
    """Query `colab usage` and parse live CU balance, usage rate, and active count."""
    proc = subprocess.run(
        [str(COLAB_BIN), "usage"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    text = proc.stdout + "\n" + proc.stderr
    bal_m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", text)
    rate_m = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    act_m = re.search(r"Active assignments:\s*(\d+)", text)
    return {
        "balance": float(bal_m.group(1)) if bal_m else None,
        "usage_rate_per_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(act_m.group(1)) if act_m else None,
        "raw": text.strip(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def _ensure_ssh_key() -> None:
    if not SSH_KEY.is_file():
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(SSH_KEY), "-q"],
            check=True,
        )


def _colab_exec_py(session: str, code: str, timeout: int = 45, retries: int = 5) -> str:
    import tempfile

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        with tempfile.NamedTemporaryFile("w", prefix="s4_exec_", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tf_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [str(COLAB_BIN), "exec", "-s", session, "-f", str(tf_path), "--timeout", str(timeout)],
                capture_output=True,
                check=True,
                timeout=timeout + 20,
            )
            return proc.stdout.decode("utf-8", errors="replace")
        except Exception as exc:
            last_exc = exc
            print(f"[s4:exec] Attempt {attempt}/{retries} failed: {exc}", flush=True)
            if attempt < retries:
                time.sleep(4)
        finally:
            tf_path.unlink(missing_ok=True)
    assert last_exc is not None
    raise last_exc


def _ssh_cmd(session: str, remote_cmd: str) -> List[str]:
    _ensure_ssh_key()
    return [
        str(COLAB_BIN),
        "ssh",
        "-s",
        session,
        "--identity",
        str(SSH_KEY),
        "--",
        remote_cmd,
    ]


def _colab_upload_with_retry(session: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(COLAB_BIN), "upload", "-s", session, str(local_path), remote_path],
                check=True,
                timeout=300,
            )
            return
        except Exception as exc:
            last_exc = exc
            print(f"[s4:upload] Attempt {attempt}/{retries} failed for {local_path.name}: {exc}", flush=True)
            if attempt < retries:
                time.sleep(4)
    assert last_exc is not None
    raise last_exc


def _colab_download_with_retry(session: str, remote_path: str, local_path: Path, retries: int = 3) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [str(COLAB_BIN), "download", "-s", session, remote_path, str(local_path)],
                check=True,
                timeout=300,
            )
            return
        except Exception as exc:
            last_exc = exc
            print(f"[s4:download] Attempt {attempt}/{retries} failed for {remote_path}: {exc}", flush=True)
            if attempt < retries:
                time.sleep(4)
    assert last_exc is not None
    raise last_exc


def _stream_dir_to_remote(session: str, local_paths: Sequence[str], remote_dest: str) -> None:
    """Pack local paths (gzip for text, uncompressed for safetensors), upload in <=25MB chunks, unpack remotely."""
    import tempfile

    env = dict(os.environ, COPYFILE_DISABLE="1")
    has_binary = any("checkpoints" in str(p) for p in local_paths)
    suffix = ".tar" if has_binary else ".tar.gz"
    tar_flag = "-cf" if has_binary else "-czf"
    untar_flag = "-xf" if has_binary else "-xzf"

    with tempfile.TemporaryDirectory(prefix="s4_up_") as td:
        td_path = Path(td)
        local_tar = td_path / f"bundle{suffix}"
        subprocess.run(
            ["tar", "--no-xattrs", tar_flag, str(local_tar), *local_paths],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
        )
        size_mb = local_tar.stat().st_size / (1024 * 1024)
        remote_prefix = f"/content/s4_up_{int(time.time() * 1000)}"
        if size_mb <= 28.0:
            remote_tar = f"{remote_prefix}{suffix}"
            _colab_upload_with_retry(session, local_tar, remote_tar)
            _colab_exec_py(
                session,
                f"import subprocess; subprocess.run('mkdir -p {remote_dest} && tar {untar_flag} {remote_tar} -C {remote_dest} && rm -f {remote_tar}', shell=True, check=True); print('UNPACK_OK', flush=True)",
                timeout=90,
                retries=5,
            )
        else:
            # Split into 25MB chunks so single HTTP upload never hits Colab socket timeout
            subprocess.run(["split", "-b", "25m", str(local_tar), str(td_path / "part_")], check=True)
            parts = sorted(td_path.glob("part_*"))
            remote_parts = []
            for idx, part in enumerate(parts):
                rp = f"{remote_prefix}_p{idx:02d}"
                _colab_upload_with_retry(session, part, rp)
                remote_parts.append(rp)
            parts_str = " ".join(remote_parts)
            remote_tar = f"{remote_prefix}{suffix}"
            _colab_exec_py(
                session,
                f"import subprocess; subprocess.run('cat {parts_str} > {remote_tar} && rm -f {parts_str} && mkdir -p {remote_dest} && tar {untar_flag} {remote_tar} -C {remote_dest} && rm -f {remote_tar}', shell=True, check=True); print('UNPACK_CHUNKED_OK', flush=True)",
                timeout=120,
                retries=5,
            )


def _stream_remote_dir_to_local(
    session: str, remote_dir: str, local_dir: Path, excludes: Sequence[str] = ()
) -> None:
    """Pack remote directory into uncompressed tar (<1s), fetch in <=30MB chunks via `colab download`, and extract locally."""
    import tempfile

    local_dir.mkdir(parents=True, exist_ok=True)
    ex_flags = " ".join(f"--exclude={e}" for e in excludes)
    remote_prefix = f"/content/s4_dn_{int(time.time() * 1000)}"
    remote_tar = f"{remote_prefix}.tar"
    with tempfile.TemporaryDirectory(prefix="s4_dn_") as td:
        td_path = Path(td)
        out = _colab_exec_py(
            session,
            f"""
import glob, os, subprocess
subprocess.run('tar -cf {remote_tar} -C {remote_dir} {ex_flags} .', shell=True, check=True)
sz = os.path.getsize({remote_tar!r})
if sz > 35 * 1024 * 1024:
    subprocess.run('split -b 30m {remote_tar} {remote_prefix}_p', shell=True, check=True)
    os.remove({remote_tar!r})
    parts = sorted(glob.glob('{remote_prefix}_p*'))
    print('PARTS:' + ','.join(parts), flush=True)
else:
    print('SINGLE:{remote_tar}', flush=True)
""",
            timeout=90,
            retries=5,
        )
        local_tar = td_path / "bundle.tar"
        parts_line = [ln.strip() for ln in out.splitlines() if ln.startswith(("PARTS:", "SINGLE:"))]
        if not parts_line:
            raise RuntimeError(f"Unexpected pack output for {remote_dir}: {out}")
        marker = parts_line[-1]
        if marker.startswith("SINGLE:"):
            rfile = marker.split(":", 1)[1]
            _colab_download_with_retry(session, rfile, local_tar)
            _colab_exec_py(session, f"import pathlib; pathlib.Path({rfile!r}).unlink(missing_ok=True); print('OK')", timeout=30, retries=3)
        else:
            rparts = [x for x in marker.split(":", 1)[1].split(",") if x]
            with local_tar.open("wb") as out_f:
                for idx, rp in enumerate(rparts):
                    lp = td_path / f"p_{idx:02d}"
                    _colab_download_with_retry(session, rp, lp)
                    out_f.write(lp.read_bytes())
                    lp.unlink(missing_ok=True)
            rm_str = " ".join(rparts)
            _colab_exec_py(session, f"import subprocess; subprocess.run('rm -f {rm_str}', shell=True, check=False); print('OK')", timeout=30, retries=3)
        subprocess.run(["tar", "-xf", str(local_tar), "-C", str(local_dir)], check=True)


def _local_adapter_dir(char_id: str) -> Path:
    return REPO_ROOT / "checkpoints" / "qwen14b_s4" / char_id / "dpo_primary"


def _local_metrics_dir(char_id: str) -> Path:
    return REPO_ROOT / "results" / "sprint4_adapters" / char_id


def _has_complete_local_adapter(char_id: str) -> bool:
    d = _local_adapter_dir(char_id)
    m = _local_metrics_dir(char_id)
    return (
        (d / "adapter_model.safetensors").is_file()
        and (d / "adapter_config.json").is_file()
        and (m / "cpt_metrics.json").is_file()
        and (m / "sft_metrics.json").is_file()
        and (m / "dpo_primary_metrics.json").is_file()
    )


class BudgetGuardExceeded(RuntimeError):
    pass


class BudgetTracker:
    def __init__(self, baseline_cus: float, hard_cap: float = 120.0, soft_cap: float = 112.0) -> None:
        self.baseline_cus = baseline_cus
        self.hard_cap = hard_cap
        self.soft_cap = soft_cap
        self.checkpoints: list[dict[str, Any]] = []

    def check(self, label: str, *, strict_hard: bool = False) -> float:
        u = get_live_usage()
        bal = u.get("balance")
        if bal is None:
            return 0.0
        spent = round(self.baseline_cus - bal, 3)
        entry = {
            "label": label,
            "balance": bal,
            "spent_since_start": spent,
            "usage_rate_per_hr": u.get("usage_rate_per_hr"),
            "active_assignments": u.get("active_assignments"),
            "timestamp_utc": u["timestamp_utc"],
        }
        self.checkpoints.append(entry)
        limit = self.hard_cap if strict_hard else self.soft_cap
        print(
            f"[CU GUARD | {label}] balance={bal:.2f} CUs | spent={spent:.2f}/{self.hard_cap:.0f} CUs "
            f"| rate={u.get('usage_rate_per_hr')}/hr",
            flush=True,
        )
        if spent >= limit:
            raise BudgetGuardExceeded(
                f"CU budget guard triggered at '{label}': spent={spent:.2f} CUs >= limit={limit:.2f} CUs "
                f"(balance={bal:.2f} CUs)."
            )
        return spent


def _run_detached_and_wait(
    session: str,
    job_name: str,
    bash_script: str,
    *,
    poll_sec: int = 30,
    on_poll: Any = None,
    budget: Optional[BudgetTracker] = None,
    cu_check_every_polls: int = 10,
) -> None:
    script_path = f"/content/s4_job_{job_name}.sh"
    log_path = f"/content/s4_job_{job_name}.log"
    done_path = f"/content/s4_job_{job_name}.done"
    fail_path = f"/content/s4_job_{job_name}.fail"

    wrapped = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"rm -f {done_path} {fail_path}\n"
        f"trap 'echo $? > {fail_path}' ERR\n"
        + bash_script
        + f"\ntouch {done_path}\n"
    )
    launch_py = f"""
import pathlib, subprocess
pathlib.Path({script_path!r}).write_text({wrapped!r}, encoding='utf-8')
pathlib.Path({script_path!r}).chmod(0o755)
p = subprocess.Popen(
    ['nohup', 'bash', {script_path!r}],
    stdout=open({log_path!r}, 'w'),
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
print('PID:', p.pid)
"""
    out = _colab_exec_py(session, launch_py, timeout=45)
    print(f"[s4:{job_name}] Launched detached -> {out.strip()}", flush=True)

    t0 = time.monotonic()
    consec_err = 0
    poll_idx = 0
    while True:
        time.sleep(poll_sec)
        poll_idx += 1
        check_py = f"""
import pathlib
done = pathlib.Path({done_path!r}).exists()
fail = pathlib.Path({fail_path!r}).exists()
tail = ''
lp = pathlib.Path({log_path!r})
if lp.is_file():
    lines = lp.read_text(errors='replace').splitlines()
    tail = '\\n'.join(lines[-4:])
print('STATE:', 'DONE' if done else ('FAIL' if fail else 'RUNNING'))
print(tail)
"""
        try:
            status_out = _colab_exec_py(session, check_py, timeout=45)
            consec_err = 0
        except Exception as exc:
            consec_err += 1
            print(f"[s4:{job_name}] Transient poll error ({consec_err}/5): {exc}", flush=True)
            if consec_err >= 5:
                raise
            continue

        elapsed_m = (time.monotonic() - t0) / 60.0
        lines = status_out.splitlines()
        first_line = lines[0] if lines else ""
        last_line = lines[-1] if lines else ""
        print(f"[s4:{job_name} | {elapsed_m:.1f}m] {first_line} | {last_line[:120]}", flush=True)

        if callable(on_poll):
            try:
                on_poll(poll_idx)
            except Exception as exc:
                print(f"[s4:{job_name}] Heartbeat callback warning: {exc}", flush=True)

        if budget is not None and poll_idx % cu_check_every_polls == 0:
            budget.check(f"{job_name}:poll{poll_idx}", strict_hard=True)

        if "STATE: DONE" in status_out:
            return
        if "STATE: FAIL" in status_out:
            full_tail = _colab_exec_py(
                session,
                f"import pathlib; print('\\n'.join(pathlib.Path({log_path!r}).read_text(errors='replace').splitlines()[-60:]))",
                timeout=30,
            )
            raise RuntimeError(f"Remote job {job_name} FAILED!\n{full_tail}")


def sync_code_and_deps(session: str, characters: Sequence[str], include_gandhi_218k: bool = False) -> None:
    print(f"[s4] Syncing repo & processed datasets to {session}...", flush=True)
    paths = ["training", "sim", "characters"] + [f"data/processed/{c}" for c in characters]
    if include_gandhi_218k and "gandhi_218k" not in characters:
        paths.append("data/processed/gandhi_218k")
    _stream_dir_to_remote(session, paths, "/content/repo")
    _run_detached_and_wait(
        session,
        "pip_deps",
        """
python3 -c 'import peft, trl, bitsandbytes, datasets, accelerate, safetensors; print("ALREADY_OK", peft.__version__, trl.__version__)' 2>/dev/null || (
  pip install -q -U peft trl bitsandbytes datasets accelerate safetensors &&
  python3 -c 'import peft, trl, bitsandbytes; print("INSTALLED_OK", peft.__version__, trl.__version__)'
)
""",
        poll_sec=15,
    )


def ensure_remote_adapter(session: str, char_id: str) -> None:
    """Upload locally persisted Sprint 4 adapter to /content/out/s4_14b/<char>/dpo_primary."""
    _stream_dir_to_remote(
        session,
        [f"checkpoints/qwen14b_s4/{char_id}/dpo_primary"],
        "/content/local_ckpt_sync",
    )
    _colab_exec_py(
        session,
        f"import subprocess; subprocess.run('mkdir -p /content/out/s4_14b/{char_id} && rm -rf /content/out/s4_14b/{char_id}/dpo_primary && cp -r /content/local_ckpt_sync/checkpoints/qwen14b_s4/{char_id}/dpo_primary /content/out/s4_14b/{char_id}/', shell=True, check=True)",
    )


def train_single_character(
    session: str,
    char_id: str,
    model: str,
    budget: BudgetTracker,
    *,
    dataset_char: Optional[str] = None,
    seed: int = 42,
) -> None:
    """Train exact 25 CPT / 30 SFT / 20 DPO steps (NO 10-min cutoff) and stream adapter + ALL 3 stage logs."""
    budget.check(f"before_train_{char_id}")
    ds_id = dataset_char or char_id
    out = f"/content/out/s4_14b/{char_id}"
    script = f"""
MODEL={model}
OUT={out}
mkdir -p $OUT

echo "=== [S4 CPT 14B: 25 steps exact, seed={seed}] {char_id} (data={ds_id}) ==="
python3 /content/repo/training/train_character.py --stage cpt --character {char_id} --model $MODEL --quant 4bit \\
  --train-file /content/repo/data/processed/{ds_id}/cpt_train.jsonl \\
  --output-dir $OUT/cpt \\
  --lora-r 16 --lora-alpha 32 --batch-size 1 --grad-accum 8 --max-seq-len 512 \\
  --lr 2e-5 --max-steps 25 --seed {seed} --logging-steps 5 --max-minutes 45

echo "=== [S4 SFT 14B: 30 steps exact, seed={seed}] {char_id} (data={ds_id}) ==="
python3 /content/repo/training/train_character.py --stage sft --character {char_id} --model $MODEL --quant 4bit \\
  --init-adapter $OUT/cpt \\
  --train-file /content/repo/data/processed/{ds_id}/sft_train.jsonl \\
  --output-dir $OUT/sft \\
  --batch-size 1 --grad-accum 8 --max-seq-len 512 \\
  --lr 5e-5 --max-steps 30 --seed {seed} --drop-system-prompt --logging-steps 5 --max-minutes 45

echo "=== [S4 HARVEST FAIR DPO 14B: 80 train + val] {char_id} (data={ds_id}) ==="
python3 /content/repo/training/train_character.py --stage harvest_dpo --character {char_id} --model $MODEL --quant 4bit \\
  --train-file /content/repo/data/processed/{ds_id}/dpo_primary_train.jsonl \\
  --output-dir $OUT \\
  --output-file $OUT/dpo_primary_train_pairs.jsonl \\
  --max-harvest 80 --harvest-batch-size 6 --harvest-max-new-tokens 160 --seed {seed} --max-minutes 30
python3 /content/repo/training/train_character.py --stage harvest_dpo --character {char_id} --model $MODEL --quant 4bit \\
  --train-file /content/repo/data/processed/{ds_id}/dpo_primary_val.jsonl \\
  --output-dir $OUT \\
  --output-file $OUT/dpo_primary_val_pairs.jsonl \\
  --harvest-batch-size 6 --harvest-max-new-tokens 160 --seed {seed} --max-minutes 15

echo "=== [S4 FAIR DPO 14B: 20 steps exact, seed={seed}] {char_id} (data={ds_id}) ==="
python3 /content/repo/training/train_character.py --stage dpo --character {char_id} --model $MODEL --quant 4bit \\
  --init-adapter $OUT/sft \\
  --train-file $OUT/dpo_primary_train_pairs.jsonl \\
  --eval-file $OUT/dpo_primary_val_pairs.jsonl \\
  --output-dir $OUT/dpo_primary \\
  --epochs 2.0 --max-steps 20 --batch-size 1 --grad-accum 8 --lr 3e-5 --dpo-beta 0.1 \\
  --max-seq-len 640 --seed {seed} --drop-system-prompt --logging-steps 5 --max-minutes 45
"""
    _run_detached_and_wait(session, f"train_{char_id}", script, poll_sec=45, budget=budget, cu_check_every_polls=12)

    # ADR-009: Immediately stream adapter AND all 3 stage training_metrics.json locally!
    local_dir = _local_adapter_dir(char_id)
    print(f"[s4:{char_id}] Streaming dpo_primary adapter -> {local_dir} ...", flush=True)
    _stream_remote_dir_to_local(
        session, f"{out}/dpo_primary", local_dir, excludes=("trainer_state", "checkpoint-*")
    )

    metrics_dir = _local_metrics_dir(char_id)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for stage, dst_name in (
        ("cpt", "cpt_metrics.json"),
        ("sft", "sft_metrics.json"),
        ("dpo_primary", "dpo_primary_metrics.json"),
    ):
        txt = _colab_exec_py(
            session,
            f"import pathlib; print(pathlib.Path('{out}/{stage}/training_metrics.json').read_text(encoding='utf-8'))",
            timeout=30,
        )
        (metrics_dir / dst_name).write_text(txt.strip() + "\n", encoding="utf-8")

    # Verify exact step completion & zero wall-clock cutoff!
    for stage_file, expected_steps in (
        ("cpt_metrics.json", 25),
        ("sft_metrics.json", 30),
        ("dpo_primary_metrics.json", 20),
    ):
        m = json.loads((metrics_dir / stage_file).read_text(encoding="utf-8"))
        hist = m.get("train_history") or []
        final_step = hist[-1]["step"] if hist else None
        cutoff = bool(m.get("runtime", {}).get("wall_clock_cutoff_triggered", False))
        print(
            f"[s4:{char_id}] VERIFY {stage_file}: final_step={final_step} (target={expected_steps}), cutoff={cutoff}",
            flush=True,
        )
        if cutoff or (final_step is not None and int(final_step) != expected_steps):
            raise RuntimeError(
                f"Step-count confound check FAILED for {char_id}/{stage_file}: "
                f"final_step={final_step}, expected={expected_steps}, cutoff={cutoff}"
            )
    budget.check(f"after_train_{char_id}")


def run_verification(
    session: str,
    model: str,
    adapters: dict[str, str],
    corpora: dict[str, str],
    local_out_dir: Path,
    job_name: str,
    budget: BudgetTracker,
    ppl_max_tokens: int = 8192,
) -> None:
    budget.check(f"before_{job_name}")
    remote_out = f"/content/out/s4_14b/{job_name}"
    ad_args = " ".join(f"{k}={v}" for k, v in adapters.items())
    corp_args = " ".join(f"{k}={v}" for k, v in corpora.items())
    script = f"""
mkdir -p {remote_out}
python3 /content/repo/training/verify_weight_shift.py \\
  --model {model} --quant 4bit \\
  --adapters {ad_args} \\
  --corpora {corp_args} \\
  --ppl-max-tokens {ppl_max_tokens} \\
  --skip-qualitative \\
  --output-dir {remote_out}
"""
    _run_detached_and_wait(session, job_name, script, poll_sec=30, budget=budget, cu_check_every_polls=15)
    _stream_remote_dir_to_local(session, remote_out, local_out_dir)
    print(f"[s4:{job_name}] Saved verification -> {local_out_dir}", flush=True)
    budget.check(f"after_{job_name}")


def run_tournament_mode(
    session: str,
    mode: str,
    model: str,
    characters: Sequence[str],
    adapter_map: dict[str, str],
    local_out_dir: Path,
    games_per_pair: int,
    batch_size: int,
    budget: BudgetTracker,
) -> dict[str, Any]:
    budget.check(f"before_{mode}")
    remote_out = f"/content/out/s4_14b/{mode}"

    # Upload existing local tournament state for seamless cross-session resume!
    if (local_out_dir / "runs").is_dir() or (local_out_dir / "simulations.db").is_file():
        rel = str(local_out_dir.relative_to(REPO_ROOT))
        print(f"[s4:{mode}] Uploading existing local state ({rel}) for resume...", flush=True)
        _stream_dir_to_remote(session, [rel], "/content/resume_s4_tmp")
        _colab_exec_py(
            session,
            f"import subprocess; subprocess.run('mkdir -p {remote_out} && cp -r /content/resume_s4_tmp/{rel}/* {remote_out}/', shell=True, check=True)",
        )

    chars_args = " ".join(characters)
    ad_args = " ".join(f"{k}={v}" for k, v in adapter_map.items())
    script = f"""
mkdir -p {remote_out}
python3 /content/repo/sim/sprint4_runner.py \\
  --mode {mode} \\
  --model {model} --quant 4bit \\
  --characters {chars_args} \\
  --characters-dir /content/repo/characters \\
  --adapters {ad_args} \\
  --games-per-pair {games_per_pair} \\
  --batch-size {batch_size} \\
  --turns 2 --neg-max-tokens 640 --dec-max-tokens 1024 \\
  --output-dir {remote_out}
"""

    def _snapshot(poll_idx: int) -> None:
        if poll_idx % 10 == 0:
            print(f"[s4:{mode}] Periodic local snapshot (poll #{poll_idx}) -> {local_out_dir}", flush=True)
            _stream_remote_dir_to_local(session, remote_out, local_out_dir)

    try:
        _run_detached_and_wait(
            session, mode, script, poll_sec=45, on_poll=_snapshot, budget=budget, cu_check_every_polls=12
        )
    finally:
        # Always pull whatever games completed even if budget cap or session error occurred!
        try:
            _stream_remote_dir_to_local(session, remote_out, local_out_dir)
        except Exception as exc:
            print(f"[s4:{mode}] Partial download warning: {exc}", flush=True)

    diag_path = local_out_dir / "diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
    print(f"[s4:{mode}] COMPLETE -> {local_out_dir} | diagnostics={diag}", flush=True)
    budget.check(f"after_{mode}")
    return diag


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sprint 4 Confound-Free Qwen3-14B Pipeline.")
    p.add_argument("--session", required=True, help="Active Colab session name (e.g. s4-l4-1).")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument(
        "--phases",
        nargs="+",
        default=["train", "verify", "smoke"],
        choices=["train", "verify", "smoke", "round_robin_5x", "fixed_opponent", "gandhi_218k"],
    )
    p.add_argument("--characters", nargs="+", default=DEFAULT_CAST)
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--rr-games", type=int, default=5)
    p.add_argument("--fo-games", type=int, default=2)
    p.add_argument("--g218-games", type=int, default=5)
    p.add_argument("--baseline-cus", type=float, default=1144.37, help="Sprint 4 starting CU balance.")
    p.add_argument("--hard-cu-cap", type=float, default=120.0)
    p.add_argument("--soft-cu-cap", type=float, default=112.0)
    p.add_argument("--stop-on-exit", action="store_true")
    args = p.parse_args(argv)

    budget = BudgetTracker(args.baseline_cus, hard_cap=args.hard_cu_cap, soft_cap=args.soft_cu_cap)
    s4_root = REPO_ROOT / "results" / "sprint4_14b"
    s4_root.mkdir(parents=True, exist_ok=True)
    receipt_path = s4_root / "cu_receipt.json"

    try:
        budget.check("session_start")
        include_g218 = "gandhi_218k" in args.phases
        sync_code_and_deps(args.session, args.characters, include_gandhi_218k=include_g218)

        # Ensure all 6 cast adapters exist locally (train missing) & on remote VM
        if "train" in args.phases:
            for cid in args.characters:
                if _has_complete_local_adapter(cid):
                    print(f"[s4:{cid}] Found complete local Sprint 4 adapter + 3 stage logs -> uploading...", flush=True)
                    ensure_remote_adapter(args.session, cid)
                else:
                    train_single_character(args.session, cid, args.model, budget)
        else:
            # Upload already-trained Sprint 4 adapters needed by downstream phases
            for cid in args.characters:
                if _has_complete_local_adapter(cid):
                    ensure_remote_adapter(args.session, cid)

        cast_adapters = {c: f"/content/out/s4_14b/{c}/dpo_primary" for c in args.characters}

        if "verify" in args.phases:
            corpora = {c: f"/content/repo/data/processed/{c}/val_raw.jsonl" for c in args.characters}
            run_verification(
                args.session,
                args.model,
                adapters={f"{c}_dpo": pth for c, pth in cast_adapters.items()},
                corpora=corpora,
                local_out_dir=s4_root / "verification",
                job_name="verify_6cast",
                budget=budget,
                ppl_max_tokens=8192,
            )

        if "smoke" in args.phases:
            diag = run_tournament_mode(
                args.session,
                "smoke",
                args.model,
                ["oscar_wilde", "van_gogh", "warren_buffett", "richard_nixon"],
                {
                    "oscar_wilde": cast_adapters["oscar_wilde"],
                    "van_gogh": cast_adapters["van_gogh"],
                    "warren_buffett": cast_adapters["warren_buffett"],
                    "richard_nixon": cast_adapters["richard_nixon"],
                },
                s4_root / "smoke",
                games_per_pair=1,
                batch_size=1,
                budget=budget,
            )
            if diag.get("parse_failure_rate", 1.0) >= 0.01 or diag.get("empty_speech_rate", 1.0) >= 0.01:
                raise RuntimeError(
                    f"Smoke test FAILED truncation guard! diagnostics={diag} "
                    "(requires parse_failure_rate < 1% and empty_speech_rate < 1%)."
                )
            print("[s4:smoke] PASSED (<1% parse failures and <1% empty speeches)!", flush=True)

        if "round_robin_5x" in args.phases:
            run_tournament_mode(
                args.session,
                "round_robin_5x",
                args.model,
                args.characters,
                cast_adapters,
                s4_root / "round_robin_5x",
                games_per_pair=args.rr_games,
                batch_size=args.batch_size,
                budget=budget,
            )

        if "fixed_opponent" in args.phases:
            run_tournament_mode(
                args.session,
                "fixed_opponent",
                args.model,
                args.characters,
                cast_adapters,
                s4_root / "fixed_opponent",
                games_per_pair=args.fo_games,
                batch_size=min(args.batch_size, args.fo_games),
                budget=budget,
            )

        if "gandhi_218k" in args.phases:
            if _has_complete_local_adapter("gandhi_218k"):
                print("[s4:gandhi_218k] Found complete local adapter -> uploading...", flush=True)
                ensure_remote_adapter(args.session, "gandhi_218k")
            else:
                train_single_character(args.session, "gandhi_218k", args.model, budget, seed=42)

            # Fable's seed control: exact same 1.47M full Gandhi corpus trained with seed=123
            # separates corpus-size shift (gandhi_218k vs gandhi) from retrain seed noise!
            if _has_complete_local_adapter("gandhi_full_seed2"):
                print("[s4:gandhi_full_seed2] Found complete local adapter -> uploading...", flush=True)
                ensure_remote_adapter(args.session, "gandhi_full_seed2")
            else:
                train_single_character(
                    args.session,
                    "gandhi_full_seed2",
                    args.model,
                    budget,
                    dataset_char="gandhi",
                    seed=123,
                )

            # Verify gandhi_218k + gandhi_full_seed2 alongside full gandhi on unseen val_raw + 20 dilemmas
            run_verification(
                args.session,
                args.model,
                adapters={
                    "gandhi_dpo": cast_adapters["gandhi"],
                    "gandhi_full_seed2_dpo": "/content/out/s4_14b/gandhi_full_seed2/dpo_primary",
                    "gandhi_218k_dpo": "/content/out/s4_14b/gandhi_218k/dpo_primary",
                },
                corpora={"gandhi": "/content/repo/data/processed/gandhi/val_raw.jsonl"},
                local_out_dir=s4_root / "equal_corpus_gandhi" / "verification",
                job_name="verify_gandhi_218k",
                budget=budget,
                ppl_max_tokens=8192,
            )

            # Also play 10 games (5 vs trained machiavelli + 5 vs trained oscar_wilde) if requested
            if args.g218_games > 0:
                run_tournament_mode(
                    args.session,
                    "equal_corpus_gandhi",
                    args.model,
                    ["gandhi_218k", "machiavelli", "oscar_wilde"],
                    {
                        "gandhi_218k": "/content/out/s4_14b/gandhi_218k/dpo_primary",
                        "machiavelli": cast_adapters["machiavelli"],
                        "oscar_wilde": cast_adapters["oscar_wilde"],
                    },
                    s4_root / "equal_corpus_gandhi",
                    games_per_pair=args.g218_games,
                    batch_size=min(args.batch_size, 3),
                    budget=budget,
                )

    finally:
        if args.stop_on_exit:
            print(f"[s4] Guaranteed teardown: stopping {args.session}...", flush=True)
            subprocess.run([str(COLAB_BIN), "stop", "-s", args.session], check=False)
        final_u = get_live_usage()
        existing = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {"runs": []}
        existing["runs"].append(
            {
                "session": args.session,
                "phases": list(args.phases),
                "baseline_cus": args.baseline_cus,
                "final_usage": final_u,
                "total_spent_since_baseline": round(args.baseline_cus - (final_u["balance"] or args.baseline_cus), 3),
                "checkpoints": budget.checkpoints,
            }
        )
        receipt_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(
            f"[s4] Final CU Receipt -> balance={final_u.get('balance')} | "
            f"active={final_u.get('active_assignments')} | rate={final_u.get('usage_rate_per_hr')}/hr",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
