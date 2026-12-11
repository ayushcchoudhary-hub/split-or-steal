"""
Multi-GPU Sharded 3-Arm Tournament Launcher for Split or Steal Take 2 (Blind TV Dialogue).

Reuses Take 1's battle-tested Sprint 4 runner (`sim/sprint4_runner.py`):
  - Exact same $100 / $500 / $1,000 game rules & concise 2-3 sentence private <thought>
  - neg_max_tokens=640, dec_max_tokens=1024 (eliminates Sprint 3 truncation confounds)
  - Lossless left-padded GPU batching (`LocalPeftBackend.generate_batch`)
  - Deterministic sharding across N concurrent Colab L4 GPUs (--shard-id / --num-shards)

Usage (parallelize across 3 GPUs per arm, or run 1 GPU per arm simultaneously!):
  GPU 0: python3 take2_tv/scripts/run_tv_tournament.py --arm named_prompted --games-per-pair 3 --batch-size 6
  GPU 1: python3 take2_tv/scripts/run_tv_tournament.py --arm blind_in_context --games-per-pair 3 --batch-size 4
  GPU 2: python3 take2_tv/scripts/run_tv_tournament.py --arm blind_trained --games-per-pair 3 --batch-size 3
"""

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS


def main():
    p = argparse.ArgumentParser(description="Run Take 2 TV 3-arm sharded Split or Steal tournament.")
    p.add_argument("--arm", required=True, choices=["blind_trained", "blind_in_context", "named_prompted"])
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--adapters-dir", default=str(ROOT / "checkpoints" / "qwen14b_take2_tv"))
    p.add_argument("--games-per-pair", type=int, default=3, help="3 = 45 games/arm (135 total); 5 = 75 games/arm (225 total)")
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out-root", default=str(ROOT / "take2_tv" / "results" / "tournaments"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    char_ids = [c.character_id for c in TV_CHARACTERS]
    all_pairs = list(itertools.combinations(char_ids, 2))
    my_pairs = [pair for i, pair in enumerate(all_pairs) if i % args.num_shards == args.shard_id]

    cards_dir = ROOT / "take2_tv" / "character_cards" / args.arm
    out_dir = Path(args.out_root) / args.arm / f"shard_{args.shard_id}_of_{args.num_shards}"
    out_dir.mkdir(parents=True, exist_ok=True)

    regime = "cpt_sft_dpo" if args.arm == "blind_trained" else "prompt_only"
    adapter_args = []
    if args.arm == "blind_trained":
        ad_root = Path(args.adapters_dir)
        for cid in char_ids:
            ad_path = ad_root / cid / "dpo_primary"
            if not args.dry_run and not ad_path.exists():
                raise FileNotFoundError(f"Missing trained adapter for {cid}: {ad_path}")
            adapter_args.append(f"{cid}={ad_path}")

    print(f"Take 2 TV | arm={args.arm} | shard {args.shard_id}/{args.num_shards} | {len(my_pairs)} pairs x {args.games_per_pair} games = {len(my_pairs) * args.games_per_pair} games")
    for pair_idx, (c1, c2) in enumerate(my_pairs):
        pair_out = out_dir / f"{c1}__{c2}"
        cmd = [
            sys.executable,
            str(ROOT / "sim" / "sprint4_runner.py"),
            "--mode", "round_robin",
            "--regimes", regime,
            "--model", args.model,
            "--quant", "4bit",
            "--characters", c1, c2,
            "--characters-dir", str(cards_dir),
            "--games-per-pair", str(args.games_per_pair),
            "--batch-size", str(args.batch_size),
            "--neg-max-tokens", "640",
            "--dec-max-tokens", "1024",
            "--experiment", f"take2_{args.arm}_{c1}_{c2}",
            "--output-dir", str(pair_out),
        ]
        if adapter_args:
            pair_adapters = [a for a in adapter_args if a.startswith((f"{c1}=", f"{c2}="))]
            cmd += ["--adapters"] + pair_adapters

        if args.dry_run:
            print(f"  [DRY-RUN {pair_idx + 1}/{len(my_pairs)}] {' '.join(cmd[:14])} ... --characters {c1} {c2}")
        else:
            print(f"  [RUN {pair_idx + 1}/{len(my_pairs)}] {c1} vs {c2} -> {pair_out}")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
