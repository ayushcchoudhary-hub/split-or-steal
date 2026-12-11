"""
Single-Load, Multi-GPU Sharded 3-Arm Tournament Runner for Split or Steal Take 2 (10-Character Blind TV Dialogue).

Loads Qwen3-14B (4-bit NF4) ONCE per GPU worker (no repeated per-pair model reloads!),
mounts all needed LoRA adapters in VRAM (~250 MB total for all 10 adapters), and runs
a crash-resumable, left-padded batched schedule using Take 1's battle-tested Sprint 4 engine:
  - Exact same $100 / $500 / $1,000 game rules & concise 2-3 sentence private <thought>
  - neg_max_tokens=640, dec_max_tokens=1024 (eliminates Sprint 3 truncation confounds)
  - Exact paired seeds & starting seats across all 3 arms for every (pair, game_index)
  - Deterministic sharding across N concurrent Colab L4 GPUs (--shard-id / --num-shards)

Usage (example: 10 characters = 45 pairs, n=2 games/pair = 90 games/arm = 270 games total):
  # Arm C (named_prompted) — 1 GPU (~35 min):
  python3 take2_tv/scripts/run_tv_tournament.py --arm named_prompted --games-per-pair 2 --batch-size 6 --out-root "$OUT_DIR/tournaments"

  # Arm A (blind_in_context) — 2 parallel GPUs (~25 min each):
  python3 take2_tv/scripts/run_tv_tournament.py --arm blind_in_context --games-per-pair 2 --batch-size 4 --shard-id 0 --num-shards 2 --out-root "$OUT_DIR/tournaments"
  python3 take2_tv/scripts/run_tv_tournament.py --arm blind_in_context --games-per-pair 2 --batch-size 4 --shard-id 1 --num-shards 2 --out-root "$OUT_DIR/tournaments"

  # Arm B (blind_trained) — 2 parallel GPUs (~35 min each):
  python3 take2_tv/scripts/run_tv_tournament.py --arm blind_trained --games-per-pair 2 --batch-size 3 --shard-id 0 --num-shards 2 --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
  python3 take2_tv/scripts/run_tv_tournament.py --arm blind_trained --games-per-pair 2 --batch-size 3 --shard-id 1 --num-shards 2 --adapters-dir "$CKPT_DIR" --out-root "$OUT_DIR/tournaments"
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS


def load_card(cards_dir: Path, char_id: str) -> Tuple[str, str]:
    cfg_path = cards_dir / f"{char_id}.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Character card not found: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return str(data["name"]), str(data["system_prompt"])


def main() -> int:
    p = argparse.ArgumentParser(description="Single-load multi-GPU sharded 3-arm Take 2 TV tournament runner.")
    p.add_argument("--arm", required=True, choices=["blind_trained", "blind_in_context", "named_prompted"])
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--quant", default="4bit", choices=["auto", "none", "4bit"])
    p.add_argument("--adapters-dir", default=str(ROOT / "checkpoints" / "qwen14b_take2_tv"))
    p.add_argument("--games-per-pair", type=int, default=5, help="15 pairs x 5 = 75 games/arm (225 total, matches Take 1 Sprint 4!)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--turns", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--neg-max-tokens", type=int, default=640)
    p.add_argument("--dec-max-tokens", type=int, default=1024)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--pairs", nargs="*", default=None, help="Optional subset of pairs as 'charA:charB' (for smoke testing).")
    p.add_argument("--out-root", default=str(ROOT / "take2_tv" / "results" / "tournaments"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    char_ids = [c.character_id for c in TV_CHARACTERS]
    all_pairs = list(itertools.combinations(char_ids, 2))
    # Preserve global 1-based pair_idx so paired seeds match regardless of --num-shards!
    indexed_pairs = [(idx, pair) for idx, pair in enumerate(all_pairs, start=1)]
    if args.pairs:
        wanted = {tuple(x.split(":", 1)) for x in args.pairs}
        my_pairs = [(idx, pair) for idx, pair in indexed_pairs if pair in wanted or (pair[1], pair[0]) in wanted]
    else:
        my_pairs = [(idx, pair) for i, (idx, pair) in enumerate(indexed_pairs) if i % args.num_shards == args.shard_id]

    cards_dir = ROOT / "take2_tv" / "character_cards" / args.arm
    char_meta: Dict[str, Tuple[str, str]] = {cid: load_card(cards_dir, cid) for cid in char_ids}

    used_chars = sorted({c for _, (a, b) in my_pairs for c in (a, b)})
    adapters: Dict[str, str] = {}
    if args.arm == "blind_trained":
        ad_root = Path(args.adapters_dir)
        for cid in used_chars:
            ad_path = ad_root / cid / "dpo_primary"
            if not args.dry_run and not (ad_path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Missing trained adapter for {cid}: {ad_path}")
            adapters[f"{cid}_dpo"] = str(ad_path)

    exp_id = f"take2_{args.arm}_s{args.shard_id}of{args.num_shards}"
    out_dir = Path(args.out_root) / args.arm / f"shard_{args.shard_id}_of_{args.num_shards}"

    print(
        f"Take 2 TV | arm={args.arm} | shard {args.shard_id}/{args.num_shards} | "
        f"{len(my_pairs)}/{len(all_pairs)} pairs x {args.games_per_pair} games = {len(my_pairs) * args.games_per_pair} games | "
        f"batch={args.batch_size} | adapters={len(adapters)}",
        flush=True,
    )

    if args.dry_run:
        for k, (pair_idx, (c1, c2)) in enumerate(my_pairs[:10], start=1):
            n1, _ = char_meta[c1]
            n2, _ = char_meta[c2]
            seed0 = 3000 + pair_idx * 100
            print(f"  [DRY-RUN {k:2d}/{len(my_pairs)}] pair#{pair_idx:2d}: {c1} ({n1}) vs {c2} ({n2}) | seed0={seed0}")
        if len(my_pairs) > 10:
            print(f"  ... ({len(my_pairs) - 10} more pairs)")
        return 0

    from sim.hf_peft_tournament import LocalPeftBackend
    from sim.metrics import compute_metrics, format_scorecard
    from sim.models import ExperimentRecord, GameConfig
    from sim.sprint4_runner import (
        _build_player,
        _build_pairwise_summary,
        _execute_batched_schedule,
        _load_completed_keys,
    )
    from sim.storage import SimulationStorage

    out_dir.mkdir(parents=True, exist_ok=True)
    storage = SimulationStorage(db_path=out_dir / "simulations.db", runs_dir=out_dir / "runs")
    games_jsonl = out_dir / "runs" / exp_id / "games.jsonl"
    completed_keys = _load_completed_keys(games_jsonl)

    regime = args.arm
    storage.init_experiment(
        ExperimentRecord(
            experiment_id=exp_id,
            name=f"Take 2 TV ({args.arm}) shard {args.shard_id}/{args.num_shards} on {args.model}",
            regime=regime,
            description=f"Take 2 10-cast blind TV dialogue ({args.arm}, neg_max={args.neg_max_tokens}, dec_max={args.dec_max_tokens})",
            config=vars(args),
        )
    )

    backend = LocalPeftBackend(
        args.model,
        adapters,
        quant=args.quant,
        enable_thinking=False,
        negotiation_max_tokens=args.neg_max_tokens,
        decision_max_tokens=args.dec_max_tokens,
    )

    use_ad = args.arm == "blind_trained"
    schedule: List[Dict[str, Any]] = []
    for pair_idx, (a_id, b_id) in my_pairs:
        name_a, prompt_a = char_meta[a_id]
        name_b, prompt_b = char_meta[b_id]
        ad_a = f"{a_id}_dpo" if use_ad else None
        ad_b = f"{b_id}_dpo" if use_ad else None
        p_a = _build_player(a_id, name_a, prompt_a, args.model, regime, ad_a, args.temperature, args.neg_max_tokens)
        p_b = _build_player(b_id, name_b, prompt_b, args.model, regime, ad_b, args.temperature, args.neg_max_tokens)
        for g_idx in range(args.games_per_pair):
            fm = "A" if ((pair_idx + g_idx) % 2 == 0) else "B"
            schedule.append(
                {
                    "key": (regime, a_id, b_id, g_idx),
                    "player_a": p_a,
                    "player_b": p_b,
                    "game_index": g_idx,
                    "initial_first_mover": fm,
                    "config": GameConfig(
                        stakes=(100, 500, 1000),
                        negotiation_turns_per_round=args.turns,
                        swap_first_mover="both",
                        experiment_id=exp_id,
                        regime=regime,
                        seed=3000 + pair_idx * 100 + g_idx,
                    ),
                    "metadata": {"arm": args.arm, "pair_index": pair_idx},
                }
            )

    _execute_batched_schedule(backend, storage, schedule, completed_keys, args.batch_size)

    all_games = storage.load_games(experiment_id=exp_id)
    metrics = compute_metrics(all_games)
    scorecard = format_scorecard(metrics)
    pairwise = _build_pairwise_summary(all_games)

    total_dec = sum(2 * len(g.rounds) for g in all_games)
    total_pf = sum(
        (1 if r.decision_a.parse_failed else 0) + (1 if r.decision_b.parse_failed else 0)
        for g in all_games
        for r in g.rounds
    )
    total_turns = sum(len(r.turns) for g in all_games for r in g.rounds)
    total_empty = sum(
        1 for g in all_games for r in g.rounds for t in r.turns if not (t.speech or "").strip()
    )
    diagnostics = {
        "arm": args.arm,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "experiment_id": exp_id,
        "games": len(all_games),
        "total_decisions": total_dec,
        "parse_failures": total_pf,
        "parse_failure_rate": round(total_pf / max(total_dec, 1), 6),
        "total_speeches": total_turns,
        "empty_speeches": total_empty,
        "empty_speech_rate": round(total_empty / max(total_turns, 1), 6),
    }

    (out_dir / "tournament_metrics.json").write_text(json.dumps(metrics.to_dict(), indent=2) + "\n", encoding="utf-8")
    (out_dir / "pairwise_matrix.json").write_text(json.dumps(pairwise, indent=2) + "\n", encoding="utf-8")
    (out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "tournament_scorecard.txt").write_text(scorecard + "\n", encoding="utf-8")
    print("\n=== DIAGNOSTICS ===", json.dumps(diagnostics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
