"""
Single-Load, Multi-GPU Sharded Tournament Runner for Split or Steal Take 2 & 2x2 Controls.

Loads Qwen3-14B (4-bit NF4) ONCE per GPU worker, mounts all needed LoRA adapters in VRAM,
and runs a crash-resumable, left-padded batched schedule using Take 1's Sprint 4 engine:
  - Exact same $100 / $500 / $1,000 game rules & concise 2-3 sentence private <thought>
  - neg_max_tokens=640, dec_max_tokens=1024 (zero truncation confounds)
  - Exact paired seeds (3000 + pair_idx*100 + g_idx) & alternating first-mover seats across all arms
  - Deterministic sharding across N concurrent GPUs (--shard-id / --num-shards)

Supported arms:
  - named_prompted     : TV cast, named system prompt, frozen base (Arm C)
  - named_trained      : TV cast, named system prompt + saved Take 2 TV LoRAs (Arm D)
  - blind_base         : TV cast IDs, neutral Player Alpha..Zeta prompt, frozen base (Arm E)
  - blind_in_context   : TV cast, neutral prompt + 25 anonymized dialogue turns, frozen base (Arm A)
  - blind_trained      : TV cast, neutral prompt + saved Take 2 TV LoRAs (Arm B)
  - exp1_blind_trained : Exp 1 Public Figures (gandhi..machiavelli), neutral Player Alpha..Zeta
                         prompt + saved Exp 1 Sprint 4 LoRAs (Exp 1 Blind Control)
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

from take2_tv.characters import BLIND_NEUTRAL_SYSTEM_PROMPT, TV_CHARACTERS

EXP1_BLIND_CAST: List[Tuple[str, str]] = [
    ("gandhi", "Player Alpha"),
    ("van_gogh", "Player Beta"),
    ("warren_buffett", "Player Gamma"),
    ("oscar_wilde", "Player Delta"),
    ("richard_nixon", "Player Epsilon"),
    ("machiavelli", "Player Zeta"),
]


def load_card(cards_dir: Path, char_id: str) -> Tuple[str, str]:
    cfg_path = cards_dir / f"{char_id}.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Character card not found: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return str(data["name"]), str(data["system_prompt"])


def main() -> int:
    p = argparse.ArgumentParser(description="Single-load multi-GPU sharded Take 2 & 2x2 controls runner.")
    p.add_argument(
        "--arm",
        required=True,
        choices=[
            "blind_trained",
            "blind_in_context",
            "named_prompted",
            "named_trained",
            "blind_base",
            "exp1_blind_trained",
        ],
    )
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--quant", default="4bit", choices=["auto", "none", "4bit"])
    p.add_argument("--adapters-dir", default=None)
    p.add_argument("--games-per-pair", type=int, default=5, help="15 pairs x 5 = 75 games/arm")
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

    if args.arm == "exp1_blind_trained":
        char_ids = [cid for cid, _ in EXP1_BLIND_CAST]
        char_meta: Dict[str, Tuple[str, str]] = {
            cid: (alias, BLIND_NEUTRAL_SYSTEM_PROMPT) for cid, alias in EXP1_BLIND_CAST
        }
        default_ad_dir = ROOT / "checkpoints" / "qwen14b_s4"
    else:
        char_ids = [c.character_id for c in TV_CHARACTERS]
        card_arm = (
            "named_prompted"
            if args.arm in ("named_prompted", "named_trained")
            else ("blind_in_context" if args.arm == "blind_in_context" else "blind_trained")
        )
        cards_dir = ROOT / "take2_tv" / "character_cards" / card_arm
        char_meta = {cid: load_card(cards_dir, cid) for cid in char_ids}
        default_ad_dir = ROOT / "checkpoints" / "qwen14b_take2_tv"

    adapters_dir = Path(args.adapters_dir) if args.adapters_dir else default_ad_dir

    all_pairs = list(itertools.combinations(char_ids, 2))
    # Preserve global 1-based pair_idx so paired seeds match regardless of --num-shards!
    indexed_pairs = [(idx, pair) for idx, pair in enumerate(all_pairs, start=1)]
    if args.pairs:
        wanted = {tuple(x.split(":", 1)) for x in args.pairs}
        my_pairs = [(idx, pair) for idx, pair in indexed_pairs if pair in wanted or (pair[1], pair[0]) in wanted]
    else:
        my_pairs = [(idx, pair) for i, (idx, pair) in enumerate(indexed_pairs) if i % args.num_shards == args.shard_id]

    use_ad = args.arm in ("blind_trained", "named_trained", "exp1_blind_trained")
    used_chars = sorted({c for _, (a, b) in my_pairs for c in (a, b)})
    adapters: Dict[str, str] = {}
    if use_ad:
        for cid in used_chars:
            ad_path = adapters_dir / cid / "dpo_primary"
            if not args.dry_run and not (ad_path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Missing trained adapter for {cid}: {ad_path}")
            adapters[f"{cid}_dpo"] = str(ad_path)

    exp_id = f"take2_{args.arm}_s{args.shard_id}of{args.num_shards}"
    out_dir = Path(args.out_root) / args.arm / f"shard_{args.shard_id}_of_{args.num_shards}"

    print(
        f"Split or Steal 2x2 | arm={args.arm} | shard {args.shard_id}/{args.num_shards} | "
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
            name=f"Take 2 / 2x2 ({args.arm}) shard {args.shard_id}/{args.num_shards} on {args.model}",
            regime=regime,
            description=f"2x2 control arm ({args.arm}, neg_max={args.neg_max_tokens}, dec_max={args.dec_max_tokens})",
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
