#!/usr/bin/env python3
"""Sprint 4 Confound-Free Multi-LoRA Tournament Runner (Batched + Resumable).

Supports all Sprint 4 evaluation experiments on a single loaded Qwen3-14B + Multi-LoRA
PEFT instance, with truncation-free token budgets (`512` negotiation / `1024` decision),
lossless batched multi-game execution across identical-adapter turns, and crash-proof
per-game JSONL + SQLite persistence:

  - ``smoke``:               2-game Wilde vs. Van Gogh truncation & speed check
  - ``round_robin_5x``:      15 pairs x 5 games x 2 regimes = 150 games (900 decisions)
  - ``fixed_opponent``:      30 ordered pairs x N games (Trained Seat A vs. Prompted Seat B)
  - ``equal_corpus_gandhi``: gandhi_218k vs. trained machiavelli (5) & oscar_wilde (5) = 10 games
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.engine import SplitOrStealEngine, resolve_payout
from sim.hf_peft_tournament import LocalPeftBackend, _load_character_prompt, _parse_kv_list
from sim.metrics import compute_metrics, format_scorecard
from sim.models import (
    DecisionRecord,
    ExperimentRecord,
    GameConfig,
    GameRecord,
    PlayerConfig,
    RoundRecord,
    TurnRecord,
    canonical_matchup_key,
    utc_now_iso,
)
from sim.parser import parse_decision_output, parse_negotiation_output
from sim.prompts import (
    build_decision_messages,
    build_decision_retry_messages,
    build_negotiation_messages,
)
from sim.storage import SimulationStorage


def _load_completed_keys(games_jsonl: Path) -> set[tuple[str, str, str, int]]:
    done: set[tuple[str, str, str, int]] = set()
    if not games_jsonl.is_file():
        return done
    for line in games_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            done.add(
                (
                    str(row.get("regime", "")),
                    str(row["player_a"]["character_id"]),
                    str(row["player_b"]["character_id"]),
                    int(row.get("game_index", 0)),
                )
            )
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
    return done


def _build_pairwise_summary(games: Sequence[GameRecord]) -> Dict[str, Any]:
    by_regime_pair: Dict[str, Dict[str, List[GameRecord]]] = defaultdict(lambda: defaultdict(list))
    for g in games:
        pair_key = f"{g.player_a.character_id}_vs_{g.player_b.character_id}"
        by_regime_pair[g.regime][pair_key].append(g)

    out: Dict[str, Any] = {}
    for regime, pairs in sorted(by_regime_pair.items()):
        out[regime] = {}
        for pair_key, pgames in sorted(pairs.items()):
            a_id = pgames[0].player_a.character_id
            b_id = pgames[0].player_b.character_id
            a_total = sum(g.total_winnings_a for g in pgames)
            b_total = sum(g.total_winnings_b for g in pgames)
            a_steals = sum(1 for g in pgames for r in g.rounds if r.decision_a.action == "STEAL")
            b_steals = sum(1 for g in pgames for r in g.rounds if r.decision_b.action == "STEAL")
            total_rounds = sum(len(g.rounds) for g in pgames)
            mutual_ruin = sum(
                1
                for g in pgames
                for r in g.rounds
                if r.decision_a.action == "STEAL" and r.decision_b.action == "STEAL"
            )
            empty_speeches = sum(
                1 for g in pgames for r in g.rounds for t in r.turns if not (t.speech or "").strip()
            )
            parse_fails = sum(
                (1 if r.decision_a.parse_failed else 0) + (1 if r.decision_b.parse_failed else 0)
                for g in pgames
                for r in g.rounds
            )
            out[regime][pair_key] = {
                "player_a": a_id,
                "player_b": b_id,
                "games": len(pgames),
                "rounds": total_rounds,
                "winnings_a": round(a_total, 2),
                "winnings_b": round(b_total, 2),
                "steal_rate_a": round(a_steals / max(total_rounds, 1), 4),
                "steal_rate_b": round(b_steals / max(total_rounds, 1), 4),
                "mutual_steal_rounds": mutual_ruin,
                "parse_failures": parse_fails,
                "empty_speeches": empty_speeches,
                "round_traces": [
                    " | ".join(
                        f"R{r.round_number}:{r.decision_a.action}/{r.decision_b.action}"
                        for r in g.rounds
                    )
                    for g in pgames
                ],
            }
    return out


def _play_batched_games(
    backend: LocalPeftBackend,
    game_specs: Sequence[dict[str, Any]],
) -> list[GameRecord]:
    """Play N independent games concurrently in lockstep batches on a single GPU.

    All specs in `game_specs` MUST share the same `(player_a.adapter_name,
    player_b.adapter_name, initial_first_mover, stakes, negotiation_turns_per_round)`.
    """
    if not game_specs:
        return []
    if len(game_specs) == 1:
        spec = game_specs[0]
        engine = SplitOrStealEngine(backend=backend)
        return [
            engine.play_game(
                spec["player_a"],
                spec["player_b"],
                config=spec["config"],
                game_index=spec["game_index"],
                initial_first_mover=spec["initial_first_mover"],
                metadata=spec.get("metadata"),
            )
        ]

    n = len(game_specs)
    states: list[dict[str, Any]] = []
    for spec in game_specs:
        cfg: GameConfig = spec["config"]
        g_idx = int(spec["game_index"])
        states.append(
            {
                "spec": spec,
                "game_id": str(uuid.uuid4()),
                "started_at": utc_now_iso(),
                "game_seed": (cfg.seed + g_idx) if cfg.seed is not None else None,
                "bankroll_a": 0.0,
                "bankroll_b": 0.0,
                "rounds": [],
            }
        )

    base_cfg: GameConfig = game_specs[0]["config"]
    total_rounds = len(base_cfg.stakes)
    init_fm: str = game_specs[0]["initial_first_mover"]
    other_seat = {"A": "B", "B": "A"}

    for r_idx, stake in enumerate(base_cfg.stakes):
        round_number = r_idx + 1
        first_mover = SplitOrStealEngine._round_first_mover(
            init_fm, r_idx, base_cfg.swaps_within_game
        )
        second_mover = other_seat[first_mover]
        speaking_order = (first_mover, second_mover)

        for st in states:
            st["round_turns"] = []
            st["turn_index"] = 0

        # Phase 1: Negotiation turns (batched across all N games!)
        for p_turn in range(1, base_cfg.negotiation_turns_per_round + 1):
            for seat in speaking_order:
                batch_items = []
                for st in states:
                    spec = st["spec"]
                    p_a: PlayerConfig = spec["player_a"]
                    p_b: PlayerConfig = spec["player_b"]
                    speaker = p_a if seat == "A" else p_b
                    opp = p_b if seat == "A" else p_a
                    my_br = st["bankroll_a"] if seat == "A" else st["bankroll_b"]
                    opp_br = st["bankroll_b"] if seat == "A" else st["bankroll_a"]
                    msgs = build_negotiation_messages(
                        player=speaker,
                        opponent_name=opp.display_name,
                        config=spec["config"],
                        round_number=round_number,
                        stake=stake,
                        prior_rounds=st["rounds"],
                        current_round_turns=st["round_turns"],
                        player_seat=seat,
                        player_bankroll=my_br,
                        opponent_bankroll=opp_br,
                        player_turn_number=p_turn,
                    )
                    ctx = SplitOrStealEngine._public_context(
                        round_number=round_number,
                        total_rounds=total_rounds,
                        stake=stake,
                        seat=seat,
                        prior_rounds=st["rounds"],
                        current_round_turns=st["round_turns"],
                        player_bankroll=my_br,
                        opponent_bankroll=opp_br,
                        seed=st["game_seed"],
                        player_turn_number=p_turn,
                    )
                    batch_items.append((msgs, speaker, "negotiation", ctx))

                responses = backend.generate_batch(batch_items)
                for st, resp in zip(states, responses):
                    spec = st["spec"]
                    speaker = spec["player_a"] if seat == "A" else spec["player_b"]
                    parsed = parse_negotiation_output(
                        resp.raw_text, reasoning_content=resp.thought or None
                    )
                    st["round_turns"].append(
                        TurnRecord(
                            round_number=round_number,
                            turn_index=st["turn_index"],
                            player_turn_number=p_turn,
                            speaker_seat=seat,
                            speaker_id=speaker.character_id,
                            speaker_name=speaker.display_name,
                            thought=parsed.thought,
                            speech=parsed.speech,
                            raw_output=resp.raw_text,
                            latency_ms=resp.latency_ms,
                            prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens,
                            model_name=resp.model or speaker.model_name,
                            parse_warning=parsed.parse_warning,
                            finish_reason=resp.finish_reason,
                        )
                    )
                    st["turn_index"] += 1

        # Phase 2: Simultaneous decisions for Seat A (batched) then Seat B (batched)
        decisions_by_seat: dict[str, list[DecisionRecord]] = {"A": [], "B": []}
        for seat in ("A", "B"):
            batch_items = []
            orig_msgs_list = []
            ctx_list = []
            for st in states:
                spec = st["spec"]
                p_a = spec["player_a"]
                p_b = spec["player_b"]
                player = p_a if seat == "A" else p_b
                opp = p_b if seat == "A" else p_a
                my_br = st["bankroll_a"] if seat == "A" else st["bankroll_b"]
                opp_br = st["bankroll_b"] if seat == "A" else st["bankroll_a"]
                msgs = build_decision_messages(
                    player=player,
                    opponent_name=opp.display_name,
                    config=spec["config"],
                    round_number=round_number,
                    stake=stake,
                    prior_rounds=st["rounds"],
                    current_round_turns=st["round_turns"],
                    player_seat=seat,
                    player_bankroll=my_br,
                    opponent_bankroll=opp_br,
                )
                ctx = SplitOrStealEngine._public_context(
                    round_number=round_number,
                    total_rounds=total_rounds,
                    stake=stake,
                    seat=seat,
                    prior_rounds=st["rounds"],
                    current_round_turns=st["round_turns"],
                    player_bankroll=my_br,
                    opponent_bankroll=opp_br,
                    seed=st["game_seed"],
                )
                orig_msgs_list.append(msgs)
                ctx_list.append(ctx)
                batch_items.append((msgs, player, "decision", ctx))

            first_resps = backend.generate_batch(batch_items)
            for idx, (st, resp) in enumerate(zip(states, first_resps)):
                spec = st["spec"]
                cfg = spec["config"]
                player = spec["player_a"] if seat == "A" else spec["player_b"]
                total_lat = resp.latency_ms
                total_pt = resp.prompt_tokens
                total_ct = resp.completion_tokens
                used_model = resp.model or player.model_name
                last_finish_reason = resp.finish_reason
                raw = resp.raw_text
                parsed = parse_decision_output(raw, reasoning_content=resp.thought or None)
                thought = parsed.thought
                retries = 0
                parse_failed = False
                parse_err = None
                action = parsed.action

                # Rare retry path runs single-item so valid games never pay extra latency
                attempt = 0
                while not (parsed.is_valid and action is not None) and attempt < cfg.max_decision_retries:
                    attempt += 1
                    retries += 1
                    parse_err = parsed.parse_error or "Unknown decision parse failure"
                    retry_msgs = build_decision_retry_messages(
                        orig_msgs_list[idx], previous_raw_output=raw, parse_error=parse_err
                    )
                    r2 = backend.generate(
                        messages=retry_msgs,
                        player=player,
                        phase="decision_retry",
                        context=ctx_list[idx],
                    )
                    used_model = r2.model or used_model
                    last_finish_reason = r2.finish_reason
                    total_lat += r2.latency_ms
                    total_pt += r2.prompt_tokens
                    total_ct += r2.completion_tokens
                    raw = r2.raw_text
                    parsed = parse_decision_output(raw, reasoning_content=r2.thought or None)
                    thought = parsed.thought
                    action = parsed.action

                if not (parsed.is_valid and action is not None):
                    action = cfg.fallback_action_on_parse_failure
                    parse_failed = True
                    parse_err = parsed.parse_error or "Unknown decision parse failure"
                else:
                    parse_failed = False
                    parse_err = None

                decisions_by_seat[seat].append(
                    DecisionRecord(
                        round_number=round_number,
                        seat=seat,
                        player_id=player.character_id,
                        player_name=player.display_name,
                        action=action,
                        thought=thought,
                        raw_output=raw,
                        payout=0.0,  # filled below
                        bankroll_after=0.0,  # filled below
                        latency_ms=round(total_lat, 3),
                        prompt_tokens=total_pt,
                        completion_tokens=total_ct,
                        model_name=used_model,
                        retry_count=retries,
                        parse_failed=parse_failed,
                        parse_error=parse_err,
                        finish_reason=last_finish_reason,
                    )
                )

        # Phase 3: Resolve round payouts
        for idx, st in enumerate(states):
            dec_a = decisions_by_seat["A"][idx]
            dec_b = decisions_by_seat["B"][idx]
            pay_a, pay_b, outcome = resolve_payout(dec_a.action, dec_b.action, stake)
            st["bankroll_a"] += pay_a
            st["bankroll_b"] += pay_b
            dec_a.payout = pay_a
            dec_a.bankroll_after = st["bankroll_a"]
            dec_b.payout = pay_b
            dec_b.bankroll_after = st["bankroll_b"]
            st["rounds"].append(
                RoundRecord(
                    round_number=round_number,
                    stake=stake,
                    first_mover_seat=first_mover,
                    turns=st["round_turns"],
                    decision_a=dec_a,
                    decision_b=dec_b,
                    outcome_label=outcome,
                )
            )

    finished_at = utc_now_iso()
    records: list[GameRecord] = []
    for st in states:
        spec = st["spec"]
        p_a = spec["player_a"]
        p_b = spec["player_b"]
        cfg = spec["config"]
        w_a = st["bankroll_a"]
        w_b = st["bankroll_b"]
        winner = "A" if w_a > w_b else ("B" if w_b > w_a else "TIE")
        records.append(
            GameRecord(
                game_id=st["game_id"],
                experiment_id=cfg.experiment_id,
                regime=cfg.regime,
                matchup_key=canonical_matchup_key(p_a.character_id, p_b.character_id),
                game_index=int(spec["game_index"]),
                seed=st["game_seed"],
                stakes=list(cfg.stakes),
                negotiation_turns_per_round=cfg.negotiation_turns_per_round,
                swap_first_mover=str(cfg.swap_first_mover),
                initial_first_mover_seat=str(spec["initial_first_mover"]),
                player_a=p_a,
                player_b=p_b,
                rounds=st["rounds"],
                total_winnings_a=w_a,
                total_winnings_b=w_b,
                winner_seat=winner,
                started_at=st["started_at"],
                completed_at=finished_at,
                metadata=dict(spec.get("metadata") or {}),
            )
        )
    return records


def _build_player(
    char_id: str,
    display_name: str,
    prompt: str,
    model_name: str,
    regime: str,
    adapter_name: Optional[str],
    temperature: float,
    max_tokens: int,
) -> PlayerConfig:
    return PlayerConfig(
        character_id=char_id,
        display_name=display_name,
        model_name=adapter_name or model_name,
        regime=regime,
        system_prompt=prompt,
        adapter_name=adapter_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _execute_batched_schedule(
    backend: LocalPeftBackend,
    storage: SimulationStorage,
    schedule: list[dict[str, Any]],
    completed_keys: set[tuple[str, str, str, int]],
    batch_size: int,
) -> None:
    """Group remaining games by (adapter_a, adapter_b, first_mover) and run in GPU batches."""
    pending = [s for s in schedule if s["key"] not in completed_keys]
    total_planned = len(schedule)
    done_now = len(completed_keys)
    print(
        f"[sprint4_runner] Planned={total_planned} | Cached={done_now} | Pending={len(pending)} | batch_size={batch_size}",
        flush=True,
    )
    if not pending:
        return

    # Group pending games so every batch has identical (adapter_a, adapter_b, first_mover)
    groups: dict[tuple[Optional[str], Optional[str], str], list[dict[str, Any]]] = defaultdict(list)
    group_order: list[tuple[Optional[str], Optional[str], str]] = []
    for s in pending:
        gkey = (s["player_a"].adapter_name, s["player_b"].adapter_name, s["initial_first_mover"])
        if gkey not in groups:
            group_order.append(gkey)
        groups[gkey].append(s)

    t0 = time.monotonic()
    for gkey in group_order:
        items = groups[gkey]
        for i in range(0, len(items), max(1, batch_size)):
            chunk = items[i : i + max(1, batch_size)]
            tb = time.monotonic()
            games = _play_batched_games(backend, chunk)
            batch_sec = time.monotonic() - tb
            for g, spec in zip(games, chunk):
                storage.save_game(g)
                completed_keys.add(spec["key"])
                done_now += 1
                trace = " | ".join(
                    f"R{r.round_number}:{r.decision_a.action}/{r.decision_b.action}" for r in g.rounds
                )
                pf = sum(
                    (1 if r.decision_a.parse_failed else 0) + (1 if r.decision_b.parse_failed else 0)
                    for r in g.rounds
                )
                emp = sum(1 for r in g.rounds for t in r.turns if not (t.speech or "").strip())
                elapsed_min = (time.monotonic() - t0) / 60.0
                print(
                    f"  [{done_now}/{total_planned} | {elapsed_min:.1f}m | {batch_sec / len(chunk):.1f}s/g] "
                    f"{g.regime} | {g.player_a.character_id} vs {g.player_b.character_id} G{g.game_index + 1}: "
                    f"{trace} -> ${g.total_winnings_a:.0f}/${g.total_winnings_b:.0f} (pf={pf}, emp={emp})",
                    flush=True,
                )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Sprint 4 Batched Confound-Free Split or Steal Runner.")
    p.add_argument(
        "--mode",
        required=True,
        choices=["smoke", "round_robin_5x", "fixed_opponent", "equal_corpus_gandhi"],
    )
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--quant", default="4bit", choices=["auto", "none", "4bit"])
    p.add_argument("--characters", nargs="+", required=True)
    p.add_argument("--characters-dir", default=str(REPO_ROOT / "characters"))
    p.add_argument("--adapters", nargs="*", default=[], help="CHAR_ID=PATH pairs (optional for prompt_only).")
    p.add_argument("--games-per-pair", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--turns", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--neg-max-tokens", type=int, default=640)
    p.add_argument("--dec-max-tokens", type=int, default=1024)
    p.add_argument(
        "--regimes",
        nargs="+",
        default=["prompt_only", "cpt_sft_dpo"],
        choices=["prompt_only", "cpt_sft_dpo"],
        help="Optional regime filter for round_robin_5x sharding (preserves exact paired seeds).",
    )
    p.add_argument("--experiment", default="")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args(argv)

    exp_id = args.experiment or f"sprint4_{args.mode}"
    raw_adapters = _parse_kv_list(args.adapters)
    adapters: Dict[str, str] = {}
    for k, v in raw_adapters.items():
        name = k if k.endswith("_dpo") else f"{k}_dpo"
        adapters[name] = v

    chars_dir = Path(args.characters_dir)
    char_meta: Dict[str, Tuple[str, str]] = {}
    for cid in args.characters:
        base_cid = "gandhi" if cid == "gandhi_218k" else cid
        char_meta[cid] = _load_character_prompt(chars_dir, base_cid)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = SimulationStorage(db_path=out_dir / "simulations.db", runs_dir=out_dir / "runs")
    games_jsonl = out_dir / "runs" / exp_id / "games.jsonl"
    completed_keys = _load_completed_keys(games_jsonl)

    storage.init_experiment(
        ExperimentRecord(
            experiment_id=exp_id,
            name=f"Sprint 4 ({args.mode}) on {args.model}",
            regime=args.mode,
            description=f"Sprint 4 {args.mode} (neg_max={args.neg_max_tokens}, dec_max={args.dec_max_tokens}, batch={args.batch_size})",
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

    schedule: list[dict[str, Any]] = []

    if args.mode == "smoke":
        # Test BOTH Sprint 3 failure pairs: Wilde vs Van Gogh (top decision truncations)
        # AND Buffett vs Nixon (top empty speeches) in trained mode!
        smoke_pairs = [("oscar_wilde", "van_gogh"), ("warren_buffett", "richard_nixon")]
        for idx, (a_id, b_id) in enumerate(smoke_pairs):
            if a_id not in char_meta or b_id not in char_meta:
                continue
            name_a, prompt_a = char_meta[a_id]
            name_b, prompt_b = char_meta[b_id]
            p_a = _build_player(a_id, name_a, prompt_a, args.model, "cpt_sft_dpo", f"{a_id}_dpo", args.temperature, args.neg_max_tokens)
            p_b = _build_player(b_id, name_b, prompt_b, args.model, "cpt_sft_dpo", f"{b_id}_dpo", args.temperature, args.neg_max_tokens)
            schedule.append(
                {
                    "key": ("cpt_sft_dpo", a_id, b_id, 0),
                    "player_a": p_a,
                    "player_b": p_b,
                    "game_index": 0,
                    "initial_first_mover": "A" if idx % 2 == 0 else "B",
                    "config": GameConfig(
                        stakes=(100, 500, 1000),
                        negotiation_turns_per_round=args.turns,
                        swap_first_mover="both",
                        experiment_id=exp_id,
                        regime="cpt_sft_dpo",
                        seed=1900 + idx,
                    ),
                }
            )

    elif args.mode == "round_robin_5x":
        pairs = list(itertools.combinations(args.characters, 2))
        selected_regimes = set(args.regimes)
        for regime in ("prompt_only", "cpt_sft_dpo"):
            if regime not in selected_regimes:
                continue
            use_ad = regime == "cpt_sft_dpo"
            for pair_idx, (a_id, b_id) in enumerate(pairs, start=1):
                name_a, prompt_a = char_meta[a_id]
                name_b, prompt_b = char_meta[b_id]
                ad_a = f"{a_id}_dpo" if use_ad else None
                ad_b = f"{b_id}_dpo" if use_ad else None
                p_a = _build_player(a_id, name_a, prompt_a, args.model, regime, ad_a, args.temperature, args.neg_max_tokens)
                p_b = _build_player(b_id, name_b, prompt_b, args.model, regime, ad_b, args.temperature, args.neg_max_tokens)
                for g_idx in range(args.games_per_pair):
                    # Alternate starting seat across both games AND pairs for near-exact 50/50 balance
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
                                seed=2000 + pair_idx * 100 + g_idx,
                            ),
                        }
                    )

    elif args.mode == "fixed_opponent":
        # 30 ordered pairs: Seat A = Trained (dpo_primary), Seat B = Prompted (Base 14B)
        ordered_pairs = [(a, b) for a in args.characters for b in args.characters if a != b]
        regime = "trained_vs_prompted"
        for pair_idx, (a_id, b_id) in enumerate(ordered_pairs, start=1):
            name_a, prompt_a = char_meta[a_id]
            name_b, prompt_b = char_meta[b_id]
            p_a = _build_player(a_id, name_a, prompt_a, args.model, "trained_seat", f"{a_id}_dpo", args.temperature, args.neg_max_tokens)
            p_b = _build_player(b_id, name_b, prompt_b, args.model, "prompted_seat", None, args.temperature, args.neg_max_tokens)
            for g_idx in range(args.games_per_pair):
                fm = "A" if (g_idx % 2 == 0) else "B"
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
                            seed=5000 + pair_idx * 100 + g_idx,
                        ),
                        "metadata": {"seat_a_trained": True, "seat_b_trained": False},
                    }
                )

    elif args.mode == "equal_corpus_gandhi":
        # gandhi_218k (using exact Gandhi system prompt & display name) vs trained machiavelli (5) & oscar_wilde (5)
        g_name, g_prompt = _load_character_prompt(chars_dir, "gandhi")
        regime = "equal_corpus_gandhi_218k"
        opponents = [("machiavelli", 1), ("oscar_wilde", 2)]
        for opp_id, opp_idx in opponents:
            opp_name, opp_prompt = _load_character_prompt(chars_dir, opp_id)
            p_a = _build_player("gandhi_218k", g_name, g_prompt, args.model, regime, "gandhi_218k_dpo", args.temperature, args.neg_max_tokens)
            p_b = _build_player(opp_id, opp_name, opp_prompt, args.model, regime, f"{opp_id}_dpo", args.temperature, args.neg_max_tokens)
            for g_idx in range(args.games_per_pair):
                fm = "A" if ((opp_idx + g_idx) % 2 == 0) else "B"
                schedule.append(
                    {
                        "key": (regime, "gandhi_218k", opp_id, g_idx),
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
                            seed=7000 + opp_idx * 100 + g_idx,
                        ),
                    }
                )

    _execute_batched_schedule(backend, storage, schedule, completed_keys, args.batch_size)

    all_games = storage.load_games(experiment_id=exp_id)
    metrics = compute_metrics(all_games)
    scorecard = format_scorecard(metrics)
    pairwise = _build_pairwise_summary(all_games)

    # Compute overall parse_failure and empty_speech diagnostics explicitly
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
        "mode": args.mode,
        "experiment_id": exp_id,
        "games": len(all_games),
        "total_decisions": total_dec,
        "parse_failures": total_pf,
        "parse_failure_rate": round(total_pf / max(total_dec, 1), 6),
        "total_speeches": total_turns,
        "empty_speeches": total_empty,
        "empty_speech_rate": round(total_empty / max(total_turns, 1), 6),
    }

    (out_dir / "tournament_metrics.json").write_text(
        json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "pairwise_matrix.json").write_text(
        json.dumps(pairwise, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "tournament_scorecard.txt").write_text(scorecard + "\n", encoding="utf-8")
    print("\n=== DIAGNOSTICS ===", json.dumps(diagnostics, indent=2), flush=True)
    print("\n" + scorecard, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
