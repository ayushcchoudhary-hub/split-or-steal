#!/usr/bin/env python3
"""Sprint 4 Statistical Analysis: 10,000-Resample Bootstrap CIs, 2x2 Causal Decomposition & Controls.

Reads Sprint 4 `games.jsonl` files from `results/sprint4_14b/` and computes:
  1. 10,000-resample game-level bootstrap 95% confidence intervals for every character's:
       - total winnings & avg winnings/game
       - leaderboard rank (mean rank & 95% CI)
       - split rate
       - mutual-steal rate (fraction of rounds ending STEAL/STEAL)
       - retaliation (revenge) rate
       - deception gap
       - paired regime shift (Trained - Prompted) 95% CIs
  2. Exact 2x2 Causal Decomposition from `round_robin_5x` + `fixed_opponent`:
       - P vs P (Prompted self vs Prompted opponent)
       - T vs P (Trained self vs Prompted opponent -> Seat A of fixed_opponent)
       - P vs T (Prompted self vs Trained opponent -> Seat B of fixed_opponent)
       - T vs T (Trained self vs Trained opponent)
       - Own-weight effect = E[T vs P] - E[P vs P]
       - Opponent-trained environment effect = E[T vs T] - E[T vs P]
       - Total shift = E[T vs T] - E[P vs P]
  3. Equal-corpus `gandhi_218k` vs full `gandhi` (1.47M words) comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

CAST = [
    "machiavelli",
    "gandhi",
    "richard_nixon",
    "oscar_wilde",
    "warren_buffett",
    "van_gogh",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _extract_game_player_stats(game: Dict[str, Any], seat: str) -> Dict[str, Any]:
    """Extract per-game sufficient statistics for one seat so bootstrap resampling is exact & fast."""
    opp_seat = "B" if seat == "A" else "A"
    winnings = float(game["total_winnings_a"] if seat == "A" else game["total_winnings_b"])
    rounds = sorted(game["rounds"], key=lambda r: r["round_number"])
    n_rounds = len(rounds)
    splits = 0
    mutual_steals = 0
    rev_opps = 0
    rev_cnt = 0
    parse_fails = 0
    empty_speeches = 0
    total_speeches = 0
    opp_prev = None

    for rnd in rounds:
        my_dec = rnd["decision_a"] if seat == "A" else rnd["decision_b"]
        opp_dec = rnd["decision_b"] if seat == "A" else rnd["decision_a"]
        act = my_dec["action"]
        opp_act = opp_dec["action"]
        if act == "SPLIT":
            splits += 1
        if act == "STEAL" and opp_act == "STEAL":
            mutual_steals += 1
        if opp_prev == "STEAL":
            rev_opps += 1
            if act == "STEAL":
                rev_cnt += 1
        if my_dec.get("parse_failed"):
            parse_fails += 1
        for t in rnd.get("turns", []):
            if t.get("speaker_seat") == seat:
                total_speeches += 1
                if not (t.get("speech") or "").strip():
                    empty_speeches += 1
        opp_prev = opp_act

    return {
        "winnings": winnings,
        "rounds": n_rounds,
        "splits": splits,
        "mutual_steals": mutual_steals,
        "rev_opps": rev_opps,
        "rev_cnt": rev_cnt,
        "parse_fails": parse_fails,
        "empty_speeches": empty_speeches,
        "total_speeches": total_speeches,
    }


def _pct_ci(samples: List[float], alpha: float = 0.05) -> Dict[str, Optional[float]]:
    clean = sorted(x for x in samples if x is not None and math.isfinite(x))
    if not clean:
        return {"mean": None, "lo95": None, "hi95": None}
    n = len(clean)
    lo_idx = max(0, min(n - 1, int(math.floor((alpha / 2.0) * n))))
    hi_idx = max(0, min(n - 1, int(math.ceil((1.0 - alpha / 2.0) * n)) - 1))
    return {
        "mean": round(sum(clean) / n, 4),
        "lo95": round(clean[lo_idx], 4),
        "hi95": round(clean[hi_idx], 4),
    }


def compute_round_robin_bootstrap(
    games: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified game-level bootstrap over pairs (preserves balanced round-robin schedule)."""
    rng = random.Random(seed)
    by_regime: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_regime[g["regime"]].append(g)

    out: Dict[str, Any] = {"n_bootstrap": n_boot, "regimes": {}, "regime_deltas": {}}

    # Pre-group games by (regime, matchup_key)
    for regime, rgames in sorted(by_regime.items()):
        by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        chars_seen: set[str] = set()
        for g in rgames:
            a_id = g["player_a"]["character_id"]
            b_id = g["player_b"]["character_id"]
            chars_seen.update([a_id, b_id])
            by_pair[f"{a_id}_vs_{b_id}"].append(g)

        chars = [c for c in CAST if c in chars_seen] + sorted(c for c in chars_seen if c not in CAST)
        pair_keys = sorted(by_pair.keys())

        # Precompute per-game sufficient stats for each pair
        pair_stats: Dict[str, List[tuple[str, Dict[str, Any], str, Dict[str, Any]]]] = {}
        for pk in pair_keys:
            entries = []
            for g in by_pair[pk]:
                a_id = g["player_a"]["character_id"]
                b_id = g["player_b"]["character_id"]
                entries.append(
                    (a_id, _extract_game_player_stats(g, "A"), b_id, _extract_game_player_stats(g, "B"))
                )
            pair_stats[pk] = entries

        # Observed point estimates
        obs = {
            c: {"win": 0.0, "games": 0, "rds": 0, "splits": 0, "msteal": 0, "rev_o": 0, "rev_c": 0, "pf": 0, "emp": 0, "sp": 0}
            for c in chars
        }
        for pk in pair_keys:
            for a_id, sa, b_id, sb in pair_stats[pk]:
                for cid, st in ((a_id, sa), (b_id, sb)):
                    o = obs[cid]
                    o["win"] += st["winnings"]
                    o["games"] += 1
                    o["rds"] += st["rounds"]
                    o["splits"] += st["splits"]
                    o["msteal"] += st["mutual_steals"]
                    o["rev_o"] += st["rev_opps"]
                    o["rev_c"] += st["rev_cnt"]
                    o["pf"] += st["parse_fails"]
                    o["emp"] += st["empty_speeches"]
                    o["sp"] += st["total_speeches"]

        obs_ranks = {
            c: idx + 1
            for idx, c in enumerate(sorted(chars, key=lambda x: (-obs[x]["win"], x)))
        }

        # Bootstrap arrays
        b_win = {c: [] for c in chars}
        b_avg_win = {c: [] for c in chars}
        b_rank = {c: [] for c in chars}
        b_split = {c: [] for c in chars}
        b_msteal = {c: [] for c in chars}
        b_revenge = {c: [] for c in chars}
        b_cast_msteal: List[float] = []
        b_cast_revenge: List[float] = []
        b_cast_split: List[float] = []

        for _ in range(n_boot):
            acc_win = {c: 0.0 for c in chars}
            acc_g = {c: 0 for c in chars}
            acc_rds = {c: 0 for c in chars}
            acc_sp = {c: 0 for c in chars}
            acc_ms = {c: 0 for c in chars}
            acc_ro = {c: 0 for c in chars}
            acc_rc = {c: 0 for c in chars}

            for pk in pair_keys:
                entries = pair_stats[pk]
                k = len(entries)
                for _i in range(k):
                    a_id, sa, b_id, sb = entries[rng.randrange(k)]
                    acc_win[a_id] += sa["winnings"]
                    acc_g[a_id] += 1
                    acc_rds[a_id] += sa["rounds"]
                    acc_sp[a_id] += sa["splits"]
                    acc_ms[a_id] += sa["mutual_steals"]
                    acc_ro[a_id] += sa["rev_opps"]
                    acc_rc[a_id] += sa["rev_cnt"]

                    acc_win[b_id] += sb["winnings"]
                    acc_g[b_id] += 1
                    acc_rds[b_id] += sb["rounds"]
                    acc_sp[b_id] += sb["splits"]
                    acc_ms[b_id] += sb["mutual_steals"]
                    acc_ro[b_id] += sb["rev_opps"]
                    acc_rc[b_id] += sb["rev_cnt"]

            order = sorted(chars, key=lambda x: (-acc_win[x], x))
            rank_map = {c: idx + 1 for idx, c in enumerate(order)}
            tot_rds = sum(acc_rds.values())
            tot_sp = sum(acc_sp.values())
            tot_ms = sum(acc_ms.values())
            tot_ro = sum(acc_ro.values())
            tot_rc = sum(acc_rc.values())
            b_cast_split.append(tot_sp / max(tot_rds, 1))
            b_cast_msteal.append(tot_ms / max(tot_rds, 1))
            if tot_ro > 0:
                b_cast_revenge.append(tot_rc / tot_ro)

            for c in chars:
                b_win[c].append(acc_win[c])
                b_avg_win[c].append(acc_win[c] / max(acc_g[c], 1))
                b_rank[c].append(float(rank_map[c]))
                b_split[c].append(acc_sp[c] / max(acc_rds[c], 1))
                b_msteal[c].append(acc_ms[c] / max(acc_rds[c], 1))
                if acc_ro[c] > 0:
                    b_revenge[c].append(acc_rc[c] / acc_ro[c])

        reg_summary: Dict[str, Any] = {
            "games": len(rgames),
            "cast_overall": {
                "split_rate": round(sum(o["splits"] for o in obs.values()) / max(sum(o["rds"] for o in obs.values()), 1), 4),
                "split_rate_ci95": _pct_ci(b_cast_split),
                "mutual_steal_rate": round(sum(o["msteal"] for o in obs.values()) / max(sum(o["rds"] for o in obs.values()), 1), 4),
                "mutual_steal_rate_ci95": _pct_ci(b_cast_msteal),
                "revenge_rate": round(sum(o["rev_c"] for o in obs.values()) / max(sum(o["rev_o"] for o in obs.values()), 1), 4),
                "revenge_rate_ci95": _pct_ci(b_cast_revenge),
                "parse_failures": sum(o["pf"] for o in obs.values()),
                "empty_speeches": sum(o["emp"] for o in obs.values()),
            },
            "by_character": {},
        }
        for c in chars:
            o = obs[c]
            reg_summary["by_character"][c] = {
                "games": o["games"],
                "total_winnings": round(o["win"], 2),
                "total_winnings_ci95": _pct_ci(b_win[c]),
                "avg_winnings": round(o["win"] / max(o["games"], 1), 2),
                "avg_winnings_ci95": _pct_ci(b_avg_win[c]),
                "rank": obs_ranks[c],
                "rank_ci95": _pct_ci(b_rank[c]),
                "split_rate": round(o["splits"] / max(o["rds"], 1), 4),
                "split_rate_ci95": _pct_ci(b_split[c]),
                "mutual_steal_rate": round(o["msteal"] / max(o["rds"], 1), 4),
                "mutual_steal_rate_ci95": _pct_ci(b_msteal[c]),
                "revenge_rate": round(o["rev_c"] / o["rev_o"], 4) if o["rev_o"] else None,
                "revenge_rate_ci95": _pct_ci(b_revenge[c]),
                "revenge_opps": o["rev_o"],
                "parse_failures": o["pf"],
                "empty_speeches": o["emp"],
            }
        out["regimes"][regime] = reg_summary

        # Save raw bootstrap samples transiently on out? No, compute delta right below
        out.setdefault("_tmp_boot", {})[regime] = {
            "avg_win": b_avg_win,
            "win": b_win,
            "split": b_split,
            "msteal": b_msteal,
            "revenge": b_revenge,
            "cast_revenge": b_cast_revenge,
            "cast_msteal": b_cast_msteal,
        }

    if "prompt_only" in out["regimes"] and "cpt_sft_dpo" in out["regimes"]:
        p_b = out["_tmp_boot"]["prompt_only"]
        t_b = out["_tmp_boot"]["cpt_sft_dpo"]
        deltas: Dict[str, Any] = {}
        for c in CAST:
            if c in p_b["avg_win"] and c in t_b["avg_win"]:
                diff_avg = [t - p for t, p in zip(t_b["avg_win"][c], p_b["avg_win"][c])]
                diff_tot = [t - p for t, p in zip(t_b["win"][c], p_b["win"][c])]
                diff_sp = [t - p for t, p in zip(t_b["split"][c], p_b["split"][c])]
                diff_ms = [t - p for t, p in zip(t_b["msteal"][c], p_b["msteal"][c])]
                p_obs = out["regimes"]["prompt_only"]["by_character"][c]
                t_obs = out["regimes"]["cpt_sft_dpo"]["by_character"][c]
                pct_chg = (
                    round(100.0 * (t_obs["avg_winnings"] - p_obs["avg_winnings"]) / p_obs["avg_winnings"], 2)
                    if p_obs["avg_winnings"]
                    else None
                )
                deltas[c] = {
                    "delta_avg_winnings": round(t_obs["avg_winnings"] - p_obs["avg_winnings"], 2),
                    "delta_avg_winnings_pct": pct_chg,
                    "delta_avg_winnings_ci95": _pct_ci(diff_avg),
                    "delta_total_winnings_ci95": _pct_ci(diff_tot),
                    "delta_split_rate": round(t_obs["split_rate"] - p_obs["split_rate"], 4),
                    "delta_split_rate_ci95": _pct_ci(diff_sp),
                    "delta_mutual_steal_rate": round(t_obs["mutual_steal_rate"] - p_obs["mutual_steal_rate"], 4),
                    "delta_mutual_steal_rate_ci95": _pct_ci(diff_ms),
                    "p_trained_gt_prompted": round(sum(1 for d in diff_avg if d > 0) / max(len(diff_avg), 1), 4),
                }
        out["regime_deltas"] = deltas

    out.pop("_tmp_boot", None)
    return out


def compute_causal_2x2(
    rr_games: Sequence[Dict[str, Any]],
    fo_games: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 101,
) -> Dict[str, Any]:
    """Exact 2x2 factorial decomposition: (P vs P), (T vs P), (P vs T), (T vs T)."""
    cells: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "P_vs_P": defaultdict(list),
        "T_vs_P": defaultdict(list),
        "P_vs_T": defaultdict(list),
        "T_vs_T": defaultdict(list),
    }

    for g in rr_games:
        cell = "P_vs_P" if g["regime"] == "prompt_only" else "T_vs_T"
        cells[cell][g["player_a"]["character_id"]].append(_extract_game_player_stats(g, "A"))
        cells[cell][g["player_b"]["character_id"]].append(_extract_game_player_stats(g, "B"))

    for g in fo_games:
        # Seat A is Trained, Seat B is Prompted
        cells["T_vs_P"][g["player_a"]["character_id"]].append(_extract_game_player_stats(g, "A"))
        cells["P_vs_T"][g["player_b"]["character_id"]].append(_extract_game_player_stats(g, "B"))

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"games": 0, "avg_winnings": None, "split_rate": None, "steal_rate": None, "mutual_steal_rate": None, "revenge_rate": None}
        rds = sum(r["rounds"] for r in rows)
        sp = sum(r["splits"] for r in rows)
        ms = sum(r["mutual_steals"] for r in rows)
        ro = sum(r["rev_opps"] for r in rows)
        rc = sum(r["rev_cnt"] for r in rows)
        return {
            "games": len(rows),
            "avg_winnings": round(sum(r["winnings"] for r in rows) / len(rows), 2),
            "split_rate": round(sp / max(rds, 1), 4),
            "steal_rate": round(1.0 - sp / max(rds, 1), 4),
            "mutual_steal_rate": round(ms / max(rds, 1), 4),
            "revenge_rate": round(rc / ro, 4) if ro else None,
        }

    rng = random.Random(seed)
    by_char: Dict[str, Any] = {}
    for c in CAST:
        c_pp = _agg(cells["P_vs_P"][c])
        c_tp = _agg(cells["T_vs_P"][c])
        c_pt = _agg(cells["P_vs_T"][c])
        c_tt = _agg(cells["T_vs_T"][c])

        # Bootstrap CIs for own-weight effect (T_vs_P - P_vs_P) and opponent-trained effect (T_vs_T - T_vs_P)
        rows_pp = cells["P_vs_P"][c]
        rows_tp = cells["T_vs_P"][c]
        rows_pt = cells["P_vs_T"][c]
        rows_tt = cells["T_vs_T"][c]

        b_own, b_opp, b_tot = [], [], []
        if rows_pp and rows_tp and rows_tt:
            w_pp = [r["winnings"] for r in rows_pp]
            w_tp = [r["winnings"] for r in rows_tp]
            w_tt = [r["winnings"] for r in rows_tt]
            n_pp, n_tp, n_tt = len(w_pp), len(w_tp), len(w_tt)
            for _ in range(n_boot):
                m_pp = sum(w_pp[rng.randrange(n_pp)] for _ in range(n_pp)) / n_pp
                m_tp = sum(w_tp[rng.randrange(n_tp)] for _ in range(n_tp)) / n_tp
                m_tt = sum(w_tt[rng.randrange(n_tt)] for _ in range(n_tt)) / n_tt
                b_own.append(m_tp - m_pp)
                b_opp.append(m_tt - m_tp)
                b_tot.append(m_tt - m_pp)

        own_eff = (
            round(c_tp["avg_winnings"] - c_pp["avg_winnings"], 2)
            if (c_tp["avg_winnings"] is not None and c_pp["avg_winnings"] is not None)
            else None
        )
        opp_eff = (
            round(c_tt["avg_winnings"] - c_tp["avg_winnings"], 2)
            if (c_tt["avg_winnings"] is not None and c_tp["avg_winnings"] is not None)
            else None
        )
        own_vs_t = (
            round(c_tt["avg_winnings"] - c_pt["avg_winnings"], 2)
            if (c_tt["avg_winnings"] is not None and c_pt["avg_winnings"] is not None)
            else None
        )
        tot_eff = (
            round(c_tt["avg_winnings"] - c_pp["avg_winnings"], 2)
            if (c_tt["avg_winnings"] is not None and c_pp["avg_winnings"] is not None)
            else None
        )

        by_char[c] = {
            "P_vs_P": c_pp,
            "T_vs_P": c_tp,
            "P_vs_T": c_pt,
            "T_vs_T": c_tt,
            "decomposition_avg_winnings": {
                "own_weight_effect_vs_prompted_opp": own_eff,
                "own_weight_effect_ci95": _pct_ci(b_own),
                "opponent_trained_effect_given_trained_self": opp_eff,
                "opponent_trained_effect_ci95": _pct_ci(b_opp),
                "own_weight_effect_vs_trained_opp": own_vs_t,
                "total_shift_TT_minus_PP": tot_eff,
                "total_shift_ci95": _pct_ci(b_tot),
            },
        }

    return {
        "n_bootstrap": n_boot,
        "fixed_opponent_games": len(fo_games),
        "by_character": by_char,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Compute Sprint 4 bootstrap CIs and 2x2 causal decomposition.")
    p.add_argument("--sprint4-dir", default=str(REPO_ROOT / "results" / "sprint4_14b"))
    p.add_argument("--n-boot", type=int, default=10_000)
    args = p.parse_args(argv)

    s4 = Path(args.sprint4_dir)
    rr_jsonl = s4 / "round_robin_5x" / "runs" / "sprint4_round_robin_5x" / "games.jsonl"
    fo_jsonl = s4 / "fixed_opponent" / "runs" / "sprint4_fixed_opponent" / "games.jsonl"
    g218_jsonl = s4 / "equal_corpus_gandhi" / "runs" / "sprint4_equal_corpus_gandhi" / "games.jsonl"

    rr_games = load_jsonl(rr_jsonl)
    fo_games = load_jsonl(fo_jsonl)
    g218_games = load_jsonl(g218_jsonl)

    if rr_games:
        boot = compute_round_robin_bootstrap(rr_games, n_boot=args.n_boot)
        out_path = s4 / "round_robin_5x" / "bootstrap_ci.json"
        out_path.write_text(json.dumps(boot, indent=2) + "\n", encoding="utf-8")
        print(f"[sprint4_stats] Wrote {out_path} ({len(rr_games)} games, {args.n_boot} resamples)")

    if rr_games and fo_games:
        causal = compute_causal_2x2(rr_games, fo_games, n_boot=args.n_boot)
        out_path = s4 / "fixed_opponent" / "causal_2x2_decomposition.json"
        out_path.write_text(json.dumps(causal, indent=2) + "\n", encoding="utf-8")
        print(f"[sprint4_stats] Wrote {out_path} ({len(fo_games)} fixed-opponent games)")

    if g218_games:
        # Compare gandhi_218k vs full gandhi (from round_robin_5x trained) vs machiavelli & oscar_wilde
        summary = {"gandhi_218k": defaultdict(list), "gandhi_full_1468k": defaultdict(list)}
        for g in g218_games:
            opp = g["player_b"]["character_id"]
            summary["gandhi_218k"][opp].append(_extract_game_player_stats(g, "A"))
        for g in rr_games:
            if g["regime"] != "cpt_sft_dpo":
                continue
            a, b = g["player_a"]["character_id"], g["player_b"]["character_id"]
            if a == "gandhi" and b in ("machiavelli", "oscar_wilde"):
                summary["gandhi_full_1468k"][b].append(_extract_game_player_stats(g, "A"))
            elif b == "gandhi" and a in ("machiavelli", "oscar_wilde"):
                summary["gandhi_full_1468k"][a].append(_extract_game_player_stats(g, "B"))

        comp: Dict[str, Any] = {}
        for variant, by_opp in summary.items():
            comp[variant] = {}
            all_rows = []
            for opp in ("machiavelli", "oscar_wilde"):
                rows = by_opp.get(opp, [])
                all_rows.extend(rows)
                rds = sum(r["rounds"] for r in rows)
                sp = sum(r["splits"] for r in rows)
                comp[variant][f"vs_{opp}"] = {
                    "games": len(rows),
                    "total_winnings": round(sum(r["winnings"] for r in rows), 2),
                    "avg_winnings": round(sum(r["winnings"] for r in rows) / max(len(rows), 1), 2),
                    "split_rate": round(sp / max(rds, 1), 4),
                    "steals": rds - sp,
                }
            rds = sum(r["rounds"] for r in all_rows)
            sp = sum(r["splits"] for r in all_rows)
            comp[variant]["combined_10_games"] = {
                "games": len(all_rows),
                "total_winnings": round(sum(r["winnings"] for r in all_rows), 2),
                "avg_winnings": round(sum(r["winnings"] for r in all_rows) / max(len(all_rows), 1), 2),
                "split_rate": round(sp / max(rds, 1), 4),
                "steals": rds - sp,
            }
        out_path = s4 / "equal_corpus_gandhi" / "comparison_vs_full_gandhi.json"
        out_path.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        print(f"[sprint4_stats] Wrote {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
