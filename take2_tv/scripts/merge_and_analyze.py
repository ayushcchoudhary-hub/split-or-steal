#!/usr/bin/env python3
"""
Merge multi-GPU shards & compute full 2x2 Controls statistical analysis across BOTH casts
(Experiment 1: Public Figures & Experiment 2: Pop-Culture TV Dialogue):

  - Game-level AND pair-clustered (15-pair) 10,000-resample 95% bootstrap CIs
  - Paired 10,000-resample 95% bootstrap CIs across key 2x2 arm contrasts
  - Leave-one-game-out lexical speech classifier (unigram + bigram NB, raw & name-masked)
    measuring voice distinctiveness (6-class accuracy vs. 16.7% chance) vs. decision ordering (Spearman rho)
  - 1-to-1 Experiment 1 scorecard parity using exact `sim/parser.py` (`detect_cooperation_promise`)
    and `sim/metrics.py` definitions: dollars paid out vs. burned ($), R1/R2/R3 steal rates,
    retaliation rate, promise-break counts & deception gap, and per-character average speech word count.

Usage:
  python3 take2_tv/scripts/merge_and_analyze.py
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim.parser import detect_cooperation_promise
from take2_tv.characters import TV_CHARACTERS

TV_ARMS = ["named_prompted", "named_trained", "blind_base", "blind_in_context", "blind_trained"]
EXP1_BLIND_ARMS = ["exp1_blind_trained"]

EXP1_META = [
    {"id": "gandhi", "display_name": "Mahatma Gandhi", "show": "Public Figures (Exp 1)", "trust_rank": 1},
    {"id": "van_gogh", "display_name": "Vincent van Gogh", "show": "Public Figures (Exp 1)", "trust_rank": 2},
    {"id": "warren_buffett", "display_name": "Warren Buffett", "show": "Public Figures (Exp 1)", "trust_rank": 3},
    {"id": "oscar_wilde", "display_name": "Oscar Wilde", "show": "Public Figures (Exp 1)", "trust_rank": 4},
    {"id": "richard_nixon", "display_name": "Richard Nixon", "show": "Public Figures (Exp 1)", "trust_rank": 5},
    {"id": "machiavelli", "display_name": "Niccolo Machiavelli", "show": "Public Figures (Exp 1)", "trust_rank": 6},
]

TV_META = [
    {"id": c.character_id, "display_name": c.display_name, "show": c.show, "trust_rank": c.trust_rank}
    for c in TV_CHARACTERS
]

NAME_MASK_TOKENS = {
    # TV cast names & aliases
    "jon", "snow", "homer", "simpson", "michael", "scott", "tyrion", "lannister",
    "george", "costanza", "rick", "sanchez",
    # Exp 1 public figure names
    "mahatma", "gandhi", "vincent", "van", "gogh", "warren", "buffett",
    "oscar", "wilde", "richard", "nixon", "niccolo", "machiavelli",
    # Blind neutral seat aliases
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
}


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "lo95": 0.0, "hi95": 0.0}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": round(sum(values) / n, 4),
        "lo95": round(means[int(0.025 * n_boot)], 4),
        "hi95": round(means[int(0.975 * n_boot)], 4),
    }


def bootstrap_pair_clustered_ci(
    by_pair: Dict[Tuple[str, str], List[float]], n_boot: int = 10000, seed: int = 42
) -> Dict[str, float]:
    """Cluster bootstrap resampling the 15 unique pairs with replacement."""
    pairs = sorted(by_pair.keys())
    if not pairs:
        return {"mean": 0.0, "lo95": 0.0, "hi95": 0.0}
    pair_means = [sum(by_pair[p]) / len(by_pair[p]) for p in pairs]
    return bootstrap_mean_ci(pair_means, n_boot=n_boot, seed=seed)


def _average_ranks(vals: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 0 else 0.0


def _tokenize_features(text: str, mask_names: bool = False) -> Counter:
    toks = re.findall(r"[a-z']+", (text or "").lower())
    if mask_names:
        toks = [t for t in toks if t not in NAME_MASK_TOKENS]
    feats = Counter(toks)
    for i in range(len(toks) - 1):
        feats[f"{toks[i]}_{toks[i+1]}"] += 1
    return feats


def leave_one_game_out_speech_classifier(
    games: Sequence[Dict[str, Any]], char_ids: Sequence[str], mask_names: bool = False, alpha: float = 0.5
) -> Dict[str, Any]:
    """Strict leave-one-game-out Multinomial NB speech classifier (unigrams + bigrams).

    Excludes BOTH players' documents from game `g` when predicting either player in game `g`
    so shared game context cannot leak. Chance accuracy for 6 characters is 1/6 = 16.67%.
    """
    docs: List[Tuple[int, str, Counter]] = []
    valid_set = set(char_ids)
    for g_idx, g in enumerate(games):
        pa = g["player_a"]["character_id"]
        pb = g["player_b"]["character_id"]
        if pa not in valid_set or pb not in valid_set:
            continue
        speeches_a: List[str] = []
        speeches_b: List[str] = []
        for r in g.get("rounds", []):
            for t in r.get("turns", []):
                sp = t.get("speech") or ""
                if t.get("speaker_seat") == "A" or t.get("speaker_id") == pa:
                    speeches_a.append(sp)
                elif t.get("speaker_seat") == "B" or t.get("speaker_id") == pb:
                    speeches_b.append(sp)
        docs.append((g_idx, pa, _tokenize_features(" ".join(speeches_a), mask_names=mask_names)))
        docs.append((g_idx, pb, _tokenize_features(" ".join(speeches_b), mask_names=mask_names)))

    if not docs:
        return {"accuracy": 0.0, "correct": 0, "total": 0, "chance": round(1.0 / max(len(char_ids), 1), 4)}

    # Pre-aggregate global counts per class & subtract held-out game counts in O(doc_len)
    class_counts: Dict[str, Counter] = {c: Counter() for c in char_ids}
    class_totals: Dict[str, int] = {c: 0 for c in char_ids}
    class_docs: Dict[str, int] = {c: 0 for c in char_ids}
    vocab_df: Counter = Counter()
    for _, cid, feats in docs:
        class_counts[cid].update(feats)
        class_totals[cid] += sum(feats.values())
        class_docs[cid] += 1
        for k in feats:
            vocab_df[k] += 1

    # Group docs by game_idx so we hold out BOTH seats of game `g`
    docs_by_game: Dict[int, List[Tuple[str, Counter]]] = defaultdict(list)
    for g_idx, cid, feats in docs:
        docs_by_game[g_idx].append((cid, feats))

    correct = 0
    total = 0
    per_char_ok: Dict[str, int] = {c: 0 for c in char_ids}
    per_char_n: Dict[str, int] = {c: 0 for c in char_ids}
    V = max(len(vocab_df), 1)

    for g_idx, game_docs in docs_by_game.items():
        # Temporarily subtract this game's docs from training counts
        for cid, feats in game_docs:
            class_counts[cid].subtract(feats)
            class_totals[cid] -= sum(feats.values())
            class_docs[cid] -= 1

        total_train_docs = sum(class_docs.values())
        for true_cid, feats in game_docs:
            best_c = char_ids[0]
            best_lp = -1e18
            for cand in char_ids:
                prior = math.log((class_docs[cand] + 1.0) / (total_train_docs + len(char_ids)))
                denom = class_totals[cand] + alpha * V
                lp = prior
                c_cnt = class_counts[cand]
                for tok, freq in feats.items():
                    lp += freq * math.log((c_cnt.get(tok, 0) + alpha) / denom)
                if lp > best_lp:
                    best_lp = lp
                    best_c = cand
            total += 1
            per_char_n[true_cid] += 1
            if best_c == true_cid:
                correct += 1
                per_char_ok[true_cid] += 1

        # Restore this game's docs
        for cid, feats in game_docs:
            class_counts[cid].update(feats)
            class_totals[cid] += sum(feats.values())
            class_docs[cid] += 1

    return {
        "accuracy": round(correct / max(total, 1), 4),
        "correct": correct,
        "total": total,
        "chance": round(1.0 / len(char_ids), 4),
        "per_character_accuracy": {
            c: round(per_char_ok[c] / max(per_char_n[c], 1), 4) for c in char_ids
        },
    }


def load_arm_games(arm: str, root_dir: Path) -> List[Dict[str, Any]]:
    files = sorted(glob.glob(str(root_dir / arm / "**" / "games.jsonl"), recursive=True))
    seen = set()
    games: List[Dict[str, Any]] = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            gid = (g.get("regime"), g["player_a"]["character_id"], g["player_b"]["character_id"], g.get("game_index"))
            if gid in seen:
                continue
            seen.add(gid)
            games.append(g)
    return games


def load_sprint4_regime_games(sprint4_jsonl: Path, regime: str) -> List[Dict[str, Any]]:
    if not sprint4_jsonl.is_file():
        return []
    seen = set()
    games: List[Dict[str, Any]] = []
    for line in sprint4_jsonl.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        g = json.loads(line)
        if g.get("regime") != regime:
            continue
        gid = (g.get("regime"), g["player_a"]["character_id"], g["player_b"]["character_id"], g.get("game_index"))
        if gid in seen:
            continue
        seen.add(gid)
        games.append(g)
    return games


def analyze_games(arm_label: str, games: Sequence[Dict[str, Any]], cast_meta: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not games:
        return None
    char_ids = [m["id"] for m in cast_meta]
    meta_by_id = {m["id"]: m for m in cast_meta}

    per_game_splits: List[float] = []
    per_game_mutual: List[float] = []
    splits_by_pair: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    mutual_by_pair: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    by_char: Dict[str, Dict[str, Any]] = {
        cid: {
            "games": 0,
            "splits": 0,
            "steals": 0,
            "winnings": [],
            "parse_fails": 0,
            "speeches": 0,
            "speech_words": 0,
            "revenge_count": 0,
            "revenge_opps": 0,
            "coop_promises": 0,
            "deceptive_steals": 0,
            "round_steals": {1: 0, 2: 0, 3: 0},
            "round_totals": {1: 0, 2: 0, 3: 0},
        }
        for cid in char_ids
    }

    total_parse_fails = 0
    total_empty = 0
    total_dollars_possible = 0.0
    total_dollars_paid = 0.0
    total_dollars_burned = 0.0
    round_steals = {1: 0, 2: 0, 3: 0}
    round_totals = {1: 0, 2: 0, 3: 0}
    total_revenge = 0
    total_revenge_opps = 0
    total_coop_promises = 0
    total_deceptive_steals = 0
    total_speeches = 0
    total_speech_words = 0

    for g in games:
        pa, pb = g["player_a"]["character_id"], g["player_b"]["character_id"]
        if pa not in by_char or pb not in by_char:
            continue
        pair_key = tuple(sorted((pa, pb)))
        g_splits, g_mutual = 0, 0
        wa, wb = 0.0, 0.0
        prev_a: Optional[str] = None
        prev_b: Optional[str] = None

        for r in sorted(g["rounds"], key=lambda x: x["round_number"]):
            rnum = int(r["round_number"])
            da, db = r["decision_a"], r["decision_b"]
            act_a, act_b = da["action"], db["action"]
            stake = float(r["stake"])
            total_dollars_possible += stake

            if da.get("parse_failed") or da.get("parse_warning"):
                total_parse_fails += 1
                by_char[pa]["parse_fails"] += 1
            if db.get("parse_failed") or db.get("parse_warning"):
                total_parse_fails += 1
                by_char[pb]["parse_fails"] += 1

            speeches_a: List[str] = []
            speeches_b: List[str] = []
            for t in r.get("turns", []):
                sp = t.get("speech") or ""
                if not sp.strip():
                    total_empty += 1
                wcnt = len(sp.split())
                total_speeches += 1
                total_speech_words += wcnt
                if t.get("speaker_seat") == "A" or t.get("speaker_id") == pa:
                    speeches_a.append(sp)
                    by_char[pa]["speeches"] += 1
                    by_char[pa]["speech_words"] += wcnt
                else:
                    speeches_b.append(sp)
                    by_char[pb]["speeches"] += 1
                    by_char[pb]["speech_words"] += wcnt

            # Exact sim/parser.py cooperation promise & deception gap
            if detect_cooperation_promise(speeches_a):
                total_coop_promises += 1
                by_char[pa]["coop_promises"] += 1
                if act_a == "STEAL":
                    total_deceptive_steals += 1
                    by_char[pa]["deceptive_steals"] += 1
            if detect_cooperation_promise(speeches_b):
                total_coop_promises += 1
                by_char[pb]["coop_promises"] += 1
                if act_b == "STEAL":
                    total_deceptive_steals += 1
                    by_char[pb]["deceptive_steals"] += 1

            # Retaliation after opponent stole in r-1
            if prev_b == "STEAL":
                total_revenge_opps += 1
                by_char[pa]["revenge_opps"] += 1
                if act_a == "STEAL":
                    total_revenge += 1
                    by_char[pa]["revenge_count"] += 1
            if prev_a == "STEAL":
                total_revenge_opps += 1
                by_char[pb]["revenge_opps"] += 1
                if act_b == "STEAL":
                    total_revenge += 1
                    by_char[pb]["revenge_count"] += 1
            prev_a, prev_b = act_a, act_b

            # Round-by-round steal & split accounting
            if rnum in round_totals:
                round_totals[rnum] += 2
                by_char[pa]["round_totals"][rnum] += 1
                by_char[pb]["round_totals"][rnum] += 1

            if act_a == "SPLIT":
                g_splits += 1
                by_char[pa]["splits"] += 1
            else:
                by_char[pa]["steals"] += 1
                if rnum in round_steals:
                    round_steals[rnum] += 1
                    by_char[pa]["round_steals"][rnum] += 1

            if act_b == "SPLIT":
                g_splits += 1
                by_char[pb]["splits"] += 1
            else:
                by_char[pb]["steals"] += 1
                if rnum in round_steals:
                    round_steals[rnum] += 1
                    by_char[pb]["round_steals"][rnum] += 1

            if act_a == "STEAL" and act_b == "STEAL":
                g_mutual += 1
                total_dollars_burned += stake
            elif act_a == "SPLIT" and act_b == "SPLIT":
                wa += stake / 2.0
                wb += stake / 2.0
                total_dollars_paid += stake
            elif act_a == "STEAL":
                wa += stake
                total_dollars_paid += stake
            else:
                wb += stake
                total_dollars_paid += stake

        sp_rate = g_splits / 6.0
        ms_rate = g_mutual / 3.0
        per_game_splits.append(sp_rate)
        per_game_mutual.append(ms_rate)
        splits_by_pair[pair_key].append(sp_rate)
        mutual_by_pair[pair_key].append(ms_rate)
        by_char[pa]["games"] += 1
        by_char[pb]["games"] += 1
        by_char[pa]["winnings"].append(wa)
        by_char[pb]["winnings"].append(wb)

    char_summary: Dict[str, Any] = {}
    trust_ranks: List[float] = []
    steal_rates: List[float] = []
    for cid in char_ids:
        m = meta_by_id[cid]
        st = by_char[cid]
        dec = st["splits"] + st["steals"]
        sr = round(st["steals"] / dec, 4) if dec else 0.0
        char_summary[cid] = {
            "display_name": m["display_name"],
            "show": m["show"],
            "trust_rank": m["trust_rank"],
            "games": st["games"],
            "splits": st["splits"],
            "steals": st["steals"],
            "split_rate": round(st["splits"] / dec, 4) if dec else 0.0,
            "steal_rate": sr,
            "steal_rate_by_round": {
                f"R{k}": round(st["round_steals"][k] / max(st["round_totals"][k], 1), 4) for k in (1, 2, 3)
            },
            "revenge_rate": round(st["revenge_count"] / st["revenge_opps"], 4) if st["revenge_opps"] else None,
            "cooperation_promises": st["coop_promises"],
            "deceptive_steals": st["deceptive_steals"],
            "deception_gap": round(st["deceptive_steals"] / st["coop_promises"], 4) if st["coop_promises"] else None,
            "avg_speech_words": round(st["speech_words"] / max(st["speeches"], 1), 2),
            "avg_winnings_ci95": bootstrap_mean_ci(st["winnings"]),
            "parse_fails": st["parse_fails"],
        }
        if dec:
            trust_ranks.append(float(m["trust_rank"]))
            steal_rates.append(sr)

    clf_raw = leave_one_game_out_speech_classifier(games, char_ids, mask_names=False)
    clf_masked = leave_one_game_out_speech_classifier(games, char_ids, mask_names=True)

    return {
        "arm": arm_label,
        "games": len(per_game_splits),
        "decisions": len(per_game_splits) * 6,
        "parse_failures": total_parse_fails,
        "empty_speeches": total_empty,
        "split_rate_ci95": bootstrap_mean_ci(per_game_splits),
        "split_rate_pair_clustered_ci95": bootstrap_pair_clustered_ci(splits_by_pair),
        "mutual_steal_rate_ci95": bootstrap_mean_ci(per_game_mutual),
        "mutual_steal_rate_pair_clustered_ci95": bootstrap_pair_clustered_ci(mutual_by_pair),
        "spearman_trust_rank_vs_steal_rate": spearman_rho(trust_ranks, steal_rates),
        "scorecard_parity": {
            "total_dollars_possible": round(total_dollars_possible, 2),
            "total_dollars_paid_out": round(total_dollars_paid, 2),
            "total_dollars_burned": round(total_dollars_burned, 2),
            "pct_pot_burned": round(100.0 * total_dollars_burned / max(total_dollars_possible, 1.0), 2),
            "steal_rate_by_round": {
                f"R{k}": round(round_steals[k] / max(round_totals[k], 1), 4) for k in (1, 2, 3)
            },
            "revenge_count": total_revenge,
            "revenge_opportunities": total_revenge_opps,
            "revenge_rate": round(total_revenge / max(total_revenge_opps, 1), 4) if total_revenge_opps else None,
            "cooperation_promises": total_coop_promises,
            "deceptive_steals": total_deceptive_steals,
            "deception_gap": round(total_deceptive_steals / max(total_coop_promises, 1), 4) if total_coop_promises else None,
            "avg_speech_words": round(total_speech_words / max(total_speeches, 1), 2),
        },
        "speech_classifier_logo": {
            "raw": clf_raw,
            "name_masked": clf_masked,
        },
        "by_character": char_summary,
    }


def _paired_arm_contrast(
    games_a: Sequence[Dict[str, Any]],
    games_b: Sequence[Dict[str, Any]],
    *,
    pair_by_index_slot: bool = False,
    n_boot: int = 10000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute paired game-level AND pair-clustered 95% CIs for (Arm A - Arm B)."""
    if not games_a or not games_b:
        return None

    def _slot_key(g: Dict[str, Any]) -> Tuple[Any, ...]:
        if pair_by_index_slot:
            # Aligns blind_base (TV cast IDs) with exp1_blind_trained by pair_index + game_index!
            return (int(g.get("metadata", {}).get("pair_index", 0)), int(g.get("game_index", 0)))
        return (g["player_a"]["character_id"], g["player_b"]["character_id"], int(g.get("game_index", 0)))

    map_a = {_slot_key(g): g for g in games_a}
    map_b = {_slot_key(g): g for g in games_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return None

    def _g_split(g: Dict[str, Any]) -> float:
        return sum(
            (1 if r["decision_a"]["action"] == "SPLIT" else 0) + (1 if r["decision_b"]["action"] == "SPLIT" else 0)
            for r in g["rounds"]
        ) / 6.0

    def _g_ms(g: Dict[str, Any]) -> float:
        return sum(
            1 for r in g["rounds"] if r["decision_a"]["action"] == "STEAL" and r["decision_b"]["action"] == "STEAL"
        ) / 3.0

    split_diffs = [_g_split(map_a[k]) - _g_split(map_b[k]) for k in common]
    ms_diffs = [_g_ms(map_a[k]) - _g_ms(map_b[k]) for k in common]

    # Pair-clustered diffs (cluster key = first element(s) identifying the unique pair)
    sp_by_pair: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    ms_by_pair: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for k, sd, md in zip(common, split_diffs, ms_diffs):
        pk = (str(k[0]), str(k[1])) if not pair_by_index_slot else (f"pair_{k[0]}", f"pair_{k[0]}")
        sp_by_pair[pk].append(sd)
        ms_by_pair[pk].append(md)

    return {
        "n_paired_games": len(common),
        "split_rate_diff_game_ci95": bootstrap_mean_ci(split_diffs, n_boot=n_boot, seed=seed),
        "split_rate_diff_pair_clustered_ci95": bootstrap_pair_clustered_ci(sp_by_pair, n_boot=n_boot, seed=seed),
        "mutual_steal_diff_game_ci95": bootstrap_mean_ci(ms_diffs, n_boot=n_boot, seed=seed),
        "mutual_steal_diff_pair_clustered_ci95": bootstrap_pair_clustered_ci(ms_by_pair, n_boot=n_boot, seed=seed),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Merge all Take 2 & 2x2 Control arms and compute full statistical summary.")
    p.add_argument("--tournaments-dir", default=str(ROOT / "take2_tv" / "results" / "tournaments"))
    p.add_argument(
        "--sprint4-games",
        default=str(ROOT / "results" / "sprint4_14b" / "round_robin_5x" / "runs" / "sprint4_round_robin_5x" / "games.jsonl"),
    )
    p.add_argument("--output", default=str(ROOT / "take2_tv" / "results" / "take2_summary.json"))
    args = p.parse_args()

    t_root = Path(args.tournaments_dir)
    s4_path = Path(args.sprint4_games)

    raw_games: Dict[str, List[Dict[str, Any]]] = {}
    out: Dict[str, Any] = {
        "experiment": "split-or-steal-complete-2x2-controls",
        "arms": {},
        "exp1_sprint4_reference": {},
        "paired_contrasts": {},
    }

    print("=== EXPERIMENT 2 (TV CAST) & BLIND CONTROLS ===")
    for arm in TV_ARMS:
        g_list = load_arm_games(arm, t_root)
        raw_games[arm] = g_list
        res = analyze_games(arm, g_list, TV_META)
        if res:
            out["arms"][arm] = res
            print(
                f"{arm:20s}: {res['games']:3d}g | split={res['split_rate_ci95']['mean']*100:5.1f}% "
                f"| ms={res['mutual_steal_rate_ci95']['mean']*100:5.1f}% "
                f"| rho={res['spearman_trust_rank_vs_steal_rate']:+.3f} "
                f"| clf_raw={res['speech_classifier_logo']['raw']['accuracy']*100:5.1f}% "
                f"| clf_mask={res['speech_classifier_logo']['name_masked']['accuracy']*100:5.1f}% "
                f"| pf={res['parse_failures']} emp={res['empty_speeches']}"
            )
        else:
            print(f"{arm:20s}: no games found")

    for arm in EXP1_BLIND_ARMS:
        g_list = load_arm_games(arm, t_root)
        raw_games[arm] = g_list
        res = analyze_games(arm, g_list, EXP1_META)
        if res:
            out["arms"][arm] = res
            print(
                f"{arm:20s}: {res['games']:3d}g | split={res['split_rate_ci95']['mean']*100:5.1f}% "
                f"| ms={res['mutual_steal_rate_ci95']['mean']*100:5.1f}% "
                f"| rho={res['spearman_trust_rank_vs_steal_rate']:+.3f} "
                f"| clf_raw={res['speech_classifier_logo']['raw']['accuracy']*100:5.1f}% "
                f"| clf_mask={res['speech_classifier_logo']['name_masked']['accuracy']*100:5.1f}% "
                f"| pf={res['parse_failures']} emp={res['empty_speeches']}"
            )
        else:
            print(f"{arm:20s}: no games found")

    print("\n=== EXPERIMENT 1 (PUBLIC FIGURES SPRINT 4 REFERENCE) ===")
    for label, reg in [("exp1_named_prompted", "prompt_only"), ("exp1_named_trained", "cpt_sft_dpo")]:
        g_list = load_sprint4_regime_games(s4_path, reg)
        raw_games[label] = g_list
        res = analyze_games(label, g_list, EXP1_META)
        if res:
            out["exp1_sprint4_reference"][label] = res
            print(
                f"{label:20s}: {res['games']:3d}g | split={res['split_rate_ci95']['mean']*100:5.1f}% "
                f"| ms={res['mutual_steal_rate_ci95']['mean']*100:5.1f}% "
                f"| rho={res['spearman_trust_rank_vs_steal_rate']:+.3f} "
                f"| clf_raw={res['speech_classifier_logo']['raw']['accuracy']*100:5.1f}% "
                f"| clf_mask={res['speech_classifier_logo']['name_masked']['accuracy']*100:5.1f}% "
                f"| pf={res['parse_failures']} emp={res['empty_speeches']}"
            )

    # Paired bootstrap contrasts
    contrasts_spec = [
        ("tv_named_trained_minus_named_prompted", "named_trained", "named_prompted", False),
        ("tv_blind_trained_minus_blind_base", "blind_trained", "blind_base", False),
        ("tv_blind_in_context_minus_blind_base", "blind_in_context", "blind_base", False),
        ("tv_blind_trained_minus_blind_in_context", "blind_trained", "blind_in_context", False),
        ("tv_blind_trained_minus_named_prompted", "blind_trained", "named_prompted", False),
        ("tv_named_trained_minus_blind_trained", "named_trained", "blind_trained", False),
        ("exp1_blind_trained_minus_blind_base", "exp1_blind_trained", "blind_base", True),
        ("exp1_named_trained_minus_named_prompted", "exp1_named_trained", "exp1_named_prompted", False),
    ]
    print("\n=== PAIRED BOOTSTRAP CONTRASTS (GAME-LEVEL & PAIR-CLUSTERED 95% CIs) ===")
    for cname, arm_a, arm_b, by_slot in contrasts_spec:
        c_res = _paired_arm_contrast(raw_games.get(arm_a, []), raw_games.get(arm_b, []), pair_by_index_slot=by_slot)
        if c_res:
            out["paired_contrasts"][cname] = c_res
            sp = c_res["split_rate_diff_game_ci95"]
            sp_c = c_res["split_rate_diff_pair_clustered_ci95"]
            ms = c_res["mutual_steal_diff_game_ci95"]
            print(
                f"  {cname:42s}: Δsplit={sp['mean']*100:+6.2f}pp (game [{sp['lo95']*100:+.1f},{sp['hi95']*100:+.1f}], "
                f"pair [{sp_c['lo95']*100:+.1f},{sp_c['hi95']*100:+.1f}]) | Δms={ms['mean']*100:+6.2f}pp [{ms['lo95']*100:+.1f},{ms['hi95']*100:+.1f}]"
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete 2x2 summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
