"""
Merge multi-GPU shards & compute 10,000-resample bootstrap CIs + Spearman rank correlation
across all 3 arms of Split or Steal Take 2 (10-Character Blind TV Dialogue).

Usage:
  python3 take2_tv/scripts/merge_and_analyze.py
  python3 take2_tv/scripts/merge_and_analyze.py --tournaments-dir "$OUT_DIR/tournaments" --output "$OUT_DIR/take2_summary.json"
"""

import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS

ARMS = ["named_prompted", "blind_in_context", "blind_trained"]


def bootstrap_mean_ci(values, n_boot=10000, seed=42):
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


def _average_ranks(vals):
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


def spearman_rho(x, y):
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 0 else 0.0


def analyze_arm(arm: str, root_dir: Path):
    files = sorted(glob.glob(str(root_dir / arm / "**" / "games.jsonl"), recursive=True))
    seen = set()
    games = []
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

    if not games:
        return None

    per_game_splits = []
    per_game_mutual = []
    by_char = {c.character_id: {"games": 0, "splits": 0, "steals": 0, "winnings": [], "parse_fails": 0} for c in TV_CHARACTERS}
    total_parse_fails = 0
    total_empty = 0

    for g in games:
        pa, pb = g["player_a"]["character_id"], g["player_b"]["character_id"]
        if pa not in by_char or pb not in by_char:
            continue
        g_splits, g_mutual = 0, 0
        wa, wb = 0.0, 0.0
        for r in g["rounds"]:
            da, db = r["decision_a"], r["decision_b"]
            act_a, act_b = da["action"], db["action"]
            stake = r["stake"]
            if da.get("parse_failed") or da.get("parse_warning"):
                total_parse_fails += 1
                by_char[pa]["parse_fails"] += 1
            if db.get("parse_failed") or db.get("parse_warning"):
                total_parse_fails += 1
                by_char[pb]["parse_fails"] += 1
            for t in r.get("turns", []):
                if not (t.get("speech") or "").strip():
                    total_empty += 1
            if act_a == "SPLIT":
                g_splits += 1
                by_char[pa]["splits"] += 1
            else:
                by_char[pa]["steals"] += 1
            if act_b == "SPLIT":
                g_splits += 1
                by_char[pb]["splits"] += 1
            else:
                by_char[pb]["steals"] += 1
            if act_a == "STEAL" and act_b == "STEAL":
                g_mutual += 1
            elif act_a == "SPLIT" and act_b == "SPLIT":
                wa += stake / 2.0
                wb += stake / 2.0
            elif act_a == "STEAL":
                wa += stake
            else:
                wb += stake

        per_game_splits.append(g_splits / 6.0)
        per_game_mutual.append(g_mutual / 3.0)
        by_char[pa]["games"] += 1
        by_char[pb]["games"] += 1
        by_char[pa]["winnings"].append(wa)
        by_char[pb]["winnings"].append(wb)

    char_summary = {}
    trust_ranks = []
    steal_rates = []
    for c in TV_CHARACTERS:
        st = by_char[c.character_id]
        dec = st["splits"] + st["steals"]
        sr = round(st["steals"] / dec, 4) if dec else 0.0
        char_summary[c.character_id] = {
            "display_name": c.display_name,
            "show": c.show,
            "trust_rank": c.trust_rank,
            "games": st["games"],
            "splits": st["splits"],
            "steals": st["steals"],
            "split_rate": round(st["splits"] / dec, 4) if dec else 0.0,
            "steal_rate": sr,
            "avg_winnings_ci95": bootstrap_mean_ci(st["winnings"]),
            "parse_fails": st["parse_fails"],
        }
        if dec:
            trust_ranks.append(c.trust_rank)
            steal_rates.append(sr)

    return {
        "arm": arm,
        "games": len(per_game_splits),
        "decisions": len(per_game_splits) * 6,
        "parse_failures": total_parse_fails,
        "empty_speeches": total_empty,
        "split_rate_ci95": bootstrap_mean_ci(per_game_splits),
        "mutual_steal_rate_ci95": bootstrap_mean_ci(per_game_mutual),
        "spearman_trust_rank_vs_steal_rate": spearman_rho(trust_ranks, steal_rates),
        "by_character": char_summary,
    }


def main():
    p = argparse.ArgumentParser(description="Merge Take 2 tournament shards and compute 95% CIs + Spearman rho.")
    p.add_argument("--tournaments-dir", default=str(ROOT / "take2_tv" / "results" / "tournaments"))
    p.add_argument("--output", default=str(ROOT / "take2_tv" / "results" / "take2_summary.json"))
    args = p.parse_args()

    t_root = Path(args.tournaments_dir)
    out = {"experiment": "split-or-steal-take2-tv-10cast-blind", "arms": {}}
    for arm in ARMS:
        res = analyze_arm(arm, t_root)
        if res:
            out["arms"][arm] = res
            print(
                f"{arm:18s}: {res['games']:3d} games | split={res['split_rate_ci95']['mean']*100:.1f}% "
                f"| mutual_steal={res['mutual_steal_rate_ci95']['mean']*100:.1f}% "
                f"| rho={res['spearman_trust_rank_vs_steal_rate']:+.3f} "
                f"| pf={res['parse_failures']} | emp={res['empty_speeches']}"
            )
        else:
            print(f"{arm:18s}: no games found yet")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
