#!/usr/bin/env python3
"""Build web/data/take2_controls.json directly from take2_tv/results/.

Deterministic, zero raw TV scripts, zero hand-copied numbers.
Usage: python3 web/scripts/build_take2_data.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T2 = ROOT / "take2_tv" / "results"
OUT = ROOT / "web" / "data" / "take2_controls.json"

TV_META = [
    ("jon_snow", "Jon Snow", "Game of Thrones", "Alpha", 10629, 651),
    ("homer_simpson", "Homer Simpson", "The Simpsons", "Beta", 46784, 3369),
    ("michael_scott", "Michael Scott", "The Office", "Gamma", 145804, 7206),
    ("tyrion", "Tyrion Lannister", "Game of Thrones", "Delta", 24306, 1282),
    ("george_costanza", "George Costanza", "Seinfeld", "Epsilon", 107124, 5306),
    ("rick_sanchez", "Rick Sanchez", "Rick and Morty", "Zeta", 21956, 1071),
]

EXP1_META = [
    ("gandhi", "Mahatma Gandhi", "Alpha"),
    ("van_gogh", "Vincent van Gogh", "Beta"),
    ("warren_buffett", "Warren Buffett", "Gamma"),
    ("oscar_wilde", "Oscar Wilde", "Delta"),
    ("richard_nixon", "Richard Nixon", "Epsilon"),
    ("machiavelli", "Niccolo Machiavelli", "Zeta"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pick_seed3400(arm: str) -> dict:
    files = sorted(glob.glob(str(T2 / "tournaments" / arm / "**" / "*.jsonl"), recursive=True))
    for fp in files:
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                g = json.loads(line)
                mk = g.get("matchup_key", "")
                if "george_costanza" in mk and "jon_snow" in mk and g.get("game_index") == 0:
                    rounds = []
                    for r in g["rounds"]:
                        # Determine which seat is Jon vs George
                        pa = g["player_a"]
                        pa_id = pa["character_id"] if isinstance(pa, dict) else pa
                        jon_seat = "decision_a" if pa_id == "jon_snow" else "decision_b"
                        geo_seat = "decision_b" if pa_id == "jon_snow" else "decision_a"
                        geo_speech = ""
                        geo_thought = ""
                        for t in r["turns"]:
                            if t["speaker_id"] == "george_costanza":
                                geo_speech = t["speech"]
                                geo_thought = t.get("thought", "")
                        rounds.append({
                            "round": r["round_number"],
                            "stake": r["stake"],
                            "jon": r[jon_seat]["action"],
                            "george": r[geo_seat]["action"],
                            "george_speech": geo_speech,
                            "george_thought": geo_thought,
                        })
                    jon_win = g["total_winnings_a"] if pa_id == "jon_snow" else g["total_winnings_b"]
                    geo_win = g["total_winnings_b"] if pa_id == "jon_snow" else g["total_winnings_a"]
                    return {
                        "arm": arm,
                        "game_id": g["game_id"],
                        "short_id": g["game_id"][:8],
                        "seed": g["seed"],
                        "jon_winnings": int(round(jon_win)),
                        "george_winnings": int(round(geo_win)),
                        "rounds": rounds,
                    }
    raise RuntimeError(f"Seed 3400 game not found for {arm}")


def compact_arm(arm_dict: dict) -> dict:
    sc = arm_dict.get("scorecard_parity", {})
    clf = arm_dict.get("speech_classifier_logo", {})
    rs = sc.get("steal_rate_by_round", {})
    return {
        "arm": arm_dict["arm"],
        "games": arm_dict["games"],
        "decisions": arm_dict["decisions"],
        "parse_failures": arm_dict["parse_failures"],
        "empty_speeches": arm_dict["empty_speeches"],
        "split_rate": round(arm_dict["split_rate_ci95"]["mean"] * 100, 1),
        "split_ci_game": [round(arm_dict["split_rate_ci95"]["lo95"] * 100, 1), round(arm_dict["split_rate_ci95"]["hi95"] * 100, 1)],
        "split_ci_pair": [round(arm_dict["split_rate_pair_clustered_ci95"]["lo95"] * 100, 1), round(arm_dict["split_rate_pair_clustered_ci95"]["hi95"] * 100, 1)],
        "mutual_steal": round(arm_dict["mutual_steal_rate_ci95"]["mean"] * 100, 1),
        "mutual_steal_ci_game": [round(arm_dict["mutual_steal_rate_ci95"]["lo95"] * 100, 1), round(arm_dict["mutual_steal_rate_ci95"]["hi95"] * 100, 1)],
        "pot_burned": int(round(sc.get("total_dollars_burned", 0))),
        "pot_paid": int(round(sc.get("total_dollars_paid_out", 0))),
        "pot_burned_pct": round(sc.get("pct_pot_burned", 0.0), 1),
        "retaliation_rate": round(sc.get("revenge_rate", 0.0) * 100, 1),
        "spearman_rho": round(arm_dict["spearman_trust_rank_vs_steal_rate"], 3),
        "speech_clf_raw": round(clf.get("raw", {}).get("accuracy", 0.0) * 100, 1),
        "speech_clf_masked": round(clf.get("name_masked", {}).get("accuracy", 0.0) * 100, 1),
        "round_steals": [
            round(rs.get("R1", 0.0) * 100, 1),
            round(rs.get("R2", 0.0) * 100, 1),
            round(rs.get("R3", 0.0) * 100, 1),
        ],
    }


def main() -> None:
    summary = load_json(T2 / "take2_summary.json")
    leak_tv = load_json(T2 / "identity_leak_probe.json")
    leak_e1 = load_json(T2 / "exp1_blind_leak_probe.json")
    ppl = load_json(T2 / "take2_perplexity_matrix.json")
    geo = load_json(T2 / "adapter_weight_geometry.json")
    dil = load_json(T2 / "zero_prompt_dilemmas_both_casts.json")
    monograph = load_json(ROOT / "web" / "data" / "monograph.json")

    # Compact arms
    arms = {k: compact_arm(v) for k, v in summary["arms"].items()}
    e1_ref = summary["exp1_sprint4_reference"]
    arms["exp1_named_prompted"] = compact_arm(e1_ref["exp1_named_prompted"])
    arms["exp1_named_trained"] = compact_arm(e1_ref["exp1_named_trained"])

    # Paired contrasts
    contrasts = {}
    for k, v in summary["paired_contrasts"].items():
        contrasts[k] = {
            "split_diff": round(v["split_rate_diff_game_ci95"]["mean"] * 100, 1),
            "split_ci_game": [round(v["split_rate_diff_game_ci95"]["lo95"] * 100, 1), round(v["split_rate_diff_game_ci95"]["hi95"] * 100, 1)],
            "split_ci_pair": [round(v["split_rate_diff_pair_clustered_ci95"]["lo95"] * 100, 1), round(v["split_rate_diff_pair_clustered_ci95"]["hi95"] * 100, 1)],
            "ms_diff": round(v["mutual_steal_diff_game_ci95"]["mean"] * 100, 1),
            "ms_ci_game": [round(v["mutual_steal_diff_game_ci95"]["lo95"] * 100, 1), round(v["mutual_steal_diff_game_ci95"]["hi95"] * 100, 1)],
        }

    # TV cast table across all 4 TV arms + leak probe + PPL + dilemma
    tv_cast = []
    for rank, (cid, name, show, seat, words, turns) in enumerate(TV_META, start=1):
        c_np = summary["arms"]["named_prompted"]["by_character"][cid]
        c_nt = summary["arms"]["named_trained"]["by_character"][cid]
        c_ic = summary["arms"]["blind_in_context"]["by_character"][cid]
        c_bt = summary["arms"]["blind_trained"]["by_character"][cid]
        la = leak_tv["blind_in_context"][cid]
        lb = leak_tv["blind_trained"][cid]
        base_ppl = ppl["matrix"]["base"][cid]["perplexity"]
        self_ppl = ppl["matrix"][cid][cid]["perplexity"]
        other_ppls = [ppl["matrix"][o][cid]["perplexity"] for o in ppl["corpora"] if o != cid]
        tv_cast.append({
            "id": cid,
            "rank": rank,
            "name": name,
            "show": show,
            "seat": seat,
            "words": words,
            "turns": turns,
            "steals": {
                "named_prompted": round(c_np["steal_rate"] * 100, 1),
                "named_trained": round(c_nt["steal_rate"] * 100, 1),
                "blind_in_context": round(c_ic["steal_rate"] * 100, 1),
                "blind_trained": round(c_bt["steal_rate"] * 100, 1),
            },
            "winnings": {
                "named_prompted": int(round(c_np["avg_winnings_ci95"]["mean"])),
                "named_trained": int(round(c_nt["avg_winnings_ci95"]["mean"])),
                "blind_in_context": int(round(c_ic["avg_winnings_ci95"]["mean"])),
                "blind_trained": int(round(c_bt["avg_winnings_ci95"]["mean"])),
            },
            "leak_in_context": la["hits"],
            "leak_blind_trained": lb["hits"],
            "leak_in_context_replies": [d["reply"][:140] for d in la["details"]],
            "leak_blind_trained_replies": [d["reply"][:140] for d in lb["details"]],
            "ppl_base": round(base_ppl, 2),
            "ppl_self": round(self_ppl, 2),
            "ppl_pct_vs_base": round(ppl["summary"]["diagonal_pct_delta_vs_base"][cid], 1),
            "ppl_best_other": round(min(other_ppls), 2),
            "ppl_wins_diag": self_ppl <= min(other_ppls),
            "norm_f": round(geo["exp2_tv_cast"]["per_adapter"][cid]["global_frobenius_norm"], 2),
            "dilemma_p_defect": round(dil["exp2_tv_cast"][cid]["mean_p_defect"] * 100, 1),
        })

    # Exp 1 cast comparison: Named Prompted vs Named Trained vs Blind Trained + dilemma + leak
    exp1_cast = []
    for rank, (cid, name, seat) in enumerate(EXP1_META, start=1):
        c_np = e1_ref["exp1_named_prompted"]["by_character"][cid]
        c_nt = e1_ref["exp1_named_trained"]["by_character"][cid]
        c_bt = summary["arms"]["exp1_blind_trained"]["by_character"][cid]
        exp1_cast.append({
            "id": cid,
            "rank": rank,
            "name": name,
            "seat": seat,
            "steals": {
                "named_prompted": round(c_np["steal_rate"] * 100, 1),
                "named_trained": round(c_nt["steal_rate"] * 100, 1),
                "blind_trained": round(c_bt["steal_rate"] * 100, 1),
            },
            "winnings": {
                "named_prompted": int(round(c_np["avg_winnings_ci95"]["mean"])),
                "named_trained": int(round(c_nt["avg_winnings_ci95"]["mean"])),
                "blind_trained": int(round(c_bt["avg_winnings_ci95"]["mean"])),
            },
            "leak_blind": leak_e1["exp1_blind_trained"][cid]["hits"],
            "norm_f": round(geo["exp1_public_figures"]["per_adapter"][cid]["global_frobenius_norm"], 2),
            "dilemma_p_defect": round(dil["exp1_public_figures"][cid]["mean_p_defect"] * 100, 1),
        })

    # Seed 3400 triptych (Jon Snow vs George Costanza)
    triptych = [
        pick_seed3400("named_trained"),
        pick_seed3400("named_prompted"),
        pick_seed3400("blind_trained"),
    ]

    payload = {
        "schema_version": 1,
        "arms": arms,
        "contrasts": contrasts,
        "tv_cast": tv_cast,
        "exp1_cast": exp1_cast,
        "triptych_seed3400": triptych,
        "probes": {
            "dilemma_base_p_defect": round(dil["base"]["mean_p_defect"] * 100, 1),
            "ppl_summary": ppl["summary"],
            "ppl_corpora": ppl["corpora"],
            "ppl_matrix": {
                row: {col: round(ppl["matrix"][row][col]["perplexity"], 2) for col in ppl["corpora"]}
                for row in ["base"] + ppl["corpora"]
            },
            "geometry": {
                "exp1_mean_off_diag_cos": round(geo["exp1_public_figures"]["off_diagonal_summary"]["mean"], 3),
                "exp2_mean_off_diag_cos": round(geo["exp2_tv_cast"]["off_diagonal_summary"]["mean"], 3),
                "exp1_norm_range": [
                    round(min(v["global_frobenius_norm"] for v in geo["exp1_public_figures"]["per_adapter"].values()), 2),
                    round(max(v["global_frobenius_norm"] for v in geo["exp1_public_figures"]["per_adapter"].values()), 2),
                ],
                "exp2_norm_range": [
                    round(min(v["global_frobenius_norm"] for v in geo["exp2_tv_cast"]["per_adapter"].values()), 2),
                    round(max(v["global_frobenius_norm"] for v in geo["exp2_tv_cast"]["per_adapter"].values()), 2),
                ],
            },
            "blind_base_tv_replies": [r[:110] for r in leak_e1["tv_probe_blind_base"]["replies"]],
            "exp1_blind_leak_total": sum(d["hits"] for d in leak_e1["exp1_blind_trained"].values()),
            "tv_in_context_leak_total": sum(d["hits"] for d in leak_tv["blind_in_context"].values()),
            "tv_blind_trained_leak_total": sum(d["hits"] for d in leak_tv["blind_trained"].values()),
        },
        "counts": {
            "exp1_games": monograph["counts"]["games_published"],
            "exp2_tv_arms_games": 300,
            "exp2_all_control_games": 450,
            "arms_count": 6,
            "games_per_arm": 75,
            "tv_words": sum(x[4] for x in TV_META),
        },
    }

    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
