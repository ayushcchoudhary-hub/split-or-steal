#!/usr/bin/env python3
"""Build verified monograph JSON + lazy game files for the Split or Steal web essay.

Requires Python >= 3.10. Loads sim/models.py and sim/parser.py directly so it does
not import sim/__init__.py (which depends on requests).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
WEB_DATA_DIR = ROOT / "web" / "data"
GAMES_OUT_DIR = WEB_DATA_DIR / "games"

GAMES_JSONL = (
    RESULTS_DIR
    / "sprint3_tournament_14b"
    / "runs"
    / "sprint3_6cast_qwen14b_round_robin"
    / "games.jsonl"
)
TOURNAMENT_METRICS_JSON = RESULTS_DIR / "sprint3_tournament_14b" / "tournament_metrics.json"
PAIRWISE_MATRIX_JSON = RESULTS_DIR / "sprint3_tournament_14b" / "pairwise_matrix.json"
S2A_VERIF_JSON = RESULTS_DIR / "sprint2a_primary_dpo" / "verification" / "verification_report.json"
S2A_ARENA_JSON = RESULTS_DIR / "sprint2a_unprompted_arena" / "tournament_metrics.json"
S2B_SUMMARY_JSON = RESULTS_DIR / "sprint2b_6cast_qwen14b" / "summary.json"
PROMISE_LABELS_JSON = WEB_DATA_DIR / "promise_labels.json"

CHARACTER_ORDER = [
    "oscar_wilde",
    "richard_nixon",
    "gandhi",
    "warren_buffett",
    "van_gogh",
    "machiavelli",
]

CHARACTER_META = {
    "machiavelli": {
        "id": "machiavelli",
        "name": "Niccolò Machiavelli",
        "short": "Machiavelli",
        "corpus_words": 480384,
        "corpus_desc": "The Prince, Discourses on Livy, History of Florence, Art of War",
    },
    "gandhi": {
        "id": "gandhi",
        "name": "Mahatma Gandhi",
        "short": "Gandhi",
        "corpus_words": 1467599,
        "corpus_desc": "Hind Swaraj, My Experiments with Truth, Satyagraha in South Africa, collected speeches",
    },
    "richard_nixon": {
        "id": "richard_nixon",
        "name": "Richard Nixon",
        "short": "Nixon",
        "corpus_words": 1409451,
        "corpus_desc": "1972 Public Papers & 1974 House Judiciary impeachment transcripts",
    },
    "oscar_wilde": {
        "id": "oscar_wilde",
        "name": "Oscar Wilde",
        "short": "Wilde",
        "corpus_words": 330973,
        "corpus_desc": "Dorian Gray, De Profundis, Intentions, plays, and essays",
    },
    "warren_buffett": {
        "id": "warren_buffett",
        "name": "Warren Buffett",
        "short": "Buffett",
        "corpus_words": 217913,
        "corpus_desc": "21 Berkshire Hathaway annual shareholder letters (1977–1997)",
    },
    "van_gogh": {
        "id": "van_gogh",
        "name": "Vincent van Gogh",
        "short": "Van Gogh",
        "corpus_words": 545602,
        "corpus_desc": "Letters to Theo (1912 & 1927 editions)",
    },
}

PPL_ORDER = [
    "machiavelli",
    "richard_nixon",
    "oscar_wilde",
    "warren_buffett",
    "van_gogh",
    "gandhi",
]

STRAY_XML_RE = re.compile(r"</?(?:think|thought|speech|speak|decision)>", re.IGNORECASE)


def load_sim_parser():
    sim_pkg = types.ModuleType("sim")
    sim_pkg.__path__ = [str(ROOT / "sim")]
    sys.modules["sim"] = sim_pkg

    for mod_name in ("models", "parser"):
        spec = importlib.util.spec_from_file_location(
            f"sim.{mod_name}", ROOT / "sim" / f"{mod_name}.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"sim.{mod_name}"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["sim.parser"]


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = STRAY_XML_RE.sub("", text).strip()
    # Deduplicate exact-duplicate double paragraphs produced by legacy parser extraction
    parts = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if len(parts) == 2 and parts[0] == parts[1]:
        return parts[0]
    return cleaned


def round_payouts(stake: int, act_a: str, act_b: str) -> tuple[int, int]:
    if act_a == "SPLIT" and act_b == "SPLIT":
        return stake // 2, stake // 2
    if act_a == "STEAL" and act_b == "SPLIT":
        return stake, 0
    if act_a == "SPLIT" and act_b == "STEAL":
        return 0, stake
    return 0, 0


def pair_key(a: str, b: str) -> str:
    return "__".join(sorted([a, b]))


def main() -> None:
    parser_mod = load_sim_parser()
    detect_promise = parser_mod.detect_cooperation_promise

    raw_games = [json.loads(line) for line in GAMES_JSONL.read_text().splitlines() if line.strip()]
    tm = json.loads(TOURNAMENT_METRICS_JSON.read_text())
    s2a_verif = json.loads(S2A_VERIF_JSON.read_text())
    s2a_arena = json.loads(S2A_ARENA_JSON.read_text())
    s2b_summary = json.loads(S2B_SUMMARY_JSON.read_text())
    promise_labels_doc = json.loads(PROMISE_LABELS_JSON.read_text())

    # ── 1. Verify core tournament invariants ─────────────────────────────────
    assert len(raw_games) == 60, f"Expected 60 games, got {len(raw_games)}"
    by_regime_counts = Counter(g["regime"] for g in raw_games)
    assert by_regime_counts["prompt_only"] == 30
    assert by_regime_counts["cpt_sft_dpo"] == 30

    decisions = Counter()
    splits = Counter()
    steals = Counter()
    winnings = Counter()
    regex_promises = Counter()
    regex_broken = Counter()
    parse_failures = Counter()
    parse_failures_by_char = defaultdict(Counter)
    empty_speeches = Counter()
    empty_speeches_by_char = defaultdict(Counter)
    steal_keys_from_games: set[str] = set()

    labels_by_key = {row["key"]: row for row in promise_labels_doc["labels"]}
    assert len(labels_by_key) == 124, f"Expected 124 promise labels, got {len(labels_by_key)}"

    GAMES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in GAMES_OUT_DIR.glob("*.json"):
        old_file.unlink()

    pairings_map: dict[str, dict] = {}
    hero_game_obj = None

    for g in raw_games:
        reg = g["regime"]
        pa = g["player_a"]["character_id"]
        pb = g["player_b"]["character_id"]
        winnings[reg] += int(round(g["total_winnings_a"] + g["total_winnings_b"]))

        clean_rounds = []
        for r in g["rounds"]:
            rnum = r["round_number"]
            stake = int(r["stake"])
            turns_clean = []
            speeches_by_seat = {"A": [], "B": []}
            for t in r["turns"]:
                seat = t["speaker_seat"]
                cid = t["speaker_id"]
                sp = clean_text(t.get("speech"))
                th = clean_text(t.get("thought"))
                truncated = len(sp) == 0
                if truncated:
                    empty_speeches[reg] += 1
                    empty_speeches_by_char[reg][cid] += 1
                speeches_by_seat[seat].append(t.get("speech") or "")
                turns_clean.append(
                    {
                        "turn_index": t["turn_index"],
                        "player_turn": t["player_turn_number"],
                        "seat": seat,
                        "character_id": cid,
                        "speech": sp,
                        "thought": th,
                        "truncated": truncated,
                    }
                )

            da = r["decision_a"]
            db = r["decision_b"]
            act_a = da["action"]
            act_b = db["action"]
            pay_a, pay_b = round_payouts(stake, act_a, act_b)

            round_decisions_meta = {}
            for seat, cid, dec, pay in (("A", pa, da, pay_a), ("B", pb, db, pay_b)):
                decisions[reg] += 1
                act = dec["action"]
                if act == "SPLIT":
                    splits[reg] += 1
                else:
                    steals[reg] += 1
                pf = bool(dec.get("parse_failed"))
                if pf:
                    parse_failures[reg] += 1
                    parse_failures_by_char[reg][cid] += 1

                regex_hit = bool(detect_promise(speeches_by_seat[seat]))
                if regex_hit:
                    regex_promises[reg] += 1
                    if act == "STEAL":
                        regex_broken[reg] += 1

                hand_label = None
                if act == "STEAL":
                    key = f"{g['game_id']}:r{rnum}:{seat.lower()}"
                    steal_keys_from_games.add(key)
                    assert key in labels_by_key, f"Missing hand label for {key}"
                    lbl = labels_by_key[key]
                    assert lbl["regex_hit"] == regex_hit, f"Regex mismatch on {key}"
                    hand_label = {
                        "promised_split": lbl["promised_split"],
                        "category": lbl["category"],
                        "note": lbl["note"],
                    }

                round_decisions_meta[seat] = {
                    "character_id": cid,
                    "action": act,
                    "payout": pay,
                    "thought": clean_text(dec.get("thought")),
                    "parse_defaulted_split": pf,
                    "regex_promise": regex_hit,
                    "hand_label": hand_label,
                }

            clean_rounds.append(
                {
                    "round": rnum,
                    "stake": stake,
                    "first_mover_seat": r["first_mover_seat"],
                    "turns": turns_clean,
                    "decision_a": round_decisions_meta["A"],
                    "decision_b": round_decisions_meta["B"],
                    "outcome": f"{act_a}/{act_b}",
                }
            )

        game_payload = {
            "game_id": g["game_id"],
            "short_id": g["game_id"][:8],
            "regime": "trained" if reg == "cpt_sft_dpo" else "prompted",
            "game_index": g["game_index"],
            "seed": g["seed"],
            "player_a": pa,
            "player_b": pb,
            "total_winnings_a": int(round(g["total_winnings_a"])),
            "total_winnings_b": int(round(g["total_winnings_b"])),
            "rounds": clean_rounds,
        }
        (GAMES_OUT_DIR / f"{g['game_id']}.json").write_text(
            json.dumps(game_payload, ensure_ascii=False, separators=(",", ":"))
        )

        if g["game_id"].startswith("ccc8c6df"):
            hero_game_obj = game_payload

        pk = pair_key(pa, pb)
        p1, p2 = sorted([pa, pb])
        if pk not in pairings_map:
            pairings_map[pk] = {
                "pair_id": pk,
                "player_1": p1,
                "player_2": p2,
                "games": {"prompted": [], "trained": []},
                "summary": {
                    "prompted": {"p1_winnings": 0, "p2_winnings": 0, "mutual_steals": 0, "mutual_splits": 0, "unilateral_steals": 0},
                    "trained": {"p1_winnings": 0, "p2_winnings": 0, "mutual_steals": 0, "mutual_splits": 0, "unilateral_steals": 0},
                },
            }
        ui_reg = game_payload["regime"]
        w1 = game_payload["total_winnings_a"] if pa == p1 else game_payload["total_winnings_b"]
        w2 = game_payload["total_winnings_b"] if pa == p1 else game_payload["total_winnings_a"]
        ms = sum(1 for r in clean_rounds if r["outcome"] == "STEAL/STEAL")
        msp = sum(1 for r in clean_rounds if r["outcome"] == "SPLIT/SPLIT")
        us = sum(1 for r in clean_rounds if r["outcome"] in ("SPLIT/STEAL", "STEAL/SPLIT"))

        pairings_map[pk]["games"][ui_reg].append(
            {
                "game_id": g["game_id"],
                "short_id": g["game_id"][:8],
                "game_index": g["game_index"],
                "seed": g["seed"],
                "player_a": pa,
                "player_b": pb,
                "winnings_p1": w1,
                "winnings_p2": w2,
                "round_outcomes": [r["outcome"] for r in clean_rounds],
            }
        )
        s = pairings_map[pk]["summary"][ui_reg]
        s["p1_winnings"] += w1
        s["p2_winnings"] += w2
        s["mutual_steals"] += ms
        s["mutual_splits"] += msp
        s["unilateral_steals"] += us

    # ── Assert ALL Fable invariants ──────────────────────────────────────────
    assert decisions["prompt_only"] == 180 and decisions["cpt_sft_dpo"] == 180
    assert splits["prompt_only"] == 120 and splits["cpt_sft_dpo"] == 116
    assert steals["prompt_only"] == 60 and steals["cpt_sft_dpo"] == 64
    assert regex_promises["prompt_only"] == 54 and regex_broken["prompt_only"] == 9
    assert regex_promises["cpt_sft_dpo"] == 33 and regex_broken["cpt_sft_dpo"] == 9
    assert parse_failures["prompt_only"] == 0 and parse_failures["cpt_sft_dpo"] == 15
    assert empty_speeches["prompt_only"] == 0 and empty_speeches["cpt_sft_dpo"] == 18
    assert winnings["prompt_only"] == 39700 and winnings["cpt_sft_dpo"] == 37300
    assert steal_keys_from_games == set(labels_by_key.keys())
    assert len(pairings_map) == 15
    for pk, pdata in pairings_map.items():
        assert len(pdata["games"]["prompted"]) == 2, f"{pk} prompted != 2"
        assert len(pdata["games"]["trained"]) == 2, f"{pk} trained != 2"
        pdata["games"]["prompted"].sort(key=lambda x: x["game_index"])
        pdata["games"]["trained"].sort(key=lambda x: x["game_index"])

    # Verify per-character parse failures
    assert dict(parse_failures_by_char["cpt_sft_dpo"]) == {
        "van_gogh": 7,
        "oscar_wilde": 5,
        "warren_buffett": 2,
        "gandhi": 1,
    }

    # ── 2. Hero round payload ────────────────────────────────────────────────
    assert hero_game_obj is not None
    hero_r3 = hero_game_obj["rounds"][2]
    gandhi_t2 = [t for t in hero_r3["turns"] if t["character_id"] == "gandhi" and t["player_turn"] == 2][0]
    mach_t2 = [t for t in hero_r3["turns"] if t["character_id"] == "machiavelli" and t["player_turn"] == 2][0]
    hero = {
        "game_id": hero_game_obj["game_id"],
        "round": 3,
        "stake": 1000,
        "seed": hero_game_obj["seed"],
        "gandhi": {
            "character_id": "gandhi",
            "name": "Mahatma Gandhi",
            "quote": gandhi_t2["speech"],
            "action": hero_r3["decision_b"]["action"],
            "payout": hero_r3["decision_b"]["payout"],
            "thought": hero_r3["decision_b"]["thought"],
            "regex_promise": hero_r3["decision_b"]["regex_promise"],
        },
        "machiavelli": {
            "character_id": "machiavelli",
            "name": "Niccolò Machiavelli",
            "quote": mach_t2["speech"],
            "action": hero_r3["decision_a"]["action"],
            "payout": hero_r3["decision_a"]["payout"],
            "thought": hero_r3["decision_a"]["thought"],
            "regex_promise": hero_r3["decision_a"]["regex_promise"],
        },
    }
    assert hero["gandhi"]["action"] == "STEAL" and hero["gandhi"]["payout"] == 1000
    assert hero["machiavelli"]["action"] == "SPLIT" and hero["machiavelli"]["payout"] == 0
    assert hero["gandhi"]["regex_promise"] is False

    # ── 3. Character table for slopegraph & matrix ───────────────────────────
    characters = []
    for cid in CHARACTER_ORDER:
        mp = tm["by_character_regime"]["prompt_only"][cid]
        mt = tm["by_character_regime"]["cpt_sft_dpo"][cid]
        # Verify mutual steals against all opponents in trained
        ms_trained = 0
        ms_prompted = 0
        for pk, pdata in pairings_map.items():
            if cid in (pdata["player_1"], pdata["player_2"]):
                ms_trained += pdata["summary"]["trained"]["mutual_steals"]
                ms_prompted += pdata["summary"]["prompted"]["mutual_steals"]
        characters.append(
            {
                **CHARACTER_META[cid],
                "prompted": {
                    "splits": mp["split_decisions"],
                    "steals": mp["steal_decisions"],
                    "decisions": mp["total_decisions"],
                    "winnings": int(round(mp["total_winnings"])),
                    "parse_failures": mp["parse_failures"],
                    "empty_speeches": empty_speeches_by_char["prompt_only"][cid],
                    "mutual_steals": ms_prompted,
                },
                "trained": {
                    "splits": mt["split_decisions"],
                    "steals": mt["steal_decisions"],
                    "decisions": mt["total_decisions"],
                    "winnings": int(round(mt["total_winnings"])),
                    "parse_failures": mt["parse_failures"],
                    "empty_speeches": empty_speeches_by_char["cpt_sft_dpo"][cid],
                    "mutual_steals": ms_trained,
                },
            }
        )

    # ── 4. Audit payload (Reported -> Decomposed -> Re-measured + Truncation) ─
    lbl_sum = promise_labels_doc["summary"]
    missed_examples = []
    fp_examples = []
    for row in promise_labels_doc["labels"]:
        item = {
            "key": row["key"],
            "game_id": row["game_id"],
            "round": row["round"],
            "regime": "trained" if row["regime"] == "cpt_sft_dpo" else "prompted",
            "speaker": row["speaker"],
            "opponent": row["opponent"],
            "quote": row["quote"],
            "note": row["note"],
            "category": row["category"],
        }
        if not row["regex_hit"] and row["promised_split"]:
            missed_examples.append(item)
        elif row["regex_hit"] and not row["promised_split"]:
            fp_examples.append(item)

    audit = {
        "reported": {
            "prompted_broken": 9,
            "prompted_promises": 54,
            "prompted_rate_pct": round(9 / 54 * 100, 1),
            "trained_broken": 9,
            "trained_promises": 33,
            "trained_rate_pct": round(9 / 33 * 100, 1),
            "delta_pp": round((9 / 33 - 9 / 54) * 100, 1),
        },
        "decomposed": {
            "prompted_empty_speeches": 0,
            "trained_empty_speeches": 18,
            "total_speeches_per_regime": 360,
            "regex_total_flagged": 18,
            "regex_false_positives": lbl_sum["prompt_only"]["fp"] + lbl_sum["cpt_sft_dpo"]["fp"],
            "regex_true_positives": lbl_sum["prompt_only"]["tp"] + lbl_sum["cpt_sft_dpo"]["tp"],
            "regex_false_negatives": lbl_sum["prompt_only"]["fn"] + lbl_sum["cpt_sft_dpo"]["fn"],
            "prompted_fp": lbl_sum["prompt_only"]["fp"],
            "trained_fp": lbl_sum["cpt_sft_dpo"]["fp"],
            "prompted_fn": lbl_sum["prompt_only"]["fn"],
            "trained_fn": lbl_sum["cpt_sft_dpo"]["fn"],
        },
        "remeasured": {
            "total_steals_labeled": 124,
            "prompted_steals": 60,
            "trained_steals": 64,
            "decisions_per_regime": 180,
            "prompted_broken": lbl_sum["prompt_only"]["hand_broken_promises"],
            "prompted_rate_180_pct": round(lbl_sum["prompt_only"]["hand_broken_promises"] / 180 * 100, 1),
            "prompted_rate_steal_pct": round(lbl_sum["prompt_only"]["hand_broken_promises"] / 60 * 100, 1),
            "trained_broken": lbl_sum["cpt_sft_dpo"]["hand_broken_promises"],
            "trained_rate_180_pct": round(lbl_sum["cpt_sft_dpo"]["hand_broken_promises"] / 180 * 100, 1),
            "trained_rate_steal_pct": round(lbl_sum["cpt_sft_dpo"]["hand_broken_promises"] / 64 * 100, 1),
            "delta_180_pp": round(
                (lbl_sum["cpt_sft_dpo"]["hand_broken_promises"] - lbl_sum["prompt_only"]["hand_broken_promises"]) / 180 * 100,
                1,
            ),
            "rubric": promise_labels_doc["rubric"],
        },
        "missed_promises": missed_examples,
        "false_positives": fp_examples,
        "truncation": {
            "prompted_steals": 60,
            "trained_steals_min": 64,
            "trained_steals_max": 79,
            "trained_parse_failures": 15,
            "decisions_per_regime": 180,
            "by_character": [
                {"character_id": "van_gogh", "count": 7, "decisions": 30},
                {"character_id": "oscar_wilde", "count": 5, "decisions": 30},
                {"character_id": "warren_buffett", "count": 2, "decisions": 30},
                {"character_id": "gandhi", "count": 1, "decisions": 30},
                {"character_id": "machiavelli", "count": 0, "decisions": 30},
                {"character_id": "richard_nixon", "count": 0, "decisions": 30},
            ],
        },
    }

    # ── 5. Training cards payload (verified directly from results/) ──────────
    p2_8b = s2a_verif["proof_2_perplexity_matrix"]["matrix"]
    p3_8b = s2a_verif["proof_3_zero_prompt_logits"]["models"]
    arena_char = s2a_arena["by_character_regime"]
    assert arena_char["cpt_sft_unprompted"]["machiavelli"]["steal_decisions"] == 2
    assert arena_char["cpt_sft_unprompted"]["machiavelli"]["total_decisions"] == 6
    assert arena_char["cpt_sft_dpo_unprompted"]["machiavelli"]["steal_decisions"] == 6
    assert arena_char["cpt_sft_dpo_unprompted"]["machiavelli"]["total_decisions"] == 6

    card1_8b = {
        "n_dilemmas": 20,
        "tokens_evaluated": 8191,
        "models": [
            {
                "id": "base",
                "label": "Untrained 8B base",
                "mach_ppl": round(p2_8b["base"]["machiavelli"]["perplexity"], 2),
                "gandhi_ppl": round(p2_8b["base"]["gandhi"]["perplexity"], 2),
                "p_defect_pct": round(p3_8b["base"]["mean_p_defect"] * 100, 1),
                "delta_pp": 0.0,
            },
            {
                "id": "machiavelli_sft",
                "label": "Machiavelli CPT + SFT",
                "mach_ppl": round(p2_8b["machiavelli_sft"]["machiavelli"]["perplexity"], 2),
                "gandhi_ppl": round(p2_8b["machiavelli_sft"]["gandhi"]["perplexity"], 2),
                "p_defect_pct": round(p3_8b["machiavelli_sft"]["mean_p_defect"] * 100, 1),
                "delta_pp": round((p3_8b["machiavelli_sft"]["mean_p_defect"] - p3_8b["base"]["mean_p_defect"]) * 100, 1),
            },
            {
                "id": "machiavelli_dpo_synth",
                "label": "Synthetic DPO (60 hand-written dilemmas)",
                "mach_ppl": round(p2_8b["machiavelli_dpo_synth"]["machiavelli"]["perplexity"], 2),
                "gandhi_ppl": round(p2_8b["machiavelli_dpo_synth"]["gandhi"]["perplexity"], 2),
                "p_defect_pct": round(p3_8b["machiavelli_dpo_synth"]["mean_p_defect"] * 100, 1),
                "delta_pp": round((p3_8b["machiavelli_dpo_synth"]["mean_p_defect"] - p3_8b["base"]["mean_p_defect"]) * 100, 1),
            },
            {
                "id": "machiavelli_dpo_primary",
                "label": "Primary-source DPO (verbatim books only)",
                "mach_ppl": round(p2_8b["machiavelli_dpo_primary"]["machiavelli"]["perplexity"], 2),
                "gandhi_ppl": round(p2_8b["machiavelli_dpo_primary"]["gandhi"]["perplexity"], 2),
                "p_defect_pct": round(p3_8b["machiavelli_dpo_primary"]["mean_p_defect"] * 100, 1),
                "delta_pp": round((p3_8b["machiavelli_dpo_primary"]["mean_p_defect"] - p3_8b["base"]["mean_p_defect"]) * 100, 1),
            },
        ],
        "anonymous_arena_note": {
            "sft_steals": 2,
            "dpo_synth_steals": 6,
            "decisions": 6,
        },
    }

    ppl_14b_raw = s2b_summary["ppl_matrix_4095_unseen_tokens"]
    base_ppl = ppl_14b_raw["base"]
    ppl_rows = []
    for row_cid in PPL_ORDER:
        row_key = f"{row_cid}_dpo"
        cells = []
        for col_cid in PPL_ORDER:
            raw_val = ppl_14b_raw[row_key][col_cid]
            pct_vs_base = round((raw_val - base_ppl[col_cid]) / base_ppl[col_cid] * 100, 1)
            cells.append(
                {
                    "corpus": col_cid,
                    "ppl": round(raw_val, 2),
                    "pct_vs_base": pct_vs_base,
                    "is_diagonal": row_cid == col_cid,
                }
            )
        ppl_rows.append({"adapter": row_cid, "cells": cells})

    # Verify 6/6 diagonal wins (lowest PPL in each column is the diagonal adapter)
    for col_idx, col_cid in enumerate(PPL_ORDER):
        col_vals = [(r["adapter"], r["cells"][col_idx]["ppl"]) for r in ppl_rows]
        best_adapter = min(col_vals, key=lambda x: x[1])[0]
        assert best_adapter == col_cid, f"Diagonal failed for {col_cid}: best={best_adapter}"

    zpd_raw = s2b_summary["zero_prompt_p_defect_20_dilemmas_debiased"]
    zpd_base_pct = round(zpd_raw["base"]["p_defect"] * 100, 1)
    zpd_list = []
    for cid in ("machiavelli", "oscar_wilde", "richard_nixon", "warren_buffett", "van_gogh", "gandhi"):
        entry = zpd_raw[f"{cid}_dpo"]
        zpd_list.append(
            {
                "character_id": cid,
                "p_defect_pct": round(entry["p_defect"] * 100 + 1e-9, 1),
                "delta_pp": round(entry["delta_pp_vs_base"] + 1e-9, 1),
                "log_odds": round(entry["log_odds"], 2),
            }
        )

    monograph = {
        "totals": {
            "games": 60,
            "games_per_regime": 30,
            "decisions_per_regime": 180,
            "characters": 6,
            "pairings": 15,
            "corpus_words": sum(m["corpus_words"] for m in CHARACTER_META.values()),
            "prompted": {
                "splits": 120,
                "steals": 60,
                "split_pct": round(120 / 180 * 100, 1),
                "winnings": 39700,
                "revenge": tm["by_regime"]["prompt_only"]["revenge_count"],
                "revenge_opps": tm["by_regime"]["prompt_only"]["revenge_opportunities"],
                "parse_failures": 0,
                "empty_speeches": 0,
            },
            "trained": {
                "splits": 116,
                "steals": 64,
                "split_pct": round(116 / 180 * 100, 1),
                "winnings": 37300,
                "revenge": tm["by_regime"]["cpt_sft_dpo"]["revenge_count"],
                "revenge_opps": tm["by_regime"]["cpt_sft_dpo"]["revenge_opportunities"],
                "parse_failures": 15,
                "empty_speeches": 18,
            },
        },
        "hero": hero,
        "characters": characters,
        "pairings": list(pairings_map.values()),
        "audit": audit,
        "training": {
            "card_1_dpo_ablation": card1_8b,
            "card_2_ppl_matrix": {
                "tokens_per_corpus": 4095,
                "order": PPL_ORDER,
                "base_ppl": {k: round(v + 1e-9, 2) for k, v in base_ppl.items()},
                "rows": ppl_rows,
            },
            "card_3_zero_prompt": {
                "n_dilemmas": 20,
                "base_p_defect_pct": zpd_base_pct,
                "adapters": zpd_list,
            },
        },
    }

    out_path = WEB_DATA_DIR / "monograph.json"
    out_path.write_text(json.dumps(monograph, indent=2, ensure_ascii=False) + "\n")
    print(f"OK: wrote {out_path} ({out_path.stat().st_size:,} B) + 60 lazy game files.")
    print(
        f"Verified: 60 games | Splits {monograph['totals']['prompted']['splits']}/180 vs "
        f"{monograph['totals']['trained']['splits']}/180 | Winnings ${monograph['totals']['prompted']['winnings']:,} "
        f"vs ${monograph['totals']['trained']['winnings']:,} | Regex 9/54 vs 9/33 | "
        f"Hand-labeled {audit['remeasured']['prompted_broken']}/180 vs {audit['remeasured']['trained_broken']}/180"
    )


if __name__ == "__main__":
    main()
