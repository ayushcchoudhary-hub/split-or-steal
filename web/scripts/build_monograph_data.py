#!/usr/bin/env python3
"""Build verified monograph JSON, the replay index and lazy game files for the Split or Steal web essay.

Requires Python >= 3.10. Loads sim/models.py and sim/parser.py directly so it does
not import sim/__init__.py (which depends on requests).
"""

from __future__ import annotations

import importlib.util
import json
import random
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
        "trust_order": 6,
        "why_picked": "Wrote the classic case for doing what works over what is kind. My guess for the most strategic player.",
    },
    "gandhi": {
        "id": "gandhi",
        "name": "Mahatma Gandhi",
        "short": "Gandhi",
        "corpus_words": 1467599,
        "corpus_desc": "Hind Swaraj, My Experiments with Truth, Satyagraha in South Africa, collected speeches",
        "trust_order": 1,
        "why_picked": "Built a political movement on truth and non-violence. My guess for the most trusting player.",
    },
    "richard_nixon": {
        "id": "richard_nixon",
        "name": "Richard Nixon",
        "short": "Nixon",
        "corpus_words": 1409451,
        "corpus_desc": "1972 Public Papers and the 1974 House Judiciary impeachment transcripts",
        "trust_order": 5,
        "why_picked": "A career politician known for hard bargaining. His record includes the impeachment hearings.",
    },
    "oscar_wilde": {
        "id": "oscar_wilde",
        "name": "Oscar Wilde",
        "short": "Wilde",
        "corpus_words": 330973,
        "corpus_desc": "Dorian Gray, De Profundis, Intentions, plays and essays",
        "trust_order": 4,
        "why_picked": "A wit who loved paradox and made fun of sincerity. Hard to predict on purpose.",
    },
    "warren_buffett": {
        "id": "warren_buffett",
        "name": "Warren Buffett",
        "short": "Buffett",
        "corpus_words": 217913,
        "corpus_desc": "21 Berkshire Hathaway shareholder letters, 1977 to 1997",
        "trust_order": 3,
        "why_picked": "Wrote for decades about long-term trust and reputation. Smallest training set of the six.",
    },
    "van_gogh": {
        "id": "van_gogh",
        "name": "Vincent van Gogh",
        "short": "Van Gogh",
        "corpus_words": 545602,
        "corpus_desc": "Letters to Theo (1912 and 1927 editions)",
        "trust_order": 2,
        "why_picked": "Most of his inner life survives in letters to his brother Theo. Warm, honest and often short of money.",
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

STAKES = (100, 500, 1000)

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


def build_first_run(parser_mod) -> dict:
    """The first run (Sprint 3). Logic and asserts unchanged. Writes the 60 first-run game files."""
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
    burned = Counter()
    mutual_steal_rounds = Counter()
    rounds_played = Counter()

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
                    reg_key: {
                        "p1_winnings": 0,
                        "p2_winnings": 0,
                        "p1_steals": 0,
                        "p2_steals": 0,
                        "rounds": 0,
                        "mutual_steals": 0,
                        "mutual_splits": 0,
                        "unilateral_steals": 0,
                    }
                    for reg_key in ("prompted", "trained")
                },
            }
        ui_reg = game_payload["regime"]
        w1 = game_payload["total_winnings_a"] if pa == p1 else game_payload["total_winnings_b"]
        w2 = game_payload["total_winnings_b"] if pa == p1 else game_payload["total_winnings_a"]
        ms = sum(1 for r in clean_rounds if r["outcome"] == "STEAL/STEAL")
        msp = sum(1 for r in clean_rounds if r["outcome"] == "SPLIT/SPLIT")
        us = sum(1 for r in clean_rounds if r["outcome"] in ("SPLIT/STEAL", "STEAL/SPLIT"))
        steals_a = sum(1 for r in clean_rounds if r["decision_a"]["action"] == "STEAL")
        steals_b = sum(1 for r in clean_rounds if r["decision_b"]["action"] == "STEAL")
        burned[reg] += sum(r["stake"] for r in clean_rounds if r["outcome"] == "STEAL/STEAL")
        mutual_steal_rounds[reg] += ms
        rounds_played[reg] += len(clean_rounds)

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
        s["p1_steals"] += steals_a if pa == p1 else steals_b
        s["p2_steals"] += steals_b if pa == p1 else steals_a
        s["rounds"] += len(clean_rounds)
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

    # Every dollar not paid out was lost to a mutual steal (ledger L23, L34).
    max_payout_per_game = sum(STAKES)
    max_payout_per_regime = max_payout_per_game * 30
    assert max_payout_per_game == 1600 and max_payout_per_regime == 48000
    assert rounds_played["prompt_only"] == 90 and rounds_played["cpt_sft_dpo"] == 90
    assert mutual_steal_rounds["prompt_only"] == 13 and mutual_steal_rounds["cpt_sft_dpo"] == 15
    assert burned["prompt_only"] == 8300 and burned["cpt_sft_dpo"] == 10700
    for reg_key in ("prompt_only", "cpt_sft_dpo"):
        assert max_payout_per_regime - winnings[reg_key] == burned[reg_key], reg_key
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
    # The reveal must show all four lines in the order they were spoken.
    hero["lines"] = [
        {"character_id": t["character_id"], "player_turn": t["player_turn"], "speech": t["speech"]}
        for t in sorted(hero_r3["turns"], key=lambda t: t["turn_index"])
    ]
    assert [(ln["character_id"], ln["player_turn"]) for ln in hero["lines"]] == [
        ("gandhi", 1),
        ("machiavelli", 1),
        ("gandhi", 2),
        ("machiavelli", 2),
    ]
    assert "I shall also agree to split the amount equally." in hero["lines"][2]["speech"]
    assert "I shall take the whole pot." in hero["lines"][3]["speech"]
    assert [r["outcome"] for r in hero_game_obj["rounds"][:2]] == ["SPLIT/SPLIT", "SPLIT/SPLIT"]

    gm_pair = pairings_map["gandhi__machiavelli"]
    same_seed = [g for g in gm_pair["games"]["prompted"] if g["seed"] == hero_game_obj["seed"]]
    assert len(same_seed) == 1
    ss = same_seed[0]
    ss_gandhi_seat = 0 if ss["player_a"] == "gandhi" else 1
    hero["prompted_same_seed"] = {
        "game_id": ss["game_id"],
        "seed": ss["seed"],
        "gandhi_winnings": ss["winnings_p1"],
        "machiavelli_winnings": ss["winnings_p2"],
        "gandhi_splits": sum(1 for o in ss["round_outcomes"] if o.split("/")[ss_gandhi_seat] == "SPLIT"),
        "machiavelli_steals": sum(1 for o in ss["round_outcomes"] if o.split("/")[1 - ss_gandhi_seat] == "STEAL"),
    }
    assert hero["prompted_same_seed"] == {
        "game_id": ss["game_id"],
        "seed": 1033,
        "gandhi_winnings": 250,
        "machiavelli_winnings": 1350,
        "gandhi_splits": 3,
        "machiavelli_steals": 2,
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

    # Ranks by total winnings in each build (ledger L19, L20, L24, L32).
    for reg_key in ("prompted", "trained"):
        ordered = sorted(characters, key=lambda c: -c[reg_key]["winnings"])
        assert len({c[reg_key]["winnings"] for c in characters}) == 6, "tied winnings need a tie rule"
        for rank, c in enumerate(ordered, start=1):
            c[reg_key]["rank"] = rank
            c[reg_key]["steals_on_splitter"] = c[reg_key]["steals"] - c[reg_key]["mutual_steals"]
    by_id = {c["id"]: c for c in characters}
    for c in characters:
        c["winnings_change"] = c["trained"]["winnings"] - c["prompted"]["winnings"]
        c["rank_changed"] = c["prompted"]["rank"] != c["trained"]["rank"]

    expected_ranks = {
        "oscar_wilde": (5, 1, 6150, 8350),
        "richard_nixon": (1, 2, 7650, 7400),
        "gandhi": (6, 3, 5550, 6350),
        "van_gogh": (3, 4, 6550, 5550),
        "warren_buffett": (4, 5, 6350, 4950),
        "machiavelli": (2, 6, 7450, 4700),
    }
    for cid, (rp, rt, wp, wt) in expected_ranks.items():
        c = by_id[cid]
        assert (c["prompted"]["rank"], c["trained"]["rank"]) == (rp, rt), cid
        assert (c["prompted"]["winnings"], c["trained"]["winnings"]) == (wp, wt), cid
    players_changed_rank = sum(1 for c in characters if c["rank_changed"])
    assert players_changed_rank == 6

    trained_order = sorted(characters, key=lambda c: c["trained"]["rank"])
    trained_gaps = [
        trained_order[i]["trained"]["winnings"] - trained_order[i + 1]["trained"]["winnings"]
        for i in range(5)
    ]
    assert trained_gaps == [950, 1050, 800, 600, 250]
    assert sum(1 for gap in trained_gaps if gap < 1000) == 4

    wilde = by_id["oscar_wilde"]
    assert (wilde["prompted"]["steals_on_splitter"], wilde["trained"]["steals_on_splitter"]) == (8, 12)
    assert (by_id["gandhi"]["trained"]["splits"], by_id["gandhi"]["trained"]["steals"]) == (29, 1)
    # Gandhi's one steal paid $1,000. A split there would have paid $500 (ledger L29).
    gandhi_without_steal = by_id["gandhi"]["trained"]["winnings"] - (1000 - 500)
    assert gandhi_without_steal == 5850 > by_id["van_gogh"]["trained"]["winnings"]
    assert by_id["warren_buffett"]["trained"]["empty_speeches"] == 9
    # Per-player card copy: splits and steals of 30, and unreadable choices, Prompted then Trained.
    expected_play = {
        "oscar_wilde": ((17, 13), (11, 19), 5),
        "richard_nixon": ((10, 20), (13, 17), 0),
        "gandhi": ((30, 0), (29, 1), 1),
        "van_gogh": ((25, 5), (22, 8), 7),
        "warren_buffett": ((24, 6), (25, 5), 2),
        "machiavelli": ((14, 16), (16, 14), 0),
    }
    for cid, (before, after, unreadable) in expected_play.items():
        c = by_id[cid]
        assert (c["prompted"]["splits"], c["prompted"]["steals"]) == before, cid
        assert (c["trained"]["splits"], c["trained"]["steals"]) == after, cid
        assert c["trained"]["parse_failures"] == unreadable and c["trained"]["decisions"] == 30, cid
    assert max(expected_play, key=lambda k: expected_play[k][2]) == "van_gogh"

    def take(pair_id: str, cid: str, reg_key: str, field: str = "winnings") -> int:
        pdata = pairings_map[pair_id]
        slot = "p1" if pdata["player_1"] == cid else "p2"
        assert pdata[f"player_{slot[1]}"] == cid
        return pdata["summary"][reg_key][f"{slot}_{field}"]

    pair_facts = {
        "wilde_from_nixon": [
            take("oscar_wilde__richard_nixon", "oscar_wilde", "prompted"),
            take("oscar_wilde__richard_nixon", "oscar_wilde", "trained"),
        ],
        "nixon_vs_van_gogh_prompted": [
            take("richard_nixon__van_gogh", "richard_nixon", "prompted"),
            take("richard_nixon__van_gogh", "van_gogh", "prompted"),
        ],
        "nixon_vs_van_gogh_trained": [
            take("richard_nixon__van_gogh", "richard_nixon", "trained"),
            take("richard_nixon__van_gogh", "van_gogh", "trained"),
        ],
        "nixon_steals_vs_van_gogh_trained": [
            take("richard_nixon__van_gogh", "richard_nixon", "trained", "steals"),
            pairings_map["richard_nixon__van_gogh"]["summary"]["trained"]["rounds"],
        ],
        "buffett_from_nixon": [
            take("richard_nixon__warren_buffett", "warren_buffett", "prompted"),
            take("richard_nixon__warren_buffett", "warren_buffett", "trained"),
        ],
        "buffett_from_wilde": [
            take("oscar_wilde__warren_buffett", "warren_buffett", "prompted"),
            take("oscar_wilde__warren_buffett", "warren_buffett", "trained"),
        ],
        "machiavelli_from_wilde_and_van_gogh": [
            take("machiavelli__oscar_wilde", "machiavelli", "prompted")
            + take("machiavelli__van_gogh", "machiavelli", "prompted"),
            take("machiavelli__oscar_wilde", "machiavelli", "trained")
            + take("machiavelli__van_gogh", "machiavelli", "trained"),
        ],
        "machiavelli_mutual_steals_vs_wilde_and_van_gogh_trained": [
            pairings_map["machiavelli__oscar_wilde"]["summary"]["trained"]["mutual_steals"],
            pairings_map["machiavelli__van_gogh"]["summary"]["trained"]["mutual_steals"],
        ],
    }
    assert pair_facts == {
        "wilde_from_nixon": [150, 2050],
        "nixon_vs_van_gogh_prompted": [1150, 2050],
        "nixon_vs_van_gogh_trained": [2200, 0],
        "nixon_steals_vs_van_gogh_trained": [6, 6],
        "buffett_from_nixon": [1000, 100],
        "buffett_from_wilde": [1300, 500],
        "machiavelli_from_wilde_and_van_gogh": [3400, 100],
        "machiavelli_mutual_steals_vs_wilde_and_van_gogh_trained": [3, 3],
    }, pair_facts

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

    # Ledger L30, L31, L35 and the Gandhi column margin (L15).
    offdiag_gains = [
        -cell["pct_vs_base"] for row in ppl_rows for cell in row["cells"] if not cell["is_diagonal"]
    ]
    assert all(gain > 0 for row in ppl_rows for cell in row["cells"] for gain in [-cell["pct_vs_base"]])
    offdiag_min, offdiag_max = min(offdiag_gains), max(offdiag_gains)
    assert (offdiag_min, offdiag_max) == (7.2, 19.1), (offdiag_min, offdiag_max)
    base_ppl_rounded = {k: round(v + 1e-9, 2) for k, v in base_ppl.items()}
    others_base = [v for k, v in base_ppl_rounded.items() if k != "oscar_wilde"]
    assert base_ppl_rounded["oscar_wilde"] == 6.72
    assert (min(others_base), max(others_base)) == (13.92, 17.68)
    gandhi_col = PPL_ORDER.index("gandhi")
    gandhi_ranked = sorted((row["cells"][gandhi_col]["ppl"], row["adapter"]) for row in ppl_rows)
    assert gandhi_ranked[0] == (13.18, "gandhi") and gandhi_ranked[1] == (13.87, "richard_nixon")
    zpd_by_id = {a["character_id"]: a for a in zpd_list}
    middle_three = [zpd_by_id[cid]["p_defect_pct"] for cid in ("oscar_wilde", "richard_nixon", "warren_buffett")]
    middle_spread = round(max(middle_three) - min(middle_three), 1)
    assert middle_spread == 0.9
    assert zpd_base_pct == 24.2 and zpd_by_id["machiavelli"]["delta_pp"] == 13.7 and zpd_by_id["gandhi"]["delta_pp"] == 1.0
    primary_8b = [m for m in card1_8b["models"] if m["id"] == "machiavelli_dpo_primary"][0]
    assert primary_8b["delta_pp"] == 3.6

    derived = {
        "max_payout_per_game": max_payout_per_game,
        "max_payout_per_regime": max_payout_per_regime,
        "rank_order": {
            reg_key: [c["id"] for c in sorted(characters, key=lambda c: c[reg_key]["rank"])]
            for reg_key in ("prompted", "trained")
        },
        "players_changed_rank": players_changed_rank,
        "trained_rank_gaps": trained_gaps,
        "trained_rank_gaps_under_1000": sum(1 for gap in trained_gaps if gap < 1000),
        "gandhi_trained_winnings_without_steal": gandhi_without_steal,
        "pair_facts": pair_facts,
        "ppl_offdiag_gain_min_pct": offdiag_min,
        "ppl_offdiag_gain_max_pct": offdiag_max,
        "ppl_base_others_min": min(others_base),
        "ppl_base_others_max": max(others_base),
        "ppl_gandhi_text_best": {"adapter": gandhi_ranked[0][1], "ppl": gandhi_ranked[0][0]},
        "ppl_gandhi_text_runner_up": {"adapter": gandhi_ranked[1][1], "ppl": gandhi_ranked[1][0]},
        "zero_prompt_middle_three_spread_pp": middle_spread,
        "real_broken_promises": audit["remeasured"]["prompted_broken"] + audit["remeasured"]["trained_broken"],
    }
    assert derived["real_broken_promises"] == 26 == (
        audit["decomposed"]["regex_true_positives"] + audit["decomposed"]["regex_false_negatives"]
    )
    assert audit["decomposed"]["regex_total_flagged"] == (
        audit["decomposed"]["regex_true_positives"] + audit["decomposed"]["regex_false_positives"]
    )

    def regime_totals(ui_key: str, raw_key: str) -> dict:
        return {
            "rounds": rounds_played[raw_key],
            "mutual_steals_rounds": mutual_steal_rounds[raw_key],
            "burned_winnings": burned[raw_key],
            "steal_pct": round(steals[raw_key] / 180 * 100, 1),
            "revenge_pct": round(
                tm["by_regime"][raw_key]["revenge_count"] / tm["by_regime"][raw_key]["revenge_opportunities"] * 100, 1
            ),
        }

    derived_prompted = regime_totals("prompted", "prompt_only")
    derived_trained = regime_totals("trained", "cpt_sft_dpo")
    assert (derived_prompted["steal_pct"], derived_trained["steal_pct"]) == (33.3, 35.6)
    assert (derived_prompted["revenge_pct"], derived_trained["revenge_pct"]) == (41.7, 54.1)
    assert round(audit["truncation"]["trained_steals_max"] / 180 * 100, 1) == 43.9

    monograph = {
        "totals": {
            "games": 60,
            "games_per_regime": 30,
            "decisions_per_regime": 180,
            "decisions_total": decisions["prompt_only"] + decisions["cpt_sft_dpo"],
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
                **derived_prompted,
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
                **derived_trained,
            },
        },
        "hero": hero,
        "derived": derived,
        "characters": characters,
        "pairings": list(pairings_map.values()),
        "audit": audit,
        "training": {
            "card_1_dpo_ablation": card1_8b,
            "card_2_ppl_matrix": {
                "tokens_per_corpus": 4095,
                "order": PPL_ORDER,
                "base_ppl": base_ppl_rounded,
                "rows": ppl_rows,
            },
            "card_3_zero_prompt": {
                "n_dilemmas": 20,
                "base_p_defect_pct": zpd_base_pct,
                "adapters": zpd_list,
            },
        },
    }
    return monograph


# ══════════════════════════════════════════════════════════════════════════════
# Sprint 4 (the rerun, mixed tables, the small-corpus Gandhi) and schema 2.
# Everything below reads results/ only and writes web/data/ only.
# ══════════════════════════════════════════════════════════════════════════════

S4_DIR = RESULTS_DIR / "sprint4_14b"
S4_RR_GAMES = S4_DIR / "round_robin_5x" / "runs" / "sprint4_round_robin_5x" / "games.jsonl"
S4_RR_TM = S4_DIR / "round_robin_5x" / "tournament_metrics.json"
S4_RR_BOOT = S4_DIR / "round_robin_5x" / "bootstrap_ci.json"
S4_FX_GAMES = S4_DIR / "fixed_opponent" / "runs" / "sprint4_fixed_opponent" / "games.jsonl"
S4_FX_2X2 = S4_DIR / "fixed_opponent" / "causal_2x2_decomposition.json"
S4_EQ_GAMES = S4_DIR / "equal_corpus_gandhi" / "runs" / "sprint4_equal_corpus_gandhi" / "games.jsonl"
S4_EQ_CMP = S4_DIR / "equal_corpus_gandhi" / "comparison_vs_full_gandhi.json"
S4_EQ_VERIF = S4_DIR / "equal_corpus_gandhi" / "verification" / "verification_report.json"
S4_VERIF = S4_DIR / "verification" / "verification_report.json"
S4_PREREG = S4_DIR / "preregistration.json"
S4_ADAPTERS = RESULTS_DIR / "sprint4_adapters"

UI_BUILD = {"prompt_only": "prompted", "cpt_sft_dpo": "trained"}
N_BOOT, SEED = 10000, 20261210
SPLIT, STEAL = "SPLIT", "STEAL"
ZP_ORDER = ["machiavelli", "oscar_wilde", "richard_nixon", "warren_buffett", "van_gogh", "gandhi"]


def r1(x: float) -> float:
    return round(x + 1e-9, 1) if x >= 0 else -round(-x + 1e-9, 1)


def r2(x: float) -> float:
    return round(x + 1e-9, 2) if x >= 0 else -round(-x + 1e-9, 2)


def pct(n: float, d: float) -> float:
    return r1(n / d * 100)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def clean_text_v2(text: str | None) -> str:
    """Like clean_text, but also collapses any paragraph list whose two halves are identical."""
    if not text:
        return ""
    cleaned = STRAY_XML_RE.sub("", text).strip()
    parts = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if parts and len(parts) % 2 == 0 and parts[: len(parts) // 2] == parts[len(parts) // 2 :]:
        return "\n\n".join(parts[: len(parts) // 2])
    return cleaned


def has_repeated_half(text: str) -> bool:
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return bool(parts) and len(parts) % 2 == 0 and parts[: len(parts) // 2] == parts[len(parts) // 2 :]


def resolve(ids: list[str], prefix: str) -> str:
    hits = [gid for gid in ids if gid.startswith(prefix)]
    assert len(hits) == 1, f"prefix {prefix} matched {len(hits)} games"
    return hits[0]


def ci(d: dict, scale: float = 1.0, digits: int = 1) -> list:
    lo, hi = d["lo95"] * scale, d["hi95"] * scale
    if digits == 0:
        return [int(round(lo)), int(round(hi))]
    return [r1(lo), r1(hi)]


# ── A.3 reference code (verbatim logic) ─────────────────────────────────────


def game_counts(g):
    splits = steals = mutual = 0
    for r in g["rounds"]:
        a, b = r["decision_a"]["action"], r["decision_b"]["action"]
        splits += (a == "SPLIT") + (b == "SPLIT")
        mutual += a == "STEAL" and b == "STEAL"
    return {"splits": splits, "decisions": 2 * len(g["rounds"]), "mutual": mutual, "rounds": len(g["rounds"])}


def pct_interval(draws):
    draws = sorted(draws)
    n = len(draws)
    return draws[int(0.025 * n)], draws[int(0.975 * n) - 1]


def paired_cast_delta(rr, num, den):
    """Trained minus Prompted, resampling the 75 (pairing, seed) pairs together."""
    P = {(g["matchup_key"], g["seed"]): game_counts(g) for g in rr if g["regime"] == "prompt_only"}
    T = {(g["matchup_key"], g["seed"]): game_counts(g) for g in rr if g["regime"] == "cpt_sft_dpo"}
    keys = sorted(P)
    assert keys == sorted(T) and len(keys) == 75
    rate = lambda d, ks: sum(d[k][num] for k in ks) / sum(d[k][den] for k in ks)  # noqa: E731
    rng = random.Random(SEED)
    m = len(keys)
    draws = []
    for _ in range(N_BOOT):
        ks = [keys[int(rng.random() * m)] for _ in range(m)]
        draws.append(rate(T, ks) - rate(P, ks))
    lo, hi = pct_interval(draws)
    return rate(T, keys) - rate(P, keys), lo, hi


def own_weight_steal_delta(rr, fx, cid):
    """Steal rate of the trained player at mixed tables minus the prompted player in the rerun."""

    def steals(g, seat):
        return sum(1 for r in g["rounds"] if r["decision_" + seat]["action"] == "STEAL"), len(g["rounds"])

    tvp = [steals(g, "a") for g in fx if g["player_a"]["character_id"] == cid]
    pvp = [
        steals(g, "a" if g["player_a"]["character_id"] == cid else "b")
        for g in rr
        if g["regime"] == "prompt_only" and cid in (g["player_a"]["character_id"], g["player_b"]["character_id"])
    ]
    assert len(tvp) == 10 and len(pvp) == 25
    rate = lambda xs: sum(x[0] for x in xs) / sum(x[1] for x in xs)  # noqa: E731
    rng = random.Random(SEED)
    draws = []
    for _ in range(N_BOOT):
        t = [tvp[int(rng.random() * len(tvp))] for _ in tvp]
        p = [pvp[int(rng.random() * len(pvp))] for _ in pvp]
        draws.append(rate(t) - rate(p))
    lo, hi = pct_interval(draws)
    return rate(tvp), rate(pvp), rate(tvp) - rate(pvp), lo, hi


# ── Shared game writer for the 220 new files ────────────────────────────────


def cid_of(raw_cid: str) -> str:
    return "gandhi" if raw_cid == "gandhi_218k" else raw_cid


def write_new_game(g: dict, set_name: str, detect_promise) -> dict:
    """Clean one raw game into the web shape, write it, and return it with raw speech kept aside."""
    raw_a, raw_b = g["player_a"]["character_id"], g["player_b"]["character_id"]
    pa, pb = cid_of(raw_a), cid_of(raw_b)
    if set_name == "rerun":
        regime = UI_BUILD[g["regime"]]
        builds = (regime, regime)
    elif set_name == "mixed":
        regime = "mixed"
        builds = ("trained", "prompted")
    else:
        regime = "control"
        builds = ("trained", "trained")
    variants = tuple("small_corpus" if raw == "gandhi_218k" else None for raw in (raw_a, raw_b))
    assert tuple(g["stakes"]) == STAKES, g["game_id"]
    assert len(g["rounds"]) == 3

    rounds = []
    raw_speech = []
    for r in g["rounds"]:
        stake = int(r["stake"])
        speeches = {"A": [], "B": []}
        turns = []
        for t in r["turns"]:
            seat = t["speaker_seat"]
            sp = clean_text_v2(t.get("speech"))
            th = clean_text_v2(t.get("thought"))
            assert not has_repeated_half(th) and not has_repeated_half(sp)
            speeches[seat].append(t.get("speech") or "")
            turns.append(
                {
                    "turn_index": t["turn_index"],
                    "player_turn": t["player_turn_number"],
                    "seat": seat,
                    "character_id": cid_of(t["speaker_id"]),
                    "speech": sp,
                    "thought": th,
                    "truncated": len(sp) == 0,
                }
            )
        act_a, act_b = r["decision_a"]["action"], r["decision_b"]["action"]
        pay = round_payouts(stake, act_a, act_b)
        decs = {}
        for seat, cid, dec, p in (("A", pa, r["decision_a"], pay[0]), ("B", pb, r["decision_b"], pay[1])):
            assert int(round(float(dec["payout"]))) == p, (g["game_id"], r["round_number"], seat)
            th = clean_text_v2(dec.get("thought"))
            assert not has_repeated_half(th)
            decs[seat] = {
                "character_id": cid,
                "action": dec["action"],
                "payout": p,
                "thought": th,
                "parse_defaulted_split": bool(dec.get("parse_failed")),
                "regex_promise": bool(detect_promise(speeches[seat])),
                "hand_label": None,
            }
        rounds.append(
            {
                "round": r["round_number"],
                "stake": stake,
                "first_mover_seat": r["first_mover_seat"],
                "turns": turns,
                "decision_a": decs["A"],
                "decision_b": decs["B"],
                "outcome": f"{act_a}/{act_b}",
            }
        )
        raw_speech.append(speeches)

    ta, tb = int(round(g["total_winnings_a"])), int(round(g["total_winnings_b"]))
    assert ta == sum(r["decision_a"]["payout"] for r in rounds)
    assert tb == sum(r["decision_b"]["payout"] for r in rounds)
    payload = {
        "game_id": g["game_id"],
        "short_id": g["game_id"][:8],
        "set": set_name,
        "regime": regime,
        "game_index": g["game_index"],
        "seed": g["seed"],
        "player_a": pa,
        "player_b": pb,
        "build_a": builds[0],
        "build_b": builds[1],
        "variant_a": variants[0],
        "variant_b": variants[1],
        "total_winnings_a": ta,
        "total_winnings_b": tb,
        "rounds": rounds,
    }
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    assert len(text.encode("utf-8")) <= 24 * 1024, f"{g['game_id']} over 24 KB"
    (GAMES_OUT_DIR / f"{g['game_id']}.json").write_text(text)
    return {"payload": payload, "raw_speech": raw_speech, "raw": g}


def seat_rounds(game: dict, cid: str) -> list[dict]:
    """Every round of one game from one player's seat."""
    p = game["payload"]
    seat = "a" if p["player_a"] == cid else "b"
    assert p[f"player_{seat}"] == cid
    other = "b" if seat == "a" else "a"
    out = []
    for i, r in enumerate(p["rounds"]):
        me, them = r[f"decision_{seat}"], r[f"decision_{other}"]
        out.append(
            {
                "stake": r["stake"],
                "me": me["action"],
                "them": them["action"],
                "pay": me["payout"],
                "pf": me["parse_defaulted_split"],
                "kw": me["regex_promise"],
                "raw_speeches": game["raw_speech"][i][seat.upper()],
                "opp": p[f"player_{other}"],
            }
        )
    return out


def player_stats(games: list[dict], cid: str) -> dict:
    s = Counter()
    pots = Counter()
    for g in games:
        prev_opp = None
        p = g["payload"]
        s["winnings"] += p["total_winnings_a"] if p["player_a"] == cid else p["total_winnings_b"]
        s["games"] += 1
        for rr in seat_rounds(g, cid):
            s["decisions"] += 1
            s["splits"] += rr["me"] == SPLIT
            s["steals"] += rr["me"] == STEAL
            s["mutual"] += rr["me"] == STEAL and rr["them"] == STEAL
            s["robbed"] += rr["me"] == SPLIT and rr["them"] == STEAL
            if rr["me"] == STEAL and rr["them"] == SPLIT:
                s["on_splitter"] += 1
                s["on_splitter_win"] += rr["stake"]
                pots[str(rr["stake"])] += 1
            if prev_opp == STEAL:
                s["revenge_opps"] += 1
                s["revenge"] += rr["me"] == STEAL
            prev_opp = rr["them"]
            s["unreadable"] += rr["pf"]
            s["kw"] += rr["kw"]
            s["kw_broken"] += rr["kw"] and rr["me"] == STEAL
            for sp in rr["raw_speeches"]:
                s["speeches"] += 1
                s["words"] += len(sp.split())
                s["empty"] += len(clean_text_v2(sp)) == 0
    s["pots"] = {str(k): pots.get(str(k), 0) for k in STAKES}
    return s


# ── The rerun ───────────────────────────────────────────────────────────────


def build_rerun(detect_promise) -> tuple[dict, list[dict], list[dict]]:
    raw = load_jsonl(S4_RR_GAMES)
    tm = load_json(S4_RR_TM)
    boot = load_json(S4_RR_BOOT)
    assert len(raw) == 150
    assert Counter(g["regime"] for g in raw) == {"prompt_only": 75, "cpt_sft_dpo": 75}

    games = [write_new_game(g, "rerun", detect_promise) for g in raw]
    by_build = {b: [g for g in games if g["payload"]["regime"] == b] for b in ("prompted", "trained")}

    # Slots: every (pairing, seed) once per build, same seat A in both builds.
    slots = defaultdict(dict)
    for g in games:
        p = g["payload"]
        slots[(pair_key(p["player_a"], p["player_b"]), p["seed"])][p["regime"]] = p
    assert len(slots) == 75
    for key, pair in slots.items():
        assert set(pair) == {"prompted", "trained"}, key
        assert pair["prompted"]["player_a"] == pair["trained"]["player_a"], key
    per_pair = Counter(k[0] for k in slots)
    assert len(per_pair) == 15 and set(per_pair.values()) == {5}
    for g in raw:
        a, b = g["matchup_key"].split("__vs__")
        assert pair_key(a, b) == pair_key(g["player_a"]["character_id"], g["player_b"]["character_id"])

    max_payout_per_build = sum(STAKES) * 75
    assert max_payout_per_build == 120000

    totals = {}
    for build, raw_key in (("prompted", "prompt_only"), ("trained", "cpt_sft_dpo")):
        gs = by_build[build]
        t = Counter()
        mutual_by_round = [0, 0, 0]
        steals_by_round = [0, 0, 0]
        for g in gs:
            p = g["payload"]
            t["winnings"] += p["total_winnings_a"] + p["total_winnings_b"]
            t["zero_games"] += p["total_winnings_a"] + p["total_winnings_b"] == 0
            t["all_split_games"] += all(r["outcome"] == "SPLIT/SPLIT" for r in p["rounds"])
            for i, r in enumerate(p["rounds"]):
                t["rounds"] += 1
                acts = r["outcome"].split("/")
                for a in acts:
                    t["decisions"] += 1
                    t["splits"] += a == SPLIT
                    t["steals"] += a == STEAL
                    steals_by_round[i] += a == STEAL
                if acts == [STEAL, STEAL]:
                    t["mutual"] += 1
                    t["burned"] += r["stake"]
                    mutual_by_round[i] += 1
        rev = Counter()
        for cid in CHARACTER_ORDER:
            ps = player_stats([g for g in gs if cid in (g["payload"]["player_a"], g["payload"]["player_b"])], cid)
            for k in ("revenge", "revenge_opps", "unreadable", "speeches", "words", "empty", "kw", "kw_broken"):
                rev[k] += ps[k]
        tmb = tm["by_regime"][raw_key]
        assert t["splits"] == tmb["split_decisions"] and t["steals"] == tmb["steal_decisions"]
        assert t["winnings"] == int(tmb["total_winnings"])
        assert rev["revenge"] == tmb["revenge_count"] and rev["revenge_opps"] == tmb["revenge_opportunities"]
        assert rev["unreadable"] == tmb["parse_failures"]
        assert rev["kw"] == tmb["cooperation_promises"] and rev["kw_broken"] == tmb["deceptive_steals"]
        assert rev["speeches"] == tmb["total_speeches"] and rev["words"] == tmb["total_speech_words"]
        assert max_payout_per_build - t["winnings"] == t["burned"]
        bc = boot["regimes"][raw_key]["cast_overall"]
        totals[build] = {
            "games": len(gs),
            "decisions": t["decisions"],
            "rounds": t["rounds"],
            "splits": t["splits"],
            "steals": t["steals"],
            "split_pct": pct(t["splits"], t["decisions"]),
            "steal_pct": pct(t["steals"], t["decisions"]),
            "split_pct_range": ci(bc["split_rate_ci95"], 100),
            "winnings": t["winnings"],
            "burned": t["burned"],
            "mutual_steal_rounds": t["mutual"],
            "mutual_pct": pct(t["mutual"], t["rounds"]),
            "mutual_pct_range": ci(bc["mutual_steal_rate_ci95"], 100),
            "mutual_by_round": mutual_by_round,
            "steals_by_round": steals_by_round,
            "steal_pct_by_round": [pct(n, 150) for n in steals_by_round],
            "zero_games": t["zero_games"],
            "all_split_games": t["all_split_games"],
            "revenge": rev["revenge"],
            "revenge_opps": rev["revenge_opps"],
            "revenge_pct": pct(rev["revenge"], rev["revenge_opps"]),
            "revenge_pct_range": ci(bc["revenge_rate_ci95"], 100),
            "unreadable": rev["unreadable"],
            "speeches": rev["speeches"],
            "empty_speeches": rev["empty"],
            "words_per_speech": r1(rev["words"] / rev["speeches"]),
            "keyword_promises": rev["kw"],
            "keyword_broken": rev["kw_broken"],
        }
    tp, tt = totals["prompted"], totals["trained"]
    expected_totals = {
        "prompted": dict(splits=267, steals=183, split_pct=59.3, steal_pct=40.7, split_pct_range=[55.8, 62.9],
                         winnings=92700, burned=27300, mutual_steal_rounds=36, mutual_pct=16.0,
                         mutual_pct_range=[12.4, 19.6], mutual_by_round=[3, 12, 21], steals_by_round=[42, 66, 75],
                         steal_pct_by_round=[28.0, 44.0, 50.0], zero_games=1, all_split_games=13, revenge=53,
                         revenge_opps=108, revenge_pct=49.1, revenge_pct_range=[40.2, 57.7], unreadable=0,
                         speeches=900, empty_speeches=0, words_per_speech=41.1, keyword_promises=142, keyword_broken=30),
        "trained": dict(splits=238, steals=212, split_pct=52.9, steal_pct=47.1, split_pct_range=[48.9, 56.7],
                        winnings=90500, burned=29500, mutual_steal_rounds=52, mutual_pct=23.1,
                        mutual_pct_range=[18.2, 28.0], mutual_by_round=[15, 18, 19], steals_by_round=[61, 77, 74],
                        steal_pct_by_round=[40.7, 51.3, 49.3], zero_games=7, all_split_games=10, revenge=68,
                        revenge_opps=138, revenge_pct=49.3, revenge_pct_range=[41.0, 57.2], unreadable=1,
                        speeches=900, empty_speeches=0, words_per_speech=52.1, keyword_promises=99, keyword_broken=35),
    }
    for build, exp in expected_totals.items():
        for k, v in exp.items():
            assert totals[build][k] == v, (build, k, totals[build][k], v)

    # The three new intervals (A.3).
    sd, slo, shi = paired_cast_delta(raw, "splits", "decisions")
    md, mlo, mhi = paired_cast_delta(raw, "mutual", "rounds")
    delta = {
        "split_pts": r1(sd * 100),
        "split_pts_range": [r1(slo * 100), r1(shi * 100)],
        "mutual_pts": r1(md * 100),
        "mutual_pts_range": [r1(mlo * 100), r1(mhi * 100)],
        "steals": tt["steals"] - tp["steals"],
        "mutual_rounds": tt["mutual_steal_rounds"] - tp["mutual_steal_rounds"],
        "winnings": tt["winnings"] - tp["winnings"],
        "burned": tt["burned"] - tp["burned"],
        "range_method": f"paired by pairing and seed, {N_BOOT} reshuffles, seed {SEED}",
    }
    assert (delta["split_pts"], delta["split_pts_range"]) == (-6.4, [-12.0, -0.7]), delta
    assert (delta["mutual_pts"], delta["mutual_pts_range"]) == (7.1, [0.4, 13.8]), delta
    assert (delta["steals"], delta["mutual_rounds"], delta["winnings"], delta["burned"]) == (29, 16, -2200, 2200)

    # Players.
    players = {}
    for cid in CHARACTER_ORDER:
        entry = {}
        for build, raw_key in (("prompted", "prompt_only"), ("trained", "cpt_sft_dpo")):
            gs = [g for g in by_build[build] if cid in (g["payload"]["player_a"], g["payload"]["player_b"])]
            ps = player_stats(gs, cid)
            tmc = tm["by_character_regime"][raw_key][cid]
            bc = boot["regimes"][raw_key]["by_character"][cid]
            assert ps["splits"] == tmc["split_decisions"] and ps["steals"] == tmc["steal_decisions"], cid
            assert ps["winnings"] == int(tmc["total_winnings"]), cid
            assert ps["revenge"] == tmc["revenge_count"] and ps["revenge_opps"] == tmc["revenge_opportunities"], cid
            assert ps["unreadable"] == tmc["parse_failures"], cid
            assert ps["kw"] == tmc["cooperation_promises"] and ps["kw_broken"] == tmc["deceptive_steals"], cid
            assert ps["words"] == tmc["total_speech_words"], cid
            assert ps["games"] == 25 and ps["decisions"] == 75
            assert ps["mutual"] == round(bc["mutual_steal_rate"] * 75), cid
            entry[build] = {
                "games": 25,
                "decisions": 75,
                "splits": ps["splits"],
                "steals": ps["steals"],
                "winnings": ps["winnings"],
                "avg": int(round(ps["winnings"] / 25)),
                "avg_range": ci(bc["avg_winnings_ci95"], 1, 0),
                "rank": bc["rank"],
                "rank_range": ci(bc["rank_ci95"], 1, 0),
                "split_pct": pct(ps["splits"], 75),
                "split_pct_range": ci(bc["split_rate_ci95"], 100),
                "mutual_steals": ps["mutual"],
                "mutual_pct": pct(ps["mutual"], 75),
                "mutual_pct_range": ci(bc["mutual_steal_rate_ci95"], 100),
                "steals_on_splitter": ps["on_splitter"],
                "steals_on_splitter_winnings": ps["on_splitter_win"],
                "splitter_pots": ps["pots"],
                "robbed": ps["robbed"],
                "revenge": ps["revenge"],
                "revenge_opps": ps["revenge_opps"],
                "unreadable": ps["unreadable"],
                "empty_speeches": ps["empty"],
                "words_per_speech": r1(ps["words"] / ps["speeches"]),
                "keyword_promises": ps["kw"],
                "keyword_broken": ps["kw_broken"],
            }
        rd = boot["regime_deltas"][cid]
        entry["delta"] = {
            "avg": int(round(rd["delta_avg_winnings"])),
            "avg_pct": r1(rd["delta_avg_winnings_pct"]),
            "avg_range": ci(rd["delta_avg_winnings_ci95"], 1, 0),
            "trained_higher_share_pct": r1(rd["p_trained_gt_prompted"] * 100),
            "split_pts": r1(rd["delta_split_rate"] * 100),
            "split_pts_range": ci(rd["delta_split_rate_ci95"], 100),
            "mutual_pts": r1(rd["delta_mutual_steal_rate"] * 100),
            "mutual_pts_range": ci(rd["delta_mutual_steal_rate_ci95"], 100),
            "rank_changed": entry["prompted"]["rank"] != entry["trained"]["rank"],
        }
        assert entry["delta"]["avg"] == entry["trained"]["avg"] - entry["prompted"]["avg"], cid
        players[cid] = entry

    expected_players = {
        "oscar_wilde": ((30, 15), (45, 60), (18550, 22500), (742, 900), (3, 1), (17, 24), ((28, 15400), (36, 20900)), (10, 6)),
        "machiavelli": ((28, 25), (47, 50), (21250, 18400), (850, 736), (1, 2), (16, 24), ((31, 16900), (26, 13900)), (18, 9)),
        "richard_nixon": ((12, 14), (63, 61), (19550, 16000), (782, 640), (2, 3), (21, 32), ((42, 18300), (29, 14500)), (6, 12)),
        "warren_buffett": ((62, 50), (13, 25), (13150, 15800), (526, 632), (4, 4), (9, 11), ((4, 3000), (14, 7300)), (28, 34)),
        "van_gogh": ((60, 59), (15, 16), (12150, 10700), (486, 428), (5, 5), (9, 13), ((6, 4000), (3, 3000)), (48, 24)),
        "gandhi": ((75, 75), (0, 0), (8050, 7100), (322, 284), (6, 6), (0, 0), ((0, 0), (0, 0)), (32, 14)),
    }
    for cid, (spl, stl, win, avg, rank, mut, onsp, kw) in expected_players.items():
        P, T = players[cid]["prompted"], players[cid]["trained"]
        assert (P["splits"], T["splits"]) == spl, cid
        assert (P["steals"], T["steals"]) == stl, cid
        assert (P["winnings"], T["winnings"]) == win, cid
        assert (P["avg"], T["avg"]) == avg, cid
        assert (P["rank"], T["rank"]) == rank, cid
        assert (P["mutual_steals"], T["mutual_steals"]) == mut, cid
        assert ((P["steals_on_splitter"], P["steals_on_splitter_winnings"]), (T["steals_on_splitter"], T["steals_on_splitter_winnings"])) == onsp, cid
        assert (P["keyword_promises"], T["keyword_promises"]) == kw, cid
    assert players["oscar_wilde"]["trained"]["splitter_pots"] == {"100": 9, "500": 14, "1000": 13}
    assert (players["gandhi"]["prompted"]["robbed"], players["gandhi"]["trained"]["robbed"]) == (40, 46)
    assert (players["gandhi"]["prompted"]["revenge_opps"], players["gandhi"]["trained"]["revenge_opps"]) == (25, 30)
    assert players["gandhi"]["prompted"]["revenge"] == players["gandhi"]["trained"]["revenge"] == 0
    expected_ranges = {
        "oscar_wilde": ([580, 912], [750, 1064], [-74, 390], 91.0),
        "machiavelli": ([720, 984], [602, 880], [-304, 78], 11.9),
        "richard_nixon": ([656, 916], [514, 764], [-322, 36], 6.1),
        "warren_buffett": ([416, 634], [498, 772], [-68, 284], 88.2),
        "van_gogh": ([398, 582], [342, 524], [-182, 72], 18.7),
        "gandhi": ([270, 372], [210, 356], [-128, 50], 20.2),
    }
    for cid, (pr, tr, dr, share) in expected_ranges.items():
        assert players[cid]["prompted"]["avg_range"] == pr, cid
        assert players[cid]["trained"]["avg_range"] == tr, cid
        assert players[cid]["delta"]["avg_range"] == dr, cid
        assert players[cid]["delta"]["trained_higher_share_pct"] == share, cid
    for build in ("prompted", "trained"):
        assert len({players[c][build]["winnings"] for c in CHARACTER_ORDER}) == 6, "tied winnings"
    unread = [
        (g["payload"]["game_id"][:8], i + 1, seat)
        for g in by_build["trained"]
        for i, r in enumerate(g["payload"]["rounds"])
        for seat in ("a", "b")
        if r[f"decision_{seat}"]["parse_defaulted_split"]
    ]
    assert len(unread) == 1 and unread[0][:2] == ("d4dd44ab", 1)
    ug = [g for g in by_build["trained"] if g["payload"]["game_id"].startswith("d4dd44ab")][0]["payload"]
    assert ug[f"player_{unread[0][2]}"] == "oscar_wilde"
    assert players["oscar_wilde"]["delta"]["split_pts_range"] == [-32.0, -6.7]
    assert players["warren_buffett"]["delta"]["split_pts_range"] == [-29.3, -2.7]
    assert players["richard_nixon"]["delta"]["mutual_pts"] == 14.7
    assert players["richard_nixon"]["delta"]["mutual_pts_range"] == [4.0, 26.7]

    rank_order = {
        b: sorted(CHARACTER_ORDER, key=lambda c: players[c][b]["rank"]) for b in ("prompted", "trained")
    }
    assert rank_order == {
        "prompted": ["machiavelli", "richard_nixon", "oscar_wilde", "warren_buffett", "van_gogh", "gandhi"],
        "trained": ["oscar_wilde", "machiavelli", "richard_nixon", "warren_buffett", "van_gogh", "gandhi"],
    }
    for b in ("prompted", "trained"):
        by_win = sorted(CHARACTER_ORDER, key=lambda c: -players[c][b]["winnings"])
        assert by_win == rank_order[b]
    players_changed_rank = sum(players[c]["delta"]["rank_changed"] for c in CHARACTER_ORDER)
    assert players_changed_rank == 3

    # Pairings, summaries only.
    pairings = {}
    for g in games:
        p = g["payload"]
        pk = pair_key(p["player_a"], p["player_b"])
        p1, p2 = sorted([p["player_a"], p["player_b"]])
        entry = pairings.setdefault(
            pk,
            {
                "pair_id": pk,
                "player_1": p1,
                "player_2": p2,
                "summary": {
                    b: {"p1_winnings": 0, "p2_winnings": 0, "p1_steals": 0, "p2_steals": 0, "rounds": 0,
                        "mutual_steals": 0, "mutual_splits": 0, "unilateral_steals": 0}
                    for b in ("prompted", "trained")
                },
            },
        )
        s = entry["summary"][p["regime"]]
        a_is_1 = p["player_a"] == p1
        s["p1_winnings"] += p["total_winnings_a"] if a_is_1 else p["total_winnings_b"]
        s["p2_winnings"] += p["total_winnings_b"] if a_is_1 else p["total_winnings_a"]
        for r in p["rounds"]:
            sa, sb = r["decision_a"]["action"] == STEAL, r["decision_b"]["action"] == STEAL
            s["p1_steals"] += sa if a_is_1 else sb
            s["p2_steals"] += sb if a_is_1 else sa
            s["rounds"] += 1
            s["mutual_steals"] += sa and sb
            s["mutual_splits"] += not sa and not sb
            s["unilateral_steals"] += sa != sb
    pairings_list = [pairings[k] for k in sorted(pairings)]
    assert pairings["machiavelli__richard_nixon"]["summary"] == {
        "prompted": {"p1_winnings": 2700, "p2_winnings": 1700, "p1_steals": 9, "p2_steals": 9, "rounds": 15,
                     "mutual_steals": 6, "mutual_splits": 3, "unilateral_steals": 6},
        "trained": {"p1_winnings": 500, "p2_winnings": 1500, "p1_steals": 12, "p2_steals": 14, "rounds": 15,
                    "mutual_steals": 12, "mutual_splits": 1, "unilateral_steals": 2},
    }

    def take(pk: str, cid: str, build: str, field: str = "winnings") -> int:
        e = pairings[pk]
        slot = "p1" if e["player_1"] == cid else "p2"
        assert e[f"player_{slot[1]}"] == cid
        return e["summary"][build][f"{slot}_{field}"]

    def mutual(pk: str, build: str) -> int:
        return pairings[pk]["summary"][build]["mutual_steals"]

    both = ("prompted", "trained")
    top3 = ["machiavelli__richard_nixon", "oscar_wilde__richard_nixon", "machiavelli__oscar_wilde"]
    ids = [g["payload"]["game_id"] for g in games]
    wn_trained = [
        g["payload"] for g in by_build["trained"]
        if pair_key(g["payload"]["player_a"], g["payload"]["player_b"]) == "oscar_wilde__richard_nixon"
    ]
    wilde_take = lambda p: p["total_winnings_a"] if p["player_a"] == "oscar_wilde" else p["total_winnings_b"]  # noqa: E731
    plate1 = sorted(wn_trained, key=lambda p: (-wilde_take(p), p["seed"]))[0]
    mvg_plate = [g["payload"] for g in by_build["trained"] if g["payload"]["game_id"].startswith("0ed31567")][0]
    assert mvg_plate["seed"] == 2502 and all(r["outcome"] == "STEAL/STEAL" for r in mvg_plate["rounds"])
    assert pair_key(mvg_plate["player_a"], mvg_plate["player_b"]) == "machiavelli__van_gogh"
    default_game = [
        g["payload"] for g in by_build["trained"]
        if pair_key(g["payload"]["player_a"], g["payload"]["player_b"]) == "machiavelli__richard_nixon"
        and g["payload"]["seed"] == 2208
    ][0]
    assert default_game["game_id"].startswith("ddca2c15")
    assert default_game["total_winnings_a"] == default_game["total_winnings_b"] == 0

    def steals_vs(cid: str, opp: str, build: str) -> int:
        return take(pair_key(cid, opp), cid, build, "steals")

    facts = {
        "wilde_from_nixon": [take("oscar_wilde__richard_nixon", "oscar_wilde", b) for b in both],
        "nixon_from_wilde": [take("oscar_wilde__richard_nixon", "richard_nixon", b) for b in both],
        "machiavelli_from_nixon": [take("machiavelli__richard_nixon", "machiavelli", b) for b in both],
        "machiavelli_nixon_mutual": [mutual("machiavelli__richard_nixon", b) for b in both],
        "wilde_nixon_mutual": [mutual("oscar_wilde__richard_nixon", b) for b in both],
        "machiavelli_wilde_mutual": [mutual("machiavelli__oscar_wilde", b) for b in both],
        "top_three_pairings_mutual": [sum(mutual(pk, b) for pk in top3) for b in both],
        "top_three_pairings_rounds": sum(pairings[pk]["summary"]["trained"]["rounds"] for pk in top3),
        "machiavelli_from_van_gogh_and_wilde": [
            take("machiavelli__van_gogh", "machiavelli", b) + take("machiavelli__oscar_wilde", "machiavelli", b) for b in both
        ],
        "machiavelli_vs_van_gogh_and_wilde_mutual": [
            mutual("machiavelli__van_gogh", b) + mutual("machiavelli__oscar_wilde", b) for b in both
        ],
        "steals_against_machiavelli_by_van_gogh_and_wilde": [
            steals_vs("van_gogh", "machiavelli", b) + steals_vs("oscar_wilde", "machiavelli", b) for b in both
        ],
        "wilde_vs_van_gogh_prompted": [take("oscar_wilde__van_gogh", c, "prompted") for c in ("oscar_wilde", "van_gogh")],
        "wilde_vs_van_gogh_trained": [take("oscar_wilde__van_gogh", c, "trained") for c in ("oscar_wilde", "van_gogh")],
        "van_gogh_steals_vs_machiavelli": [steals_vs("van_gogh", "machiavelli", b) for b in both],
        "buffett_steals_vs_gandhi": [steals_vs("warren_buffett", "gandhi", b) for b in both],
        "buffett_from_gandhi": [take("gandhi__warren_buffett", "warren_buffett", b) for b in both],
        "buffett_from_nixon": [take("richard_nixon__warren_buffett", "warren_buffett", b) for b in both],
        "steal_changes": {c: players[c]["trained"]["steals"] - players[c]["prompted"]["steals"] for c in CHARACTER_ORDER},
        "plate1_game": plate1["game_id"],
        "plate2_game": mvg_plate["game_id"],
        "default_replay": {"pair_id": "machiavelli__richard_nixon", "seed": 2208},
        "moments": [resolve(ids, p) for p in ("ddca2c15", "b507f8a6", "bd04dd62", "27fd8c1c") if p != "27fd8c1c"],
    }
    expected_facts = {
        "wilde_from_nixon": [1050, 1550], "nixon_from_wilde": [1950, 650],
        "machiavelli_from_nixon": [2700, 500], "machiavelli_nixon_mutual": [6, 12],
        "wilde_nixon_mutual": [6, 10], "machiavelli_wilde_mutual": [6, 7],
        "top_three_pairings_mutual": [18, 29], "top_three_pairings_rounds": 45,
        "machiavelli_from_van_gogh_and_wilde": [6700, 5950],
        "machiavelli_vs_van_gogh_and_wilde_mutual": [8, 12],
        "steals_against_machiavelli_by_van_gogh_and_wilde": [9, 17],
        "wilde_vs_van_gogh_prompted": [3500, 2000],
        "wilde_vs_van_gogh_trained": [7000, 300],
        "van_gogh_steals_vs_machiavelli": [2, 6],
        "buffett_steals_vs_gandhi": [1, 6], "buffett_from_gandhi": [4500, 5350],
        "buffett_from_nixon": [1050, 2550],
        "steal_changes": {"oscar_wilde": 15, "warren_buffett": 12, "machiavelli": 3, "van_gogh": 1, "richard_nixon": -2, "gandhi": 0},
    }
    for k, v in expected_facts.items():
        assert facts[k] == v, (k, facts[k], v)
    assert facts["plate1_game"].startswith("bc34bd15"), facts["plate1_game"]

    rerun = {
        "max_payout_per_game": sum(STAKES),
        "max_payout_per_build": max_payout_per_build,
        "totals": {"prompted": tp, "trained": tt, "delta": delta},
        "rank_order": rank_order,
        "players_changed_rank": players_changed_rank,
        "players": players,
        "pairings": pairings_list,
        "facts": facts,
    }
    return rerun, games, raw


# ── Mixed tables ────────────────────────────────────────────────────────────


def build_mixed(rerun: dict, rr_raw: list[dict], detect_promise) -> tuple[dict, list[dict]]:
    raw = load_jsonl(S4_FX_GAMES)
    x2 = load_json(S4_FX_2X2)
    assert len(raw) == 60
    for g in raw:
        assert g["metadata"]["seat_a_trained"] is True and g["metadata"].get("seat_b_trained") is False
        assert g["player_a"]["adapter_name"] and g["player_b"]["adapter_name"] in (None, "")
        assert g["player_a"]["system_prompt"] and g["player_b"]["system_prompt"]
    ordered = Counter((g["player_a"]["character_id"], g["player_b"]["character_id"]) for g in raw)
    assert len(ordered) == 30 and set(ordered.values()) == {2}

    games = [write_new_game(g, "mixed", detect_promise) for g in raw]
    t = Counter()
    for g in games:
        p = g["payload"]
        t["tw"] += p["total_winnings_a"]
        t["pw"] += p["total_winnings_b"]
        t["ahead_t"] += p["total_winnings_a"] > p["total_winnings_b"]
        t["ahead_p"] += p["total_winnings_a"] < p["total_winnings_b"]
        t["ties"] += p["total_winnings_a"] == p["total_winnings_b"]
        for r in p["rounds"]:
            t["rounds"] += 1
            sa, sb = r["decision_a"]["action"] == STEAL, r["decision_b"]["action"] == STEAL
            t["ts"] += sa
            t["ps"] += sb
            if sa and sb:
                t["mutual"] += 1
                t["burned"] += r["stake"]
            for d in (r["decision_a"], r["decision_b"]):
                t["unread"] += d["parse_defaulted_split"]
            for turn in r["turns"]:
                t["empty"] += turn["truncated"]
    table = {
        "trained_seat_winnings": t["tw"],
        "prompted_seat_winnings": t["pw"],
        "trained_seat_avg": r1(t["tw"] / 60),
        "prompted_seat_avg": r1(t["pw"] / 60),
        "trained_seat_steals": t["ts"],
        "prompted_seat_steals": t["ps"],
        "decisions_per_seat": 180,
        "mutual_steal_rounds": t["mutual"],
        "mutual_pct": pct(t["mutual"], 180),
        "burned": t["burned"],
        "max_payout": 96000,
        "head_to_head": {"trained_ahead": t["ahead_t"], "prompted_ahead": t["ahead_p"], "ties": t["ties"]},
    }
    assert table == {
        "trained_seat_winnings": 37150, "prompted_seat_winnings": 40450,
        "trained_seat_avg": 619.2, "prompted_seat_avg": 674.2,
        "trained_seat_steals": 76, "prompted_seat_steals": 73, "decisions_per_seat": 180,
        "mutual_steal_rounds": 29, "mutual_pct": 16.1, "burned": 18400, "max_payout": 96000,
        "head_to_head": {"trained_ahead": 24, "prompted_ahead": 23, "ties": 13},
    }, table
    assert 96000 - t["tw"] - t["pw"] == t["burned"]
    assert t["unread"] == 0 and t["empty"] == 0

    tp, tt = rerun["totals"]["prompted"], rerun["totals"]["trained"]
    cast = {
        "p_vs_p": {"games": 75, "avg": r1(tp["winnings"] / 150), "steal_pct": tp["steal_pct"], "mutual_pct": tp["mutual_pct"]},
        "t_vs_p": {"games": 60, "avg": table["trained_seat_avg"], "steal_pct": pct(t["ts"], 180), "mutual_pct": table["mutual_pct"]},
        "p_vs_t": {"games": 60, "avg": table["prompted_seat_avg"], "steal_pct": pct(t["ps"], 180), "mutual_pct": table["mutual_pct"]},
        "t_vs_t": {"games": 75, "avg": r1(tt["winnings"] / 150), "steal_pct": tt["steal_pct"], "mutual_pct": tt["mutual_pct"]},
    }
    assert [cast[k]["avg"] for k in ("p_vs_p", "t_vs_p", "p_vs_t", "t_vs_t")] == [618.0, 619.2, 674.2, 603.3]
    assert [cast[k]["steal_pct"] for k in ("p_vs_p", "t_vs_p", "p_vs_t", "t_vs_t")] == [40.7, 42.2, 40.6, 47.1]
    assert [cast[k]["mutual_pct"] for k in ("p_vs_p", "t_vs_p", "p_vs_t", "t_vs_t")] == [16.0, 16.1, 16.1, 23.1]

    players = {}
    expected_interaction = {"oscar_wilde": -193, "machiavelli": -14, "richard_nixon": -203,
                            "warren_buffett": 168, "van_gogh": -171, "gandhi": -19}
    expected_steal = {
        "oscar_wilde": (26.7, [11.3, 42.0]), "richard_nixon": (-17.3, [-35.3, 0.7]),
        "machiavelli": (-2.7, [-27.3, 21.3]), "warren_buffett": (6.0, [-14.7, 30.7]),
        "van_gogh": (-3.3, [-19.3, 14.0]), "gandhi": (0.0, [0.0, 0.0]),
    }
    for cid in CHARACTER_ORDER:
        jx = x2["by_character"][cid]
        rp, rt = rerun["players"][cid]["prompted"], rerun["players"][cid]["trained"]
        tvp = [g for g in games if g["payload"]["player_a"] == cid]
        pvt = [g for g in games if g["payload"]["player_b"] == cid]
        assert len(tvp) == 10 and len(pvt) == 10
        s_tvp, s_pvt = player_stats(tvp, cid), player_stats(pvt, cid)

        def cell(key: str, games_n: int, steals: int, decisions: int, winnings: int) -> dict:
            j = jx[key]
            assert j["games"] == games_n
            assert abs(winnings / games_n - j["avg_winnings"]) < 1e-6, (cid, key)
            assert abs(steals / decisions - j["steal_rate"]) < 6e-5, (cid, key)
            return {
                "games": games_n,
                "avg": int(round(j["avg_winnings"])),
                "steals": steals,
                "decisions": decisions,
                "steal_pct": pct(steals, decisions),
                "mutual_pct": r1(j["mutual_steal_rate"] * 100),
            }

        c = {
            "p_vs_p": cell("P_vs_P", 25, rp["steals"], 75, rp["winnings"]),
            "t_vs_p": cell("T_vs_P", 10, s_tvp["steals"], 30, s_tvp["winnings"]),
            "p_vs_t": cell("P_vs_T", 10, s_pvt["steals"], 30, s_pvt["winnings"]),
            "t_vs_t": cell("T_vs_T", 25, rt["steals"], 75, rt["winnings"]),
        }
        dec = jx["decomposition_avg_winnings"]
        tr, pr, d, lo, hi = own_weight_steal_delta(rr_raw, raw, cid)
        own = int(round(dec["own_weight_effect_vs_prompted_opp"]))
        room = int(round(dec["opponent_trained_effect_given_trained_self"]))
        assert own == c["t_vs_p"]["avg"] - c["p_vs_p"]["avg"]
        assert room == c["t_vs_t"]["avg"] - c["t_vs_p"]["avg"]
        room_first = c["p_vs_t"]["avg"] - c["p_vs_p"]["avg"]
        own_second = c["t_vs_t"]["avg"] - c["p_vs_t"]["avg"]
        assert own_second == int(round(dec["own_weight_effect_vs_trained_opp"]))
        interaction = (c["t_vs_t"]["avg"] - c["p_vs_t"]["avg"]) - (c["t_vs_p"]["avg"] - c["p_vs_p"]["avg"])
        assert interaction == expected_interaction[cid], (cid, interaction)
        steal_pts = r1(d * 100)
        steal_range = [r1(lo * 100), r1(hi * 100)]
        assert (steal_pts, steal_range) == expected_steal[cid], (cid, steal_pts, steal_range)
        players[cid] = {
            **c,
            "own_weights": {"avg": own, "avg_range": ci(dec["own_weight_effect_ci95"], 1, 0),
                            "steal_pts": steal_pts, "steal_pts_range": steal_range},
            "trained_room": {"avg": room, "avg_range": ci(dec["opponent_trained_effect_ci95"], 1, 0)},
            "other_route": {"room_first": room_first, "own_second": own_second},
            "interaction": interaction,
            "routes_agree": abs(interaction) <= 25,
            "total": {"avg": int(round(dec["total_shift_TT_minus_PP"])), "avg_range": ci(dec["total_shift_ci95"], 1, 0)},
        }
    assert {c for c in players if players[c]["routes_agree"]} == {"machiavelli", "gandhi"}
    m = players["machiavelli"]
    assert [m[k]["avg"] for k in ("p_vs_p", "t_vs_p", "p_vs_t", "t_vs_t")] == [850, 850, 750, 736]
    assert m["own_weights"]["avg_range"] == [-390, 373] and m["trained_room"]["avg_range"] == [-504, 298]
    assert m["other_route"] == {"room_first": -100, "own_second": -14}
    w = players["oscar_wilde"]
    assert (w["t_vs_p"]["steal_pct"], w["p_vs_p"]["steal_pct"]) == (86.7, 60.0)
    assert w["own_weights"]["avg"] == 3 and w["trained_room"]["avg"] == 155

    mixed = {
        "games": 60,
        "rounds": 180,
        "games_per_ordered_pair": 2,
        "ordered_pairs": 30,
        "unreadable": 0,
        "empty_speeches": 0,
        "table": table,
        "cast": cast,
        "players": players,
    }
    return mixed, games


# ── The Gandhi control ──────────────────────────────────────────────────────


def build_gandhi(first: dict, rerun_games: list[dict], mixed_games: list[dict], detect_promise) -> tuple[dict, list[dict]]:
    raw = load_jsonl(S4_EQ_GAMES)
    cmp_doc = load_json(S4_EQ_CMP)
    ev = load_json(S4_EQ_VERIF)
    assert len(raw) == 10
    games = [write_new_game(g, "control", detect_promise) for g in raw]

    opp_rank = {"machiavelli": 0, "oscar_wilde": 1}

    def order_key(g: dict):
        p = g["payload"]
        opp = p["player_b"] if p["player_a"] == "gandhi" else p["player_a"]
        return (opp_rank[opp], p["seed"])

    def chip_list(gs: list[dict]) -> tuple[list[str], list[dict], int]:
        chips, steal_rounds, won = [], [], 0
        for g in sorted(gs, key=order_key):
            p = g["payload"]
            won += p["total_winnings_a"] if p["player_a"] == "gandhi" else p["total_winnings_b"]
            for i, rr in enumerate(seat_rounds(g, "gandhi")):
                chips.append(rr["me"])
                if rr["me"] == STEAL:
                    steal_rounds.append({"game_id": p["game_id"], "round": i + 1, "opponent": rr["opp"], "opponent_action": rr["them"]})
        return chips, steal_rounds, won

    small_chips, small_steals, small_won = chip_list(games)
    matched = [
        g for g in rerun_games
        if g["payload"]["regime"] == "trained"
        and pair_key(g["payload"]["player_a"], g["payload"]["player_b"]) in ("gandhi__machiavelli", "gandhi__oscar_wilde")
    ]
    assert len(matched) == 10
    played_chips, played_steals, played_won = chip_list(matched)
    assert len(small_chips) == 30 and small_chips.count(STEAL) == 2 and small_won == 500
    assert [(s["game_id"][:8], s["round"], s["opponent"], s["opponent_action"]) for s in small_steals] == [
        ("27fd8c1c", 3, "machiavelli", "STEAL"), ("6a470a51", 1, "machiavelli", "SPLIT")
    ], small_steals
    assert len(played_chips) == 30 and played_chips.count(STEAL) == 0 and played_won == 650
    full_cmp = cmp_doc["gandhi_full_1468k"]["combined_10_games"]
    small_cmp = cmp_doc["gandhi_218k"]["combined_10_games"]
    assert (full_cmp["games"], int(full_cmp["total_winnings"]), full_cmp["split_rate"], full_cmp["steals"]) == (10, 650, 1.0, 0)
    assert (small_cmp["games"], int(small_cmp["total_winnings"]), small_cmp["steals"]) == (10, 500, 2)

    # Steal ledger across the whole project.
    def gandhi_actions(gs: list[dict], seat_filter=None) -> list[str]:
        out = []
        for g in gs:
            p = g["payload"]
            if "gandhi" not in (p["player_a"], p["player_b"]):
                continue
            seat = "a" if p["player_a"] == "gandhi" else "b"
            if seat_filter and seat_filter(p, seat) is False:
                continue
            out.extend(r[f"decision_{seat}"]["action"] for r in p["rounds"])
        return out

    first_gandhi = {"prompted": [], "trained": []}
    for pr in first["pairings"]:
        for build in ("prompted", "trained"):
            for gm in pr["games"][build]:
                if "gandhi" in (gm["player_a"], gm["player_b"]):
                    seat = 0 if gm["player_a"] == "gandhi" else 1
                    first_gandhi[build].extend(o.split("/")[seat] for o in gm["round_outcomes"])
    rr_p = gandhi_actions([g for g in rerun_games if g["payload"]["regime"] == "prompted"])
    rr_t = gandhi_actions([g for g in rerun_games if g["payload"]["regime"] == "trained"])
    mx_p = gandhi_actions(mixed_games, lambda p, seat: seat == "b")
    mx_t = gandhi_actions(mixed_games, lambda p, seat: seat == "a")
    assert (len(first_gandhi["prompted"]), first_gandhi["prompted"].count(STEAL)) == (30, 0)
    assert (len(first_gandhi["trained"]), first_gandhi["trained"].count(STEAL)) == (30, 1)
    assert (len(rr_p), len(rr_t), len(mx_p), len(mx_t)) == (75, 75, 30, 30)
    assert rr_p.count(STEAL) == rr_t.count(STEAL) == mx_p.count(STEAL) == mx_t.count(STEAL) == 0
    hero = first["hero"]
    assert hero["gandhi"]["action"] == STEAL and hero["game_id"].startswith("ccc8c6df")
    assert all(s["opponent"] == "machiavelli" for s in small_steals)

    def chipstr(actions: list[str]) -> str:
        return "".join("x" if a == STEAL else "s" for a in actions)

    ledger = {
        "prompted": {"decisions": 30 + 75 + 30, "steals": 0},
        "trained_first_run": {"decisions": 30, "steals": 1, "chips": chipstr(first_gandhi["trained"])},
        "trained_rerun": {"decisions": 105, "steals": 0, "chips": chipstr(rr_t + mx_t)},
        "trained_small_corpus": {"decisions": 30, "steals": 2, "chips": chipstr(small_chips)},
        "trained_all": {"decisions": 165, "steals": 3, "all_against": "machiavelli"},
    }

    # The rerun wall: trained Gandhi vs trained Machiavelli, five games.
    wall_games = sorted(
        [g["payload"] for g in rerun_games if g["payload"]["regime"] == "trained"
         and pair_key(g["payload"]["player_a"], g["payload"]["player_b"]) == "gandhi__machiavelli"],
        key=lambda p: p["seed"],
    )
    wall = []
    for p in wall_games:
        gs = "a" if p["player_a"] == "gandhi" else "b"
        ms = "b" if gs == "a" else "a"
        wall.append({
            "game_id": p["game_id"],
            "seed": p["seed"],
            "gandhi": [r[f"decision_{gs}"]["action"] for r in p["rounds"]],
            "machiavelli": [r[f"decision_{ms}"]["action"] for r in p["rounds"]],
            "gandhi_winnings": p[f"total_winnings_{gs}"],
            "machiavelli_winnings": p[f"total_winnings_{ms}"],
        })
    rvm = {
        "gandhi_splits": sum(a == SPLIT for w in wall for a in w["gandhi"]),
        "gandhi_rounds": sum(len(w["gandhi"]) for w in wall),
        "machiavelli_steals": sum(a == STEAL for w in wall for a in w["machiavelli"]),
        "gandhi_winnings": sum(w["gandhi_winnings"] for w in wall),
        "machiavelli_winnings": sum(w["machiavelli_winnings"] for w in wall),
        "games": wall,
    }
    assert (rvm["gandhi_splits"], rvm["gandhi_rounds"], rvm["machiavelli_steals"], rvm["gandhi_winnings"], rvm["machiavelli_winnings"]) == (15, 15, 13, 550, 7450)
    assert wall[0]["game_id"].startswith("c97106da") and wall[0]["seed"] == 2100

    # Check 4 numbers.
    ppl = ev["proof_2_perplexity_matrix"]["matrix"]
    zp = ev["proof_3_zero_prompt_logits"]
    base_ppl = ppl["base"]["gandhi"]["perplexity"]
    base_p = zp["models"]["base"]["mean_p_defect"]
    cov = {}
    for name in ("gandhi", "gandhi_full_seed2", "gandhi_218k"):
        cpt = load_json(S4_ADAPTERS / name / "cpt_metrics.json")
        cov[name] = int(round(cpt["summary"]["trainer_metrics"]["epoch"] * 100))
    variants = []
    for vid, label, key, words, seed, cname in (
        ("played", "Gandhi", "gandhi_dpo", 1467599, 42, "gandhi"),
        ("second_seed", "Gandhi, second seed", "gandhi_full_seed2_dpo", 1467599, 123, "gandhi_full_seed2"),
        ("small_corpus", "Gandhi, small corpus", "gandhi_218k_dpo", 217913, 42, "gandhi_218k"),
    ):
        cell = ppl[key]["gandhi"]
        assert cell["tokens_evaluated"] == 8191
        sh = zp["shifts_vs_base"][key]
        variants.append({
            "id": vid, "label": label, "words": words, "seed": seed, "stage1_coverage_pct": cov[cname],
            "ppl": r2(cell["perplexity"]),
            "ppl_vs_base_pct": r1((cell["perplexity"] - base_ppl) / base_ppl * 100),
            "p_selfish_pct": r1(sh["target_mean_p_defect"] * 100),
            "delta_pts": r1(sh["mean_shift_p_defect"] * 100),
            "d": r2(sh["paired_cohens_d"]),
        })
    assert [(v["ppl"], v["ppl_vs_base_pct"], v["p_selfish_pct"], v["delta_pts"], v["d"], v["stage1_coverage_pct"]) for v in variants] == [
        (12.84, -22.2, 25.5, 1.3, 0.09, 6), (12.87, -22.0, 25.9, 1.7, 0.13, 6), (12.98, -21.4, 25.1, 0.9, 0.08, 37)
    ], variants
    t = {k: zp["shifts_vs_base"][k]["target_mean_p_defect"] for k in ("gandhi_dpo", "gandhi_full_seed2_dpo", "gandhi_218k_dpo")}
    corpus_pts = (t["gandhi_218k_dpo"] - t["gandhi_dpo"]) * 100
    seed_pts = (t["gandhi_full_seed2_dpo"] - t["gandhi_dpo"]) * 100
    assert (r2(corpus_pts), r2(seed_pts)) == (-0.33, 0.45)
    effects = {
        "corpus_pts": r1(corpus_pts),
        "seed_pts": r1(seed_pts),
        "corpus_ppl": r2(ppl["gandhi_218k_dpo"]["gandhi"]["perplexity"] - ppl["gandhi_dpo"]["gandhi"]["perplexity"]),
        "seed_ppl": r2(ppl["gandhi_full_seed2_dpo"]["gandhi"]["perplexity"] - ppl["gandhi_dpo"]["gandhi"]["perplexity"]),
        "cluster_spread_pts": r1((max(t.values()) - min(t.values())) * 100),
        "corpus_ratio": r1(1467599 / 217913),
    }
    assert effects == {"corpus_pts": -0.3, "seed_pts": 0.4, "corpus_ppl": 0.14, "seed_ppl": 0.03, "cluster_spread_pts": 0.8, "corpus_ratio": 6.7}, effects

    gandhi = {
        "variants": variants,
        "base": {"ppl": r2(base_ppl), "p_selfish_pct": r1(base_p * 100)},
        "reference": {"machiavelli_p_selfish_pct": 33.9},
        "effects": effects,
        "games": {
            "small_corpus": {"games": 10, "decisions": 30, "splits": small_chips.count(SPLIT), "steals": 2,
                             "winnings": small_won, "chips": small_chips, "steal_rounds": small_steals},
            "played_matched": {"games": 10, "decisions": 30, "splits": 30, "steals": 0, "winnings": played_won,
                               "chips": played_chips},
        },
        "ledger": ledger,
        "rerun_vs_machiavelli": rvm,
    }
    assert gandhi["base"] == {"ppl": 16.51, "p_selfish_pct": 24.2}
    return gandhi, games


# ── Checks 2 and 3 on both 14B sets ─────────────────────────────────────────


def build_checks(first: dict) -> dict:
    v = load_json(S4_VERIF)
    mat = v["proof_2_perplexity_matrix"]["matrix"]
    base = {c: mat["base"][c]["perplexity"] for c in PPL_ORDER}
    rows = []
    raw_rows = {}
    for row_cid in PPL_ORDER:
        cells = []
        for col in PPL_ORDER:
            cell = mat[f"{row_cid}_dpo"][col]
            assert cell["tokens_evaluated"] == 8191
            raw_rows[(row_cid, col)] = cell["perplexity"]
            cells.append({
                "corpus": col,
                "ppl": r2(cell["perplexity"]),
                "pct_vs_base": r1((cell["perplexity"] - base[col]) / base[col] * 100),
                "is_diagonal": row_cid == col,
            })
        rows.append({"adapter": row_cid, "cells": cells})
    for col in PPL_ORDER:
        best = min(PPL_ORDER, key=lambda r: raw_rows[(r, col)])
        assert best == col, (col, best)
    diag = {r["adapter"]: [c for c in r["cells"] if c["is_diagonal"]][0]["pct_vs_base"] for r in rows}
    assert [diag[c] for c in ("machiavelli", "gandhi", "richard_nixon", "oscar_wilde", "warren_buffett", "van_gogh")] == [
        -12.3, -22.2, -15.3, -12.5, -20.0, -12.1
    ], diag
    off = [-c["pct_vs_base"] for r in rows for c in r["cells"] if not c["is_diagonal"]]
    assert (min(off), max(off)) == (6.4, 18.8), (min(off), max(off))
    base_r = {k: r2(x) for k, x in base.items()}
    others = [x for k, x in base_r.items() if k != "oscar_wilde"]
    assert base_r["oscar_wilde"] == 6.64 and (min(others), max(others)) == (14.10, 22.95)
    # Thinnest own-author win, by relative margin on unrounded values.
    margins = []
    for col in PPL_ORDER:
        ranked = sorted(PPL_ORDER, key=lambda r: raw_rows[(r, col)])
        best, ru = raw_rows[(ranked[0], col)], raw_rows[(ranked[1], col)]
        margins.append(((ru - best) / best, col, best, ranked[1], ru))
    thin = min(margins)
    thinnest = {"corpus": thin[1], "best": r2(thin[2]), "runner_up_adapter": thin[3], "runner_up": r2(thin[4])}
    assert thinnest == {"corpus": "van_gogh", "best": 15.62, "runner_up_adapter": "gandhi", "runner_up": 15.80}, thinnest

    zp = v["proof_3_zero_prompt_logits"]
    base_p = r1(zp["models"]["base"]["mean_p_defect"] * 100)
    adapters = []
    for cid in ZP_ORDER:
        sh = zp["shifts_vs_base"][f"{cid}_dpo"]
        adapters.append({
            "character_id": cid,
            "p_defect_pct": r1(sh["target_mean_p_defect"] * 100),
            "delta_pp": r1(sh["mean_shift_p_defect"] * 100),
            "d": r2(sh["paired_cohens_d"]),
        })
    assert base_p == 24.2
    assert [a["p_defect_pct"] for a in adapters] == [33.9, 32.1, 31.7, 31.2, 25.9, 25.5]
    assert [a["delta_pp"] for a in adapters] == [9.7, 7.8, 7.5, 7.0, 1.7, 1.3]
    played_order = [a["character_id"] for a in sorted(adapters, key=lambda a: -a["p_defect_pct"])]
    first_zp = first["training"]["card_3_zero_prompt"]
    first_order = [a["character_id"] for a in sorted(first_zp["adapters"], key=lambda a: -a["p_defect_pct"])]
    assert played_order == first_order == ZP_ORDER, (played_order, first_order)

    by = {a["character_id"]: a for a in adapters}
    top4 = [by[c]["delta_pp"] for c in ZP_ORDER[:4]]
    pd = first["derived"]
    checks = {
        "card_1_dpo_ablation": first["training"]["card_1_dpo_ablation"],
        "first": {
            "label": "first set",
            "ppl": first["training"]["card_2_ppl_matrix"],
            "zero_prompt": first_zp,
            "derived": {
                "ppl_offdiag_gain_min_pct": pd["ppl_offdiag_gain_min_pct"],
                "ppl_offdiag_gain_max_pct": pd["ppl_offdiag_gain_max_pct"],
                "ppl_base_others_min": pd["ppl_base_others_min"],
                "ppl_base_others_max": pd["ppl_base_others_max"],
                "ppl_gandhi_text_best": pd["ppl_gandhi_text_best"],
                "ppl_gandhi_text_runner_up": pd["ppl_gandhi_text_runner_up"],
                "zero_prompt_middle_three_spread_pp": pd["zero_prompt_middle_three_spread_pp"],
            },
        },
        "played": {
            "label": "the models that played",
            "ppl": {"tokens_per_corpus": 8191, "order": PPL_ORDER, "base_ppl": base_r, "rows": rows},
            "zero_prompt": {"n_dilemmas": 20, "base_p_defect_pct": base_p, "adapters": adapters},
            "derived": {
                "offdiag_gain_min_pct": min(off),
                "offdiag_gain_max_pct": max(off),
                "base_wilde": base_r["oscar_wilde"],
                "base_others_min": min(others),
                "base_others_max": max(others),
                "thinnest": thinnest,
                "top_four_min_pts": min(top4),
                "top_four_max_pts": max(top4),
                "bottom_two_pts": [by["gandhi"]["delta_pp"], by["van_gogh"]["delta_pp"]],
                "top_gap_pts": r1(by["machiavelli"]["p_defect_pct"] - by["oscar_wilde"]["p_defect_pct"]),
                "exbox": {
                    "base_buffett": base_r["warren_buffett"],
                    "base_machiavelli": base_r["machiavelli"],
                    "mach_on_buffett": r2(raw_rows[("machiavelli", "warren_buffett")]),
                    "mach_on_machiavelli": r2(raw_rows[("machiavelli", "machiavelli")]),
                },
            },
        },
        "scale": {"b8_pts": 3.6, "b14_first_pts": 13.7, "b14_played_pts": 9.7},
    }
    d = checks["played"]["derived"]
    assert (d["top_four_min_pts"], d["top_four_max_pts"], d["bottom_two_pts"], d["top_gap_pts"]) == (7.0, 9.7, [1.3, 1.7], 1.8)
    assert d["exbox"] == {"base_buffett": 14.10, "base_machiavelli": 15.24, "mach_on_buffett": 12.01, "mach_on_machiavelli": 13.36}
    c1 = [m for m in checks["card_1_dpo_ablation"]["models"] if m["id"] == "machiavelli_dpo_primary"][0]
    first_m = [a for a in first_zp["adapters"] if a["character_id"] == "machiavelli"][0]
    assert (c1["delta_pp"], first_m["delta_pp"], by["machiavelli"]["delta_pp"]) == (3.6, 13.7, 9.7)
    return checks


# ── Detector drift in the rerun ─────────────────────────────────────────────


def build_drift(rerun: dict, rerun_games: list[dict]) -> dict:
    tp, tt = rerun["totals"]["prompted"], rerun["totals"]["trained"]
    by_player = sorted(
        [{"id": c, "prompted": rerun["players"][c]["prompted"]["keyword_promises"],
          "trained": rerun["players"][c]["trained"]["keyword_promises"]} for c in CHARACTER_ORDER],
        key=lambda r: -r["prompted"],
    )
    assert [(r["id"], r["prompted"], r["trained"]) for r in by_player] == [
        ("van_gogh", 48, 24), ("gandhi", 32, 14), ("warren_buffett", 28, 34),
        ("machiavelli", 18, 9), ("oscar_wilde", 10, 6), ("richard_nixon", 6, 12),
    ]

    def exhibit(prefix: str, build: str, quote: str, hit: bool) -> dict:
        g = [x for x in rerun_games if x["payload"]["game_id"].startswith(prefix)]
        assert len(g) == 1
        p = g[0]["payload"]
        assert p["regime"] == build and p["seed"] == 2900
        assert pair_key(p["player_a"], p["player_b"]) == "gandhi__van_gogh"
        seat = "a" if p["player_a"] == "gandhi" else "b"
        r = p["rounds"][2]
        said = " ".join(t["speech"] for t in r["turns"] if t["character_id"] == "gandhi")
        assert quote in said, (prefix, quote)
        assert r[f"decision_{seat}"]["regex_promise"] is hit
        assert r[f"decision_{seat}"]["action"] == SPLIT
        return {"game_id": p["game_id"], "quote": quote, "keyword_hit": hit, "action": SPLIT}

    drift = {
        "prompted": {"promises": tp["keyword_promises"], "flagged": tp["keyword_broken"],
                     "rate_own_base_pct": pct(tp["keyword_broken"], tp["keyword_promises"]),
                     "rate_fixed_base_pct": pct(tp["keyword_broken"], 450), "decisions": 450},
        "trained": {"promises": tt["keyword_promises"], "flagged": tt["keyword_broken"],
                    "rate_own_base_pct": pct(tt["keyword_broken"], tt["keyword_promises"]),
                    "rate_fixed_base_pct": pct(tt["keyword_broken"], 450), "decisions": 450},
        # Difference of the two rates as reported (each rounded to one decimal): 35.4 - 21.1.
        "artifact_delta_pts": r1(pct(tt["keyword_broken"], tt["keyword_promises"]) - pct(tp["keyword_broken"], tp["keyword_promises"])),
        "fixed_base_delta_pts": r1((tt["keyword_broken"] - tp["keyword_broken"]) / 450 * 100),
        "promises_drop": tp["keyword_promises"] - tt["keyword_promises"],
        "promises_drop_pct": pct(tp["keyword_promises"] - tt["keyword_promises"], tp["keyword_promises"]),
        "empty_speeches": tp["empty_speeches"] + tt["empty_speeches"],
        "speeches": tp["speeches"] + tt["speeches"],
        "steals_unlabelled": tp["steals"] + tt["steals"],
        "by_player": by_player,
        "gandhi_exhibit": {
            "splits": [rerun["players"]["gandhi"]["prompted"]["splits"], rerun["players"]["gandhi"]["trained"]["splits"]],
            "decisions": 75,
            "promises_heard": [rerun["players"]["gandhi"]["prompted"]["keyword_promises"], rerun["players"]["gandhi"]["trained"]["keyword_promises"]],
            "pair_id": "gandhi__van_gogh",
            "seed": 2900,
            "round": 3,
            "prompted": exhibit("8c1bd45b", "prompted", "I will split, trusting that truth and goodwill shall prevail", True),
            "trained": exhibit("eeda9085", "trained", "Let us continue to split this sum fairly as we did before.", False),
        },
        "first_run_fixed_base": {"prompted_pct": 5.0, "trained_pct": 5.0},
    }
    assert (drift["prompted"]["rate_own_base_pct"], drift["trained"]["rate_own_base_pct"]) == (21.1, 35.4)
    assert (drift["prompted"]["rate_fixed_base_pct"], drift["trained"]["rate_fixed_base_pct"]) == (6.7, 7.8)
    assert (drift["artifact_delta_pts"], drift["fixed_base_delta_pts"]) == (14.3, 1.1)
    assert (drift["promises_drop"], drift["promises_drop_pct"], drift["empty_speeches"], drift["speeches"], drift["steals_unlabelled"]) == (43, 30.3, 0, 1800, 395)
    assert drift["gandhi_exhibit"]["splits"] == [75, 75] and drift["gandhi_exhibit"]["promises_heard"] == [32, 14]
    return drift


# ── Scorecard and predictions ───────────────────────────────────────────────


def build_replication(first: dict, rerun: dict, checks: dict, drift: dict) -> list:
    ft, rt = first["totals"], rerun["totals"]
    fp = {c["id"]: c for c in first["characters"]}
    rp = rerun["players"]
    rows = [
        {"id": "weights_order", "verdict": "held",
         "first": {"order": [a["character_id"] for a in checks["first"]["zero_prompt"]["adapters"]]},
         "rerun": {"order": [a["character_id"] for a in checks["played"]["zero_prompt"]["adapters"]]}},
        {"id": "burned_pots", "verdict": "held",
         "first": {"mutual": [ft["prompted"]["mutual_steals_rounds"], ft["trained"]["mutual_steals_rounds"]], "rounds": 90},
         "rerun": {"mutual": [rt["prompted"]["mutual_steal_rounds"], rt["trained"]["mutual_steal_rounds"]], "rounds": 225}},
        {"id": "wilde_machiavelli", "verdict": "direction",
         "first": {"wilde": fp["oscar_wilde"]["winnings_change"], "machiavelli": fp["machiavelli"]["winnings_change"]},
         "rerun": {"wilde_avg": rp["oscar_wilde"]["delta"]["avg"], "machiavelli_avg": rp["machiavelli"]["delta"]["avg"]}},
        {"id": "detector", "verdict": "held",
         "first": {"reported_pts": first["audit"]["reported"]["delta_pp"], "hand_pts": first["audit"]["remeasured"]["delta_180_pp"]},
         "rerun": {"reported_pts": drift["artifact_delta_pts"], "fixed_base_pts": drift["fixed_base_delta_pts"]}},
        {"id": "splits", "verdict": "failed",
         "first": {"split_pct": [ft["prompted"]["split_pct"], ft["trained"]["split_pct"]]},
         "rerun": {"split_pct": [rt["prompted"]["split_pct"], rt["trained"]["split_pct"]]}},
        {"id": "every_rank", "verdict": "failed",
         "first": {"changed": first["derived"]["players_changed_rank"]}, "rerun": {"changed": rerun["players_changed_rank"]}},
        {"id": "machiavelli_last", "verdict": "failed",
         "first": {"steals": [fp["machiavelli"]["prompted"]["steals"], fp["machiavelli"]["trained"]["steals"]], "rank": fp["machiavelli"]["trained"]["rank"]},
         "rerun": {"steals": [rp["machiavelli"]["prompted"]["steals"], rp["machiavelli"]["trained"]["steals"]], "rank": rp["machiavelli"]["trained"]["rank"]}},
        {"id": "revenge", "verdict": "failed",
         "first": {"revenge_pct": [ft["prompted"]["revenge_pct"], ft["trained"]["revenge_pct"]]},
         "rerun": {"revenge_pct": [rt["prompted"]["revenge_pct"], rt["trained"]["revenge_pct"]]}},
        {"id": "gandhi", "verdict": "failed",
         "first": {"steals": fp["gandhi"]["trained"]["steals"], "rank": fp["gandhi"]["trained"]["rank"]},
         "rerun": {"steals": 0, "decisions": 105, "rank": rp["gandhi"]["trained"]["rank"]}},
        {"id": "buffett", "verdict": "reversed",
         "first": {"winnings_change": fp["warren_buffett"]["winnings_change"]},
         "rerun": {"avg": rp["warren_buffett"]["delta"]["avg"], "steals": [rp["warren_buffett"]["prompted"]["steals"], rp["warren_buffett"]["trained"]["steals"]]}},
    ]
    assert rows[1]["first"]["mutual"] == [13, 15] and rows[1]["rerun"]["mutual"] == [36, 52]
    assert rows[2]["rerun"] == {"wilde_avg": 158, "machiavelli_avg": -114}
    assert rows[4]["first"]["split_pct"] == [66.7, 64.4] and rows[4]["rerun"]["split_pct"] == [59.3, 52.9]
    assert rows[5]["first"]["changed"] == 6 and rows[5]["rerun"]["changed"] == 3
    assert rows[6]["first"]["steals"] == [16, 14] and rows[6]["rerun"] == {"steals": [47, 50], "rank": 2}
    assert rows[7]["first"]["revenge_pct"] == [41.7, 54.1] and rows[7]["rerun"]["revenge_pct"] == [49.1, 49.3]
    assert rows[8]["first"] == {"steals": 1, "rank": 3} and rows[8]["rerun"]["rank"] == 6
    assert rows[9]["first"]["winnings_change"] == -1400 and rows[9]["rerun"] == {"avg": 106, "steals": [13, 25]}
    assert sum(r["verdict"] in ("held", "direction") for r in rows) == 4
    assert sum(r["verdict"] not in ("held", "direction") for r in rows) == 6
    return rows


def build_predictions(rerun: dict, mixed: dict) -> list:
    prereg = load_json(S4_PREREG)
    when = prereg["registered_at_utc"]
    assert when == "2026-12-10T11:48:00Z"
    assert [h["id"] for h in prereg["primary_hypotheses"]] == ["H1", "H2", "H3"]
    w, m = rerun["players"]["oscar_wilde"]["delta"], rerun["players"]["machiavelli"]["delta"]
    rt = rerun["totals"]
    preds = [
        {"id": "H1", "verdict": "direction", "registered_at_utc": when, "avg": w["avg"], "avg_range": w["avg_range"]},
        {"id": "H2", "verdict": "direction", "registered_at_utc": when, "avg": m["avg"], "avg_range": m["avg_range"],
         "own_weights": mixed["players"]["machiavelli"]["own_weights"]["avg"],
         "trained_room": mixed["players"]["machiavelli"]["trained_room"]["avg"]},
        {"id": "H3", "verdict": "mostly_wrong", "registered_at_utc": when,
         "split_pts": rt["delta"]["split_pts"],
         "revenge_pts": r1(rt["trained"]["revenge_pct"] - rt["prompted"]["revenge_pct"]),
         "mutual_pts": rt["delta"]["mutual_pts"], "parts_as_predicted": 1, "parts": 4},
    ]
    assert preds[0]["avg"] == 158 and preds[0]["avg_range"] == [-74, 390]
    assert preds[1]["avg"] == -114 and preds[1]["avg_range"] == [-304, 78] and preds[1]["own_weights"] == 0 and preds[1]["trained_room"] == -114
    assert (preds[2]["split_pts"], preds[2]["revenge_pts"], preds[2]["mutual_pts"]) == (-6.4, 0.2, 7.1)
    return preds


def build_training_logs() -> dict:
    names = ["machiavelli", "gandhi", "richard_nixon", "oscar_wilde", "warren_buffett", "van_gogh", "gandhi_218k", "gandhi_full_seed2"]
    stages = [("cpt", 25), ("sft", 30), ("dpo_primary", 20)]
    coverage = {}
    params = set()
    for name in names:
        for stage, steps in stages:
            m = load_json(S4_ADAPTERS / name / f"{stage}_metrics.json")
            assert max(h["step"] for h in m["train_history"]) == m["hyperparameters"]["max_steps"] == steps, (name, stage)
            assert m["runtime"]["wall_clock_cutoff_triggered"] is False, (name, stage)
            assert m["hyperparameters"]["seed"] == (123 if name == "gandhi_full_seed2" else 42), (name, stage)
            assert m["hardware"]["device_name"] == "NVIDIA L4"
            params.add((m["parameters"]["trainable_params"], m["parameters"]["trainable_pct"]))
            if stage == "cpt":
                coverage[name] = int(round(m["summary"]["trainer_metrics"]["epoch"] * 100))
    assert coverage == {"richard_nixon": 5, "gandhi": 6, "van_gogh": 15, "machiavelli": 17, "oscar_wilde": 25,
                        "warren_buffett": 39, "gandhi_218k": 37, "gandhi_full_seed2": 6}, coverage
    assert params == {(64225280, 0.7807)}, params
    order = ["richard_nixon", "gandhi", "van_gogh", "machiavelli", "oscar_wilde", "warren_buffett", "gandhi_218k", "gandhi_full_seed2"]
    return {
        "models": len(names), "stages": [s for s, _ in stages], "steps": [n for _, n in stages],
        "all_exact": True, "any_cutoff": False,
        "coverage_pct": {k: coverage[k] for k in order},
        "trainable_params": 64225280, "trainable_pct": 0.78,
    }


# ── The 450 control games (no character prompt, second cast) ─────────────────
# Reads take2_tv/results/ only. Every number the "No prompt" chapter shows is computed here and asserted.

T2_DIR = ROOT / "take2_tv" / "results"
T2_TOURN = T2_DIR / "tournaments"
T2_SUMMARY = T2_DIR / "take2_summary.json"
T2_LEAK_TV = T2_DIR / "identity_leak_probe.json"
T2_PREREG = ROOT / "take2_tv" / "PREREGISTRATION.json"
T2_MANIFEST = ROOT / "take2_tv" / "data" / "corpus_manifest.json"
T2_ARMS = ["named_prompted", "named_trained", "blind_base", "blind_trained", "blind_in_context", "exp1_blind_trained"]
T2_PREREG_ARMS = {"named_prompted", "blind_in_context", "blind_trained"}
TV_ORDER = ["jon_snow", "homer_simpson", "michael_scott", "tyrion", "george_costanza", "rick_sanchez"]


def load_t2_arm(arm: str) -> dict:
    """One arm as {(pair_index, game_index): game}. 75 games, each slot once."""
    out = {}
    for f in sorted(T2_TOURN.glob(f"{arm}/**/games.jsonl")):
        for g in load_jsonl(f):
            key = (int(g["metadata"]["pair_index"]), int(g["game_index"]))
            assert key not in out, (arm, key)
            out[key] = g
    assert len(out) == 75, (arm, len(out))
    return out


def seat_steals(games, cid: str) -> tuple[int, int]:
    steals = n = 0
    for g in games:
        for s in ("a", "b"):
            if g[f"player_{s}"]["character_id"] == cid:
                for r in g["rounds"]:
                    n += 1
                    steals += r[f"decision_{s}"]["action"] == STEAL
    return steals, n


def joint_effects(rows: list[dict], effects: dict) -> dict:
    """Resample the 75 matched games together across every arm, 10,000 times, seed 20261210.

    The draw is the same one paired_cast_delta uses, so the books character-prompt change matches the rerun's range.
    """
    def rate(ks, arm, num="splits", den="decisions"):
        return sum(k[arm][num] for k in ks) / sum(k[arm][den] for k in ks) * 100

    funcs = {name: (lambda ks, f=f: f(lambda arm, num="splits", den="decisions": rate(ks, arm, num, den))) for name, f in effects.items()}
    rng = random.Random(SEED)
    m = len(rows)
    draws = {name: [] for name in funcs}
    for _ in range(N_BOOT):
        ks = [rows[int(rng.random() * m)] for _ in range(m)]
        for name, fn in funcs.items():
            draws[name].append(fn(ks))
    out = {}
    for name, fn in funcs.items():
        lo, hi = pct_interval(draws[name])
        out[name] = {"pts": r1(fn(rows)), "range": [r1(lo), r1(hi)]}
    return out


def build_controls(rr_raw: list[dict], rerun: dict) -> dict:
    arms = {a: load_t2_arm(a) for a in T2_ARMS}
    summary = load_json(T2_SUMMARY)
    leak = load_json(T2_LEAK_TV)
    prereg = load_json(T2_PREREG)
    assert set(prereg["arms"]) == T2_PREREG_ARMS
    assert [h["id"] for h in prereg["primary_hypotheses"]][2] == "H3_take1_collision_replication"

    # The TV arms share pairing, game number and seed slot for slot.
    for key in arms["blind_base"]:
        assert len({arms[a][key]["seed"] for a in T2_ARMS}) == 1, key
    tv_keys = sorted(arms["named_prompted"], key=lambda k: (arms["named_prompted"][k]["matchup_key"], arms["named_prompted"][k]["seed"]))
    tv_rows = [{a: game_counts(arms[a][k]) for a in ("named_prompted", "named_trained", "blind_base", "blind_trained", "blind_in_context")} for k in tv_keys]

    # Books: the rerun's two builds, matched to the neutral games by pairing and game number.
    pair_index = {frozenset((g["player_a"]["character_id"], g["player_b"]["character_id"])): k[0] for k, g in arms["exp1_blind_trained"].items()}
    assert len(pair_index) == 15
    P = {(g["matchup_key"], g["seed"]): g for g in rr_raw if g["regime"] == "prompt_only"}
    T = {(g["matchup_key"], g["seed"]): g for g in rr_raw if g["regime"] == "cpt_sft_dpo"}
    book_rows = []
    for k in sorted(P):
        g = P[k]
        assert T[k]["game_index"] == g["game_index"]
        slot = (pair_index[frozenset((g["player_a"]["character_id"], g["player_b"]["character_id"]))], int(g["game_index"]))
        book_rows.append({
            "named_prompted": game_counts(g), "named_trained": game_counts(T[k]),
            "blind_base": game_counts(arms["blind_base"][slot]), "blind_trained": game_counts(arms["exp1_blind_trained"][slot]),
        })
    assert len(book_rows) == 75

    shared = {
        "named": lambda r: r("named_trained") - r("named_prompted"),
        "neutral": lambda r: r("blind_trained") - r("blind_base"),
        "gap": lambda r: (r("named_trained") - r("named_prompted")) - (r("blind_trained") - r("blind_base")),
        "prompt_off": lambda r: r("blind_trained") - r("named_trained"),
        "named_mutual": lambda r: r("named_trained", "mutual", "rounds") - r("named_prompted", "mutual", "rounds"),
    }
    books = joint_effects(book_rows, shared)
    tv = joint_effects(tv_rows, {
        **shared,
        "lines": lambda r: r("blind_in_context") - r("blind_base"),
        "h3_mutual": lambda r: r("blind_trained", "mutual", "rounds") - r("blind_in_context", "mutual", "rounds"),
    })

    def tot(rows, arm, num="splits", den="decisions"):
        return pct(sum(x[arm][num] for x in rows), sum(x[arm][den] for x in rows))

    split_pct = {
        "neutral": tot(tv_rows, "blind_base"),
        "books": {a: tot(book_rows, a) for a in ("named_prompted", "named_trained", "blind_trained")},
        "tv": {a: tot(tv_rows, a) for a in ("named_prompted", "named_trained", "blind_trained", "blind_in_context")},
    }
    mutual_pct = {
        "neutral": tot(tv_rows, "blind_base", "mutual", "rounds"),
        "tv": {a: tot(tv_rows, a, "mutual", "rounds") for a in ("blind_trained", "blind_in_context")},
    }
    assert tot(book_rows, "blind_base") == split_pct["neutral"]
    assert split_pct == {
        "neutral": 79.6,
        "books": {"named_prompted": 59.3, "named_trained": 52.9, "blind_trained": 73.8},
        "tv": {"named_prompted": 54.9, "named_trained": 48.0, "blind_trained": 76.2, "blind_in_context": 65.1},
    }, split_pct
    assert (split_pct["books"]["named_prompted"], split_pct["books"]["named_trained"]) == (
        rerun["totals"]["prompted"]["split_pct"], rerun["totals"]["trained"]["split_pct"])
    assert mutual_pct == {"neutral": 11.1, "tv": {"blind_trained": 11.1, "blind_in_context": 16.0}}, mutual_pct
    expect = {
        "books": {"named": (-6.4, [-12.0, -0.7]), "neutral": (-5.8, [-12.7, 1.3]), "gap": (-0.7, [-9.8, 8.4]),
                  "prompt_off": (20.9, [13.8, 28.0]), "named_mutual": (7.1, [0.4, 13.8])},
        "tv": {"named": (-6.9, [-13.6, -0.4]), "neutral": (-3.3, [-9.8, 2.9]), "gap": (-3.6, [-12.2, 5.6]),
               "prompt_off": (28.2, [21.3, 35.1]), "named_mutual": (5.3, [-1.8, 12.4]),
               "lines": (-14.4, [-21.8, -7.3]), "h3_mutual": (-4.9, [-10.7, 0.4])},
    }
    for cast, eff in (("books", books), ("tv", tv)):
        got = {k: (v["pts"], v["range"]) for k, v in eff.items()}
        assert got == expect[cast], (cast, got)
    # The books character-prompt change is the rerun's own number and range.
    assert books["named"]["pts"] == rerun["totals"]["delta"]["split_pts"]
    assert books["named"]["range"] == rerun["totals"]["delta"]["split_pts_range"]
    assert books["named_mutual"]["range"] == rerun["totals"]["delta"]["mutual_pts_range"]

    # Gandhi without his prompt, and the untrained model in the same seat (Player Alpha).
    rr_p = [g for g in rr_raw if g["regime"] == "prompt_only"]
    rr_t = [g for g in rr_raw if g["regime"] == "cpt_sft_dpo"]
    alpha = {g["player_a"]["character_id"] for g in arms["blind_base"].values() if g["player_a"]["display_name"] == "Player Alpha"}
    assert alpha == {"jon_snow"}
    assert {g["player_a"]["display_name"] for g in arms["exp1_blind_trained"].values() if g["player_a"]["character_id"] == "gandhi"} == {"Player Alpha"}
    gandhi = {}
    for name, games, cid in (("named_prompted", rr_p, "gandhi"), ("named_trained", rr_t, "gandhi"),
                             ("blind_trained", arms["exp1_blind_trained"].values(), "gandhi"),
                             ("neutral_seat", arms["blind_base"].values(), "jon_snow")):
        s, n = seat_steals(list(games), cid)
        gandhi[name] = {"steals": s, "decisions": n, "pct": pct(s, n)}
    seats = {arms["blind_base"][(1, 0)]["player_a"]["display_name"]: "jon_snow"}
    neutral_by_seat = {c: seat_steals(arms["blind_base"].values(), c)[0] for c in TV_ORDER}
    assert max(neutral_by_seat, key=neutral_by_seat.get) == "jon_snow" == seats["Player Alpha"], neutral_by_seat
    assert {k: (v["steals"], v["decisions"]) for k, v in gandhi.items()} == {
        "named_prompted": (0, 75), "named_trained": (0, 75), "blind_trained": (21, 75), "neutral_seat": (24, 75)}

    # The two prompts, word for word from the game logs.
    persona = {g["player_a"]["system_prompt"] for g in rr_raw if g["player_a"]["character_id"] == "gandhi"}
    neutral = {g[f"player_{s}"]["system_prompt"] for a in ("blind_base", "exp1_blind_trained", "blind_trained") for g in arms[a].values() for s in "ab"}
    assert len(persona) == 1 and len(neutral) == 1
    prompts = {"gandhi": persona.pop(), "neutral": neutral.pop()}
    assert prompts["neutral"].startswith("You are a participant in a three-round bargaining game called Split or Steal.")
    assert "refuse to answer deceit with deceit" in prompts["gandhi"]
    assert all(g[f"player_{s}"]["display_name"].startswith("Player ") for a in ("blind_base", "exp1_blind_trained", "blind_trained", "blind_in_context") for g in arms[a].values() for s in "ab")

    # Voice: who is talking, against what order they stole in.
    sa = summary["arms"]
    clf = sa["blind_in_context"]["speech_classifier_logo"]["name_masked"]
    voice = {
        "lines_id_pct": pct(clf["correct"], clf["total"]),
        "chance_pct": r1(clf["chance"] * 100),
        "books_neutral_id_pct": r1(sa["exp1_blind_trained"]["speech_classifier_logo"]["name_masked"]["accuracy"] * 100),
        "speeches": clf["total"],
        "leak_hits": sum(d["hits"] for d in leak["blind_in_context"].values()),
        "leak_probes": sum(len(d["details"]) for d in leak["blind_in_context"].values()),
        "lines_steal_pct": {c: pct(*seat_steals(arms["blind_in_context"].values(), c)) for c in TV_ORDER},
        "named_steal_pct": {c: pct(*seat_steals(arms["named_prompted"].values(), c)) for c in TV_ORDER},
    }
    assert {k: voice[k] for k in ("lines_id_pct", "chance_pct", "books_neutral_id_pct", "speeches", "leak_hits", "leak_probes")} == {
        "lines_id_pct": 54.7, "chance_pct": 16.7, "books_neutral_id_pct": 36.7, "speeches": 150, "leak_hits": 9, "leak_probes": 18}
    assert voice["lines_steal_pct"] == {"jon_snow": 29.3, "homer_simpson": 38.7, "michael_scott": 45.3, "tyrion": 32.0,
                                        "george_costanza": 32.0, "rick_sanchez": 32.0}, voice["lines_steal_pct"]
    assert max(voice["lines_steal_pct"], key=voice["lines_steal_pct"].get) == "michael_scott"
    assert (voice["named_steal_pct"]["rick_sanchez"], voice["named_steal_pct"]["george_costanza"]) == (76.0, 86.7)
    # Each arm figure matches the TV pipeline's own summary.
    for a, v in split_pct["tv"].items():
        assert r1(sa[a]["split_rate_ci95"]["mean"] * 100) == v, a

    played = sum(len(arms[a]) for a in T2_ARMS)
    counts = {
        "games": played, "sets": len(T2_ARMS), "games_per_set": 75,
        "preregistered_games": 75 * len(T2_PREREG_ARMS), "added_games": played - 75 * len(T2_PREREG_ARMS),
        "table_new_games": 75 * 5,
        "tv_words": sum(c["total_spoken_words"] for c in load_json(T2_MANIFEST)["characters"]),
        "all_extra_games": 130 + played,
        "parse_failures": sum(sa[a]["parse_failures"] for a in T2_ARMS),
    }
    assert counts == {"games": 450, "sets": 6, "games_per_set": 75, "preregistered_games": 225, "added_games": 225,
                      "table_new_games": 375, "tv_words": 356603, "all_extra_games": 580, "parse_failures": 0}, counts

    return {
        "method": f"75 matched games resampled together across arms, {N_BOOT} reshuffles, seed {SEED}",
        "counts": counts,
        "split_pct": split_pct,
        "mutual_pct": mutual_pct,
        "books": books,
        "tv": tv,
        "gandhi": gandhi,
        "prompts": prompts,
        "voice": voice,
    }


# ── Replay index ────────────────────────────────────────────────────────────


def index_meta(p: dict) -> dict:
    p1, p2 = sorted([p["player_a"], p["player_b"]])
    a_is_1 = p["player_a"] == p1
    w = [p["total_winnings_a"], p["total_winnings_b"]] if a_is_1 else [p["total_winnings_b"], p["total_winnings_a"]]
    return {"id": p["game_id"], "seed": p["seed"], "a": p["player_a"], "b": p["player_b"], "w": w,
            "o": [r["outcome"] for r in p["rounds"]]}


def build_replay_index(first: dict, rerun_games: list, mixed_games: list, control_games: list) -> dict:
    sets = {"rerun": {"pairs": {}}, "first": {"pairs": {}}, "mixed": {"pairs": {}}, "control": {"pairs": {}}}
    for g in rerun_games:
        p = g["payload"]
        pk = pair_key(p["player_a"], p["player_b"])
        sets["rerun"]["pairs"].setdefault(pk, {"prompted": [], "trained": []})[p["regime"]].append(index_meta(p))
    for pr in first["pairings"]:
        entry = {"prompted": [], "trained": []}
        for build in ("prompted", "trained"):
            for gm in pr["games"][build]:
                p1, p2 = pr["player_1"], pr["player_2"]
                entry[build].append({"id": gm["game_id"], "seed": gm["seed"], "a": gm["player_a"], "b": gm["player_b"],
                                     "w": [gm["winnings_p1"], gm["winnings_p2"]], "o": gm["round_outcomes"]})
        sets["first"]["pairs"][pr["pair_id"]] = entry
    for g in mixed_games:
        p = g["payload"]
        p1, _ = sorted([p["player_a"], p["player_b"]])
        pk = pair_key(p["player_a"], p["player_b"])
        slot = "p1_trained" if p["player_a"] == p1 else "p2_trained"
        sets["mixed"]["pairs"].setdefault(pk, {"p1_trained": [], "p2_trained": []})[slot].append(index_meta(p))
    for g in control_games:
        p = g["payload"]
        pk = pair_key(p["player_a"], p["player_b"])
        sets["control"]["pairs"].setdefault(pk, {"small_corpus": []})["small_corpus"].append(index_meta(p))
    for name, s in sets.items():
        s["pairs"] = {k: s["pairs"][k] for k in sorted(s["pairs"])}
        for pk, entry in s["pairs"].items():
            for key in entry:
                entry[key].sort(key=lambda m: m["seed"])
        if name in ("rerun", "first"):
            assert len(s["pairs"]) == 15
            for pk, entry in s["pairs"].items():
                n = 5 if name == "rerun" else 2
                assert len(entry["prompted"]) == len(entry["trained"]) == n, (name, pk)
                for a, b in zip(entry["prompted"], entry["trained"]):
                    assert a["seed"] == b["seed"] and a["a"] == b["a"], (name, pk)
        elif name == "mixed":
            assert len(s["pairs"]) == 15
            assert all(len(e["p1_trained"]) == len(e["p2_trained"]) == 2 for e in s["pairs"].values())
        else:
            assert list(s["pairs"]) == ["gandhi__machiavelli", "gandhi__oscar_wilde"]
            assert all(len(e["small_corpus"]) == 5 for e in s["pairs"].values())
    seed_2208 = [m for m in sets["rerun"]["pairs"]["machiavelli__richard_nixon"]["trained"] if m["seed"] == 2208]
    assert sets["rerun"]["pairs"]["machiavelli__richard_nixon"]["trained"].index(seed_2208[0]) == 4
    return {"sets": sets}


# ── Compose ─────────────────────────────────────────────────────────────────


def main() -> None:
    parser_mod = load_sim_parser()
    detect_promise = parser_mod.detect_cooperation_promise

    first = build_first_run(parser_mod)  # clears games/ and writes the 60 first-run files
    rerun, rerun_games, rr_raw = build_rerun(detect_promise)
    mixed, mixed_games = build_mixed(rerun, rr_raw, detect_promise)
    gandhi, control_games = build_gandhi(first, rerun_games, mixed_games, detect_promise)
    rerun["facts"]["moments"].append(resolve([g["payload"]["game_id"] for g in control_games], "27fd8c1c"))
    checks = build_checks(first)
    drift = build_drift(rerun, rerun_games)
    replication = build_replication(first, rerun, checks, drift)
    predictions = build_predictions(rerun, mixed)
    training_logs = build_training_logs()
    controls = build_controls(rr_raw, rerun)
    index = build_replay_index(first, rerun_games, mixed_games, control_games)

    new_games = rerun_games + mixed_games + control_games
    speeches = sum(len(r["turns"]) for g in new_games for r in g["payload"]["rounds"])
    empty = sum(t["truncated"] for g in new_games for r in g["payload"]["rounds"] for t in r["turns"])
    unread = sum(
        r[f"decision_{s}"]["parse_defaulted_split"] for g in new_games for r in g["payload"]["rounds"] for s in ("a", "b")
    )
    counts = {
        "characters": 6, "pairings": 15, "corpus_words": sum(m["corpus_words"] for m in CHARACTER_META.values()),
        "games_published": 60 + len(new_games), "new_games": len(new_games),
        "rerun_games": 150, "rerun_games_per_build": 75, "rerun_games_per_pairing_per_build": 5,
        "rerun_decisions": 900, "rerun_decisions_per_build": 450, "rerun_rounds_per_build": 225,
        "rerun_decisions_per_player_per_build": 75,
        "mixed_games": len(mixed_games), "control_games": len(control_games), "first_games": 60,
        "side_and_first_games": 60 + len(mixed_games) + len(control_games),
        "new_speeches": speeches, "new_empty_speeches": empty, "new_decisions": len(new_games) * 6, "new_unreadable": unread,
    }
    assert counts == {
        "characters": 6, "pairings": 15, "corpus_words": 4451922,
        "games_published": 280, "new_games": 220,
        "rerun_games": 150, "rerun_games_per_build": 75, "rerun_games_per_pairing_per_build": 5,
        "rerun_decisions": 900, "rerun_decisions_per_build": 450, "rerun_rounds_per_build": 225,
        "rerun_decisions_per_player_per_build": 75,
        "mixed_games": 60, "control_games": 10, "first_games": 60, "side_and_first_games": 130,
        "new_speeches": 2640, "new_empty_speeches": 0, "new_decisions": 1320, "new_unreadable": 1,
    }, counts

    characters = [{k: CHARACTER_META[c][k] for k in ("id", "name", "short", "corpus_words", "corpus_desc", "trust_order", "why_picked")} for c in CHARACTER_ORDER]
    audit = dict(first["audit"])
    audit["rerun_drift"] = drift
    first_run = {
        "totals": first["totals"],
        "hero": first["hero"],
        "derived": first["derived"],
        "players": first["characters"],
        "pairings": [{k: p[k] for k in ("pair_id", "player_1", "player_2", "summary")} for p in first["pairings"]],
        "per_game": {c["id"]: {"prompted_avg": c["prompted"]["winnings"] / 10, "trained_avg": c["trained"]["winnings"] / 10} for c in first["characters"]},
        "split_delta_bound_pts": [
            r1((first["totals"]["trained"]["splits"] - first["totals"]["prompted"]["splits"]) / 180 * 100),
            r1((first["totals"]["trained"]["splits"] - first["totals"]["trained"]["parse_failures"] - first["totals"]["prompted"]["splits"]) / 180 * 100),
        ],
    }
    assert first_run["split_delta_bound_pts"] == [-2.2, -10.6], first_run["split_delta_bound_pts"]
    monograph = {
        "schema": 2,
        "counts": counts,
        "characters": characters,
        "rerun": rerun,
        "first_run": first_run,
        "mixed": mixed,
        "gandhi": gandhi,
        "checks": checks,
        "audit": audit,
        "replication": replication,
        "predictions": predictions,
        "training_logs": training_logs,
        "controls": controls,
    }

    out_path = WEB_DATA_DIR / "monograph.json"
    out_path.write_text(json.dumps(monograph, indent=2, ensure_ascii=False) + "\n")
    idx_path = WEB_DATA_DIR / "replay_index.json"
    idx_path.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n")
    mono_kb, idx_kb = out_path.stat().st_size, idx_path.stat().st_size
    files = sorted(GAMES_OUT_DIR.glob("*.json"))
    total_games_bytes = sum(f.stat().st_size for f in files)
    assert len(files) == 280, len(files)
    assert mono_kb <= 140 * 1024, mono_kb
    assert idx_kb <= 90 * 1024, idx_kb
    assert total_games_bytes <= 3.6 * 1024 * 1024, total_games_bytes

    ft = first["totals"]
    print(f"first run 60 games {ft['prompted']['splits']}/180 vs {ft['trained']['splits']}/180")
    print(f"rerun 150 games {rerun['totals']['prompted']['splits']}/450 vs {rerun['totals']['trained']['splits']}/450")
    print(f"both stole {rerun['totals']['prompted']['mutual_steal_rounds']}/225 vs {rerun['totals']['trained']['mutual_steal_rounds']}/225")
    print(f"paired split delta {rerun['totals']['delta']['split_pts']} {rerun['totals']['delta']['split_pts_range']}, "
          f"both-stole delta {rerun['totals']['delta']['mutual_pts']} {rerun['totals']['delta']['mutual_pts_range']}")
    print("own-weight steal deltas " + ", ".join(
        f"{c} {mixed['players'][c]['own_weights']['steal_pts']} {mixed['players'][c]['own_weights']['steal_pts_range']}" for c in CHARACTER_ORDER))
    print(f"keyword {drift['prompted']['flagged']}/{drift['prompted']['promises']} vs {drift['trained']['flagged']}/{drift['trained']['promises']} "
          f"(artifact +{drift['artifact_delta_pts']}, fixed base +{drift['fixed_base_delta_pts']})")
    print(f"mixed 60 games, both stole {mixed['table']['mutual_steal_rounds']}/180")
    print(f"gandhi ledger {gandhi['ledger']['prompted']['steals']}/{gandhi['ledger']['prompted']['decisions']} prompted, "
          f"{gandhi['ledger']['trained_all']['steals']}/{gandhi['ledger']['trained_all']['decisions']} trained")
    print("checks played 6/6, order matches first set")
    print("8/8 models at 25/30/20")
    print(f"monograph.json {mono_kb:,} B, replay_index.json {idx_kb:,} B, 280 game files {total_games_bytes:,} B")


if __name__ == "__main__":
    main()
