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

    out_path = WEB_DATA_DIR / "monograph.json"
    out_path.write_text(json.dumps(monograph, indent=2, ensure_ascii=False) + "\n")
    print(f"OK: wrote {out_path} ({out_path.stat().st_size:,} B) + 60 lazy game files.")
    print(
        f"Verified: 60 games | Splits {monograph['totals']['prompted']['splits']}/180 vs "
        f"{monograph['totals']['trained']['splits']}/180 | Winnings ${monograph['totals']['prompted']['winnings']:,} "
        f"vs ${monograph['totals']['trained']['winnings']:,} | Regex 9/54 vs 9/33 | "
        f"Hand-labeled {audit['remeasured']['prompted_broken']}/180 vs {audit['remeasured']['trained_broken']}/180"
    )
    print(
        f"Ledger: mutual steals {derived_prompted['mutual_steals_rounds']}/90 vs "
        f"{derived_trained['mutual_steals_rounds']}/90 | burned ${derived_prompted['burned_winnings']:,} vs "
        f"${derived_trained['burned_winnings']:,} | {players_changed_rank}/6 players changed rank | "
        f"off-diagonal perplexity gain {offdiag_min}% to {offdiag_max}%"
    )


if __name__ == "__main__":
    main()
