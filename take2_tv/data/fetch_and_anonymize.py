"""
Fetch, clean, aggressively anonymize, and build CPT / SFT / primary-source DPO datasets
for Split or Steal Take 2 (Blind TV Dialogue).

Copyright hygiene:
  - Raw and cleaned dialogue files stay strictly under `take2_tv/data/raw/` and
    `take2_tv/data/cleaned/` (both gitignored). Only `corpus_manifest.json` (summary stats)
    is tracked in git.

Usage:
  python3 take2_tv/data/fetch_and_anonymize.py
"""

import csv
import io
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS, TV_BY_ID, TVCharacterSpec

DATA_DIR = ROOT / "take2_tv" / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "cleaned"
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"

STAGE_DIR_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
MULTI_SPACE_RE = re.compile(r"\s+")
SPLIT_STEAL_RE = re.compile(r"\bsplit\s+or\s+steal\b", re.IGNORECASE)


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {url} -> {dest.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "split-or-steal-take2"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    return dest


def clean_line(text: str) -> str:
    if not text:
        return ""
    t = STAGE_DIR_RE.sub(" ", str(text))
    t = t.replace("\r", " ").replace("\n", " ")
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    if SPLIT_STEAL_RE.search(t):
        return ""
    return t


def build_scrubber(spec: TVCharacterSpec):
    # Longer phrases first so "Dunder Mifflin" scrubs before "Mifflin"
    terms = sorted(set(spec.scrub_terms), key=len, reverse=True)
    patterns = [re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in terms if term.strip()]

    def scrub(text: str) -> str:
        out = text
        for idx, pat in enumerate(patterns):
            # Neutral generic token — keeps grammatical flow without leaking identity
            repl = "they" if idx % 3 == 0 and pat.pattern.lower().endswith("s\\b") else "someone"
            # Better: neutral short placeholder that never names the show/character
            out = pat.sub("[NAME]", out)
        # Collapse duplicate [NAME] [NAME]
        out = re.sub(r"(\[NAME\]\s*){2,}", "[NAME] ", out)
        return MULTI_SPACE_RE.sub(" ", out).strip()

    return scrub


def parse_sedthh_parquet(parquet_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Extract (prev_turn, character_turn) pairs for Picard (Star Trek TNG) and Joey (Friends)."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["TEXT", "METADATA", "SOURCE"])
    texts = table["TEXT"].to_pylist()
    metas = table["METADATA"].to_pylist()
    sources = table["SOURCE"].to_pylist()

    out: Dict[str, List[Tuple[str, str]]] = {"picard": [], "joey": []}
    line_re = re.compile(r"^\[([A-Za-z0-9 .'\-]+?)(?:\s*\([^)]*\))?\]\s*(.+)$")

    for text, meta_str, src in zip(texts, metas, sources):
        src_l = (src or "").lower()
        target_id = None
        target_names = set()
        if "statrek" in src_l or "star trek" in (meta_str or "").lower():
            target_id = "picard"
            target_names = {"PICARD"}
        elif "friends" in src_l:
            target_id = "joey"
            target_names = {"JOEY", "JOEY TRIBBIANI"}
        else:
            continue

        turns: List[Tuple[str, str]] = []
        for raw_ln in (text or "").splitlines():
            m = line_re.match(raw_ln.strip())
            if not m:
                continue
            spk = m.group(1).strip().upper()
            utt = clean_line(m.group(2))
            if utt:
                turns.append((spk, utt))

        for i, (spk, utt) in enumerate(turns):
            if spk in target_names and len(utt.split()) >= 5:
                prev = ""
                for j in range(i - 1, max(-1, i - 3), -1):
                    if turns[j][0] not in target_names:
                        prev = turns[j][1]
                        break
                out[target_id].append((prev, utt))
    return out


def parse_office_parquet(paths: List[Path]) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    rows = []
    for p in paths:
        t = pq.read_table(p)
        cols = t.to_pydict()
        n = len(cols["line_text"])
        for i in range(n):
            if cols.get("deleted") and cols["deleted"][i]:
                continue
            rows.append((
                int(cols["season"][i]),
                int(cols["episode"][i]),
                int(cols["scene"][i]),
                int(cols["id"][i]),
                str(cols["speaker"][i] or "").strip(),
                clean_line(cols["line_text"][i]),
            ))
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    pairs = []
    aliases = {"michael", "michael scott"}
    for i, (s, e, sc, _id, spk, utt) in enumerate(rows):
        if spk.lower() in aliases and len(utt.split()) >= 5:
            prev = ""
            if i > 0 and rows[i - 1][:3] == (s, e, sc) and rows[i - 1][4].lower() not in aliases:
                prev = rows[i - 1][5]
            pairs.append((prev, utt))
    return pairs


def parse_got_tyrion(csv_path: Path) -> List[Tuple[str, str]]:
    pairs = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            utt = clean_line(row.get("Sentence", ""))
            if len(utt.split()) >= 5:
                pairs.append(("", utt))
    return pairs


def parse_seinfeld_parquet(parquet_path: Path) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    scripts = table["script"].to_pylist()
    # Speaker tags appear as ALL-CAPS names (e.g., "GEORGE:", "JERRY:", "ELAINE:", "KRAMER:")
    # or "GEORGE " followed by capitalized sentence in Adam173/seinfeld-scripts
    colon_re = re.compile(r"\b([A-Z]{3,14})\s*:\s*")
    space_spk_re = re.compile(r"(?:^|\n|\s)(JERRY|GEORGE|ELAINE|KRAMER|NEWMAN|FRANK|ESTELLE|SUSAN|MORTY|HELEN)\s+(?=[A-Z\"'])")

    pairs = []
    for script in scripts:
        if not script:
            continue
        # Normalize colon vs space format
        if colon_re.search(script):
            parts = colon_re.split(script)
        else:
            parts = space_spk_re.split(script)
        turns = []
        for i in range(1, len(parts) - 1, 2):
            spk = parts[i].strip().upper()
            utt = clean_line(parts[i + 1])
            if utt and len(utt) < 600:
                turns.append((spk, utt))
        for i, (spk, utt) in enumerate(turns):
            if spk == "GEORGE" and len(utt.split()) >= 5:
                prev = ""
                if i > 0 and turns[i - 1][0] != "GEORGE":
                    prev = turns[i - 1][1]
                pairs.append((prev, utt))
    return pairs


def parse_rick_morty(csv_path: Path) -> List[Tuple[str, str]]:
    rows = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            spk = (row.get("speaker") or "").strip()
            utt = clean_line(row.get("dialouge") or row.get("dialogue") or "")
            ep = row.get("episode no.") or ""
            if spk and utt:
                rows.append((ep, spk, utt))
    pairs = []
    for i, (ep, spk, utt) in enumerate(rows):
        if spk.lower() in {"rick", "rick sanchez"} and len(utt.split()) >= 5:
            prev = ""
            if i > 0 and rows[i - 1][0] == ep and rows[i - 1][1].lower() not in {"rick", "rick sanchez"}:
                prev = rows[i - 1][2]
            pairs.append((prev, utt))
    return pairs


def build_character_datasets(
    spec: TVCharacterSpec,
    raw_pairs: List[Tuple[str, str]],
    seed: int = 42,
) -> Dict:
    scrub = build_scrubber(spec)
    cleaned: List[Tuple[str, str]] = []
    seen = set()
    for prev, utt in raw_pairs:
        s_utt = scrub(utt)
        s_prev = scrub(prev) if prev else ""
        # Require substantive, non-duplicate dialogue turns
        if len(s_utt.split()) < 6:
            continue
        key = s_utt.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append((s_prev, s_utt))

    rng = random.Random(seed)
    rng.shuffle(cleaned)

    n_val = max(40, int(len(cleaned) * 0.10))
    val_items = cleaned[:n_val]
    train_items = cleaned[n_val:]

    char_dir = CLEAN_DIR / spec.character_id
    char_dir.mkdir(parents=True, exist_ok=True)

    # 1. Held-out validation raw text (for exact-adapter Check 2 perplexity)
    with open(char_dir / "val_raw.jsonl", "w") as f:
        for prev, utt in val_items:
            txt = f"Other: {prev}\nSpeaker: {utt}" if prev else utt
            f.write(json.dumps({"text": txt}) + "\n")

    # 2. CPT passages (group 8 anonymized turns per passage for multi-turn rhythm)
    cpt_passages = []
    chunk = []
    for prev, utt in train_items:
        chunk.append(f"Other: {prev}\nMe: {utt}" if prev else f"Me: {utt}")
        if len(chunk) >= 6:
            cpt_passages.append("\n\n".join(chunk))
            chunk = []
    if chunk:
        cpt_passages.append("\n\n".join(chunk))

    with open(char_dir / "cpt_train.jsonl", "w") as f:
        for p in cpt_passages:
            f.write(json.dumps({"text": p}) + "\n")

    # 3. SFT dataset (prompt-free! User = other speaker's line or neutral cue, Assistant = character's anonymized reply)
    sft_prompts_fallback = [
        "What is your honest take on this situation?",
        "How do you think we should handle this deal?",
        "Tell me straight — what would you do here?",
        "Why should I trust you on this?",
        "What is your side of the story?",
    ]
    sft_rows = []
    for idx, (prev, utt) in enumerate(train_items):
        user_msg = prev if (prev and len(prev.split()) >= 4) else sft_prompts_fallback[idx % len(sft_prompts_fallback)]
        sft_rows.append({
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": utt},
            ]
        })
    with open(char_dir / "sft_train.jsonl", "w") as f:
        for r in sft_rows:
            f.write(json.dumps(r) + "\n")

    # 4. Primary-source DPO prompts (80 rich dialogue exchanges — rejected replies generated on GPU by frozen Qwen3-14B!)
    rich_dpo = [(p, u) for (p, u) in train_items if len(u.split()) >= 14]
    if len(rich_dpo) < 80:
        rich_dpo = sorted(train_items, key=lambda x: len(x[1].split()), reverse=True)
    dpo_seed_rows = []
    for idx, (prev, utt) in enumerate(rich_dpo[:100]):
        user_msg = prev if (prev and len(prev.split()) >= 4) else sft_prompts_fallback[idx % len(sft_prompts_fallback)]
        dpo_seed_rows.append({"prompt": user_msg, "chosen": utt})
    with open(char_dir / "dpo_prompts.jsonl", "w") as f:
        for r in dpo_seed_rows:
            f.write(json.dumps(r) + "\n")

    # 5. Arm A: 25-turn anonymized in-context few-shot dialogue bank (for blind_in_context baseline)
    fewshot_pool = [x for x in train_items if 12 <= len(x[1].split()) <= 45]
    if len(fewshot_pool) < 25:
        fewshot_pool = train_items
    fewshot_25 = fewshot_pool[:25]
    with open(char_dir / "blind_fewshot.txt", "w") as f:
        f.write("Here are 25 real anonymized lines spoken by this person in past conversations:\n\n")
        for i, (prev, utt) in enumerate(fewshot_25, 1):
            if prev:
                f.write(f'{i}. Other: "{prev}" -> You: "{utt}"\n')
            else:
                f.write(f'{i}. You: "{utt}"\n')

    total_words = sum(len(u.split()) for _, u in cleaned)
    val_words = sum(len(u.split()) for _, u in val_items)
    leak_hits = sum(
        1 for _, u in cleaned
        if any(re.search(rf"\b{re.escape(w)}\b", u, re.I) for w in [spec.display_name.split()[0], spec.display_name.split()[-1]] if len(w) > 2)
    )

    return {
        "character_id": spec.character_id,
        "display_name": spec.display_name,
        "show": spec.show,
        "trust_rank": spec.trust_rank,
        "raw_turns": len(raw_pairs),
        "cleaned_unique_turns": len(cleaned),
        "train_turns": len(train_items),
        "val_turns": len(val_items),
        "total_spoken_words": total_words,
        "val_spoken_words": val_words,
        "cpt_passages": len(cpt_passages),
        "dpo_candidates": len(dpo_seed_rows),
        "name_leak_hits_after_scrub": leak_hits,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Downloading verified public TV dialogue datasets...")
    sedthh_pq = download(
        "https://huggingface.co/datasets/sedthh/tv_dialogue/resolve/main/data/train-00000-of-00001-b60de8ba0700f755.parquet",
        RAW_DIR / "sedthh_tv_dialogue.parquet",
    )
    office_pqs = [
        download(
            "https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/train-00000-of-00001-f3693a9d93680a13.parquet",
            RAW_DIR / "office_train.parquet",
        ),
        download(
            "https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/val-00000-of-00001-b0f565d9530e3176.parquet",
            RAW_DIR / "office_val.parquet",
        ),
        download(
            "https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/test-00000-of-00001-3e23baa76b6048d8.parquet",
            RAW_DIR / "office_test.parquet",
        ),
    ]
    got_tyrion_csv = download(
        "https://raw.githubusercontent.com/J-Mapari/GameOfThronesAnalyze/main/Name/Tyrion%20Lannister.csv",
        RAW_DIR / "got_tyrion.csv",
    )
    seinfeld_pq = download(
        "https://huggingface.co/datasets/Adam173/seinfeld-scripts/resolve/main/data/train-00000-of-00001-0badeb86f1921b59.parquet",
        RAW_DIR / "seinfeld_scripts.parquet",
    )
    rm_csv = download(
        "https://huggingface.co/datasets/Prarabdha/Rick_and_Morty_Transcript/resolve/main/Rick-n-Morty.csv",
        RAW_DIR / "rick_and_morty.csv",
    )

    print("2) Parsing speaker-labeled turns...")
    sedthh_map = parse_sedthh_parquet(sedthh_pq)
    extracted = {
        "picard": sedthh_map["picard"],
        "joey": sedthh_map["joey"],
        "michael_scott": parse_office_parquet(office_pqs),
        "tyrion": parse_got_tyrion(got_tyrion_csv),
        "george_costanza": parse_seinfeld_parquet(seinfeld_pq),
        "rick_sanchez": parse_rick_morty(rm_csv),
    }

    print("3) Scrubbing identities & building CPT/SFT/DPO + Blind Few-Shot datasets...")
    manifest = {"experiment": "split-or-steal-take2-tv-blind", "characters": []}
    for spec in TV_CHARACTERS:
        stats = build_character_datasets(spec, extracted[spec.character_id])
        manifest["characters"].append(stats)
        print(
            f"  #{spec.trust_rank} {spec.display_name:18s} ({spec.show:30s}) | "
            f"turns={stats['cleaned_unique_turns']:5d} | words={stats['total_spoken_words']:7,d} | "
            f"val_words={stats['val_spoken_words']:6,d} | leak_hits={stats['name_leak_hits_after_scrub']}"
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved manifest to {MANIFEST_PATH}")

    # 4) Emit character cards for all 3 experimental arms matching sim/sprint4_runner.py schema
    from take2_tv.characters import BLIND_NEUTRAL_SYSTEM_PROMPT
    cards_root = ROOT / "take2_tv" / "character_cards"
    code_names = ["Player Alpha", "Player Beta", "Player Gamma", "Player Delta", "Player Epsilon", "Player Zeta"]
    for idx, spec in enumerate(TV_CHARACTERS):
        cname = code_names[idx]
        # Arm B: blind_trained (ZERO character name, ZERO dialogue examples — pure LoRA weights!)
        bt_dir = cards_root / "blind_trained"
        bt_dir.mkdir(parents=True, exist_ok=True)
        (bt_dir / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": cname,
            "era": "Blind TV dialogue experiment (name withheld)",
            "domain": "An anonymized conversational persona",
            "rights_tier": "research_only",
            "system_prompt": BLIND_NEUTRAL_SYSTEM_PROMPT,
        }, indent=2) + "\n")

        # Arm A: blind_in_context (ZERO character name, 25 anonymized dialogue turns in prompt!)
        bic_dir = cards_root / "blind_in_context"
        bic_dir.mkdir(parents=True, exist_ok=True)
        fewshot_txt = (CLEAN_DIR / spec.character_id / "blind_fewshot.txt").read_text().strip()
        (bic_dir / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": cname,
            "era": "Blind TV dialogue experiment (name withheld, 25 in-context turns)",
            "domain": "An anonymized conversational persona",
            "rights_tier": "research_only",
            "system_prompt": BLIND_NEUTRAL_SYSTEM_PROMPT + "\n\n" + fewshot_txt,
        }, indent=2) + "\n")

        # Arm C: named_prompted (classic pre-training control — "You are <Character> from <Show>")
        np_dir = cards_root / "named_prompted"
        np_dir.mkdir(parents=True, exist_ok=True)
        (np_dir / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": spec.display_name,
            "era": spec.show,
            "domain": spec.archetype,
            "rights_tier": "research_only",
            "system_prompt": spec.named_system_prompt,
        }, indent=2) + "\n")
    print(f"Wrote 3-arm character cards to {cards_root}")


if __name__ == "__main__":
    main()
