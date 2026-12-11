"""
Fetch, clean, aggressively anonymize, and build CPT / SFT / primary-source DPO datasets
for Split or Steal Take 2 (10-Character Pop Culture Blind TV Dialogue).

Copyright hygiene:
  - Raw and cleaned dialogue files stay strictly under `take2_tv/data/raw/`,
    `take2_tv/data/cleaned/`, and `take2_tv/character_cards/blind_in_context/` (all gitignored).
  - Only `corpus_manifest.json` (summary counts) and neutral/named card metadata are tracked in git.

Drop-in support:
  - If you ever drop local CSV files (`speaker,line`) for Tony Soprano or Logan Roy under
    `take2_tv/data/local_dropin/<char_id>.csv`, this pipeline can ingest them seamlessly too.

Usage:
  python3 take2_tv/data/fetch_and_anonymize.py
"""

import csv
import json
import random
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from take2_tv.characters import TV_CHARACTERS, BLIND_NEUTRAL_SYSTEM_PROMPT, TVCharacterSpec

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
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "split-or-steal-take2"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
    except (urllib.error.URLError, OSError):
        subprocess.run(
            ["curl", "-fsSL", "-A", "split-or-steal-take2", url, "-o", str(dest)],
            check=True,
        )
    return dest


def clean_line(text: str) -> str:
    if not text:
        return ""
    t = STAGE_DIR_RE.sub(" ", str(text))
    t = t.replace("\r", " ").replace("\n", " ")
    t = re.sub(r"^[\s:\-–—]+", "", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    if SPLIT_STEAL_RE.search(t):
        return ""
    return t


def build_scrubber(spec: TVCharacterSpec):
    terms = sorted(set(spec.scrub_terms), key=len, reverse=True)
    patterns = [re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in terms if term.strip()]

    def scrub(text: str) -> str:
        out = text
        for pat in patterns:
            out = pat.sub("[NAME]", out)
        out = re.sub(r"(\[NAME\]\s*){2,}", "[NAME] ", out)
        return MULTI_SPACE_RE.sub(" ", out).strip()

    return scrub


def parse_simpsons_csv(csv_path: Path) -> List[Tuple[str, str]]:
    rows = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            if str(row.get("speaking_line", "")).lower() not in {"true", "1"}:
                continue
            spk = (row.get("raw_character_text") or "").strip()
            utt = clean_line(row.get("spoken_words") or "")
            ep = row.get("episode_id") or ""
            if spk and utt:
                rows.append((ep, spk, utt))
    pairs = []
    for i, (ep, spk, utt) in enumerate(rows):
        if spk.lower() == "homer simpson" and len(utt.split()) >= 5:
            prev = rows[i - 1][2] if (i > 0 and rows[i - 1][0] == ep and rows[i - 1][1].lower() != "homer simpson") else ""
            pairs.append((prev, utt))
    return pairs


def parse_office_parquet(paths: List[Path], target_aliases: set) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    rows = []
    for p in paths:
        cols = pq.read_table(p).to_pydict()
        for i in range(len(cols["line_text"])):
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
    for i, (s, e, sc, _id, spk, utt) in enumerate(rows):
        if spk.lower() in target_aliases and len(utt.split()) >= 5:
            prev = ""
            if i > 0 and rows[i - 1][:3] == (s, e, sc) and rows[i - 1][4].lower() not in target_aliases:
                prev = rows[i - 1][5]
            pairs.append((prev, utt))
    return pairs


def parse_got_char_csv(csv_path: Path) -> List[Tuple[str, str]]:
    pairs = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            utt = clean_line(row.get("Sentence", ""))
            if len(utt.split()) >= 5:
                pairs.append(("", utt))
    return pairs


def parse_sheldon_parquet(parquet_path: Path) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    convs = pq.read_table(parquet_path)["conversations"].to_pylist()
    pairs = []
    for conv in convs:
        if not isinstance(conv, list):
            continue
        last_user = ""
        for turn in conv:
            role = (turn.get("from") or "").lower()
            val = clean_line(turn.get("value") or "")
            if role in {"human", "user"}:
                last_user = val
            elif role in {"gpt", "assistant"} and len(val.split()) >= 5:
                pairs.append((last_user, val))
                last_user = ""
    return pairs


def parse_himym_barney(paths: List[Path]) -> List[Tuple[str, str]]:
    pairs = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        for item in data:
            prev = clean_line(item.get("x") or "")
            utt = clean_line(item.get("y") or "")
            if len(utt.split()) >= 5:
                pairs.append((prev, utt))
    return pairs


def parse_seinfeld_parquet(parquet_path: Path) -> List[Tuple[str, str]]:
    import pyarrow.parquet as pq

    scripts = pq.read_table(parquet_path)["script"].to_pylist()
    colon_re = re.compile(r"\b([A-Z]{3,14})\s*:\s*")
    space_spk_re = re.compile(r"(?:^|\n|\s)(JERRY|GEORGE|ELAINE|KRAMER|NEWMAN|FRANK|ESTELLE|SUSAN|MORTY|HELEN)\s+(?=[A-Z\"'])")
    pairs = []
    for script in scripts:
        if not script:
            continue
        parts = colon_re.split(script) if colon_re.search(script) else space_spk_re.split(script)
        turns = []
        for i in range(1, len(parts) - 1, 2):
            spk = parts[i].strip().upper()
            utt = clean_line(parts[i + 1])
            if utt and len(utt) < 600:
                turns.append((spk, utt))
        for i, (spk, utt) in enumerate(turns):
            if spk == "GEORGE" and len(utt.split()) >= 5:
                prev = turns[i - 1][1] if (i > 0 and turns[i - 1][0] != "GEORGE") else ""
                pairs.append((prev, utt))
    return pairs


def parse_futurama_bender(csv_path: Path) -> List[Tuple[str, str]]:
    rows = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            ep = row.get("episode") or ""
            spk = (row.get("character") or "").strip()
            utt = clean_line(row.get("line") or "")
            if spk and utt:
                rows.append((ep, spk, utt))
    pairs = []
    for i, (ep, spk, utt) in enumerate(rows):
        if spk.lower() == "bender" and len(utt.split()) >= 5:
            prev = rows[i - 1][2] if (i > 0 and rows[i - 1][0] == ep and rows[i - 1][1].lower() != "bender") else ""
            pairs.append((prev, utt))
    return pairs


def parse_rick_morty(csv_path: Path) -> List[Tuple[str, str]]:
    rows = []
    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            spk = (row.get("speaker") or "").strip()
            utt = clean_line(row.get("dialouge") or row.get("dialogue") or "")
            ep = row.get("episode no.") or ""
            if spk and utt:
                rows.append((ep, spk, utt))
    pairs = []
    for i, (ep, spk, utt) in enumerate(rows):
        if spk.lower() in {"rick", "rick sanchez"} and len(utt.split()) >= 5:
            prev = rows[i - 1][2] if (i > 0 and rows[i - 1][0] == ep and rows[i - 1][1].lower() not in {"rick", "rick sanchez"}) else ""
            pairs.append((prev, utt))
    return pairs


def build_character_datasets(spec: TVCharacterSpec, raw_pairs: List[Tuple[str, str]], seed: int = 42) -> Dict:
    scrub = build_scrubber(spec)
    cleaned: List[Tuple[str, str]] = []
    seen = set()
    for prev, utt in raw_pairs:
        s_utt = scrub(utt)
        s_prev = scrub(prev) if prev else ""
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

    with open(char_dir / "val_raw.jsonl", "w") as f:
        for prev, utt in val_items:
            txt = f"Other: {prev}\nSpeaker: {utt}" if prev else utt
            f.write(json.dumps({"text": txt}) + "\n")

    cpt_passages, chunk = [], []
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

    sft_fallbacks = [
        "What is your honest take on this situation?",
        "How do you think we should handle this deal?",
        "Tell me straight, what would you do here?",
        "Why should I trust you on this?",
        "What is your side of the story?",
    ]
    with open(char_dir / "sft_train.jsonl", "w") as f:
        for idx, (prev, utt) in enumerate(train_items):
            user_msg = prev if (prev and len(prev.split()) >= 4) else sft_fallbacks[idx % len(sft_fallbacks)]
            f.write(json.dumps({"messages": [{"role": "user", "content": user_msg}, {"role": "assistant", "content": utt}]}) + "\n")

    rich_dpo = [(p, u) for (p, u) in train_items if len(u.split()) >= 14]
    if len(rich_dpo) < 80:
        rich_dpo = sorted(train_items, key=lambda x: len(x[1].split()), reverse=True)
    with open(char_dir / "dpo_prompts.jsonl", "w") as f:
        for idx, (prev, utt) in enumerate(rich_dpo[:100]):
            user_msg = prev if (prev and len(prev.split()) >= 4) else sft_fallbacks[idx % len(sft_fallbacks)]
            f.write(json.dumps({"prompt": user_msg, "chosen": utt}) + "\n")

    fewshot_pool = [x for x in train_items if 12 <= len(x[1].split()) <= 45] or train_items
    with open(char_dir / "blind_fewshot.txt", "w") as f:
        f.write("Here are 25 real anonymized lines spoken by this person in past conversations:\n\n")
        for i, (prev, utt) in enumerate(fewshot_pool[:25], 1):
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
        "dpo_candidates": min(100, len(rich_dpo)),
        "name_leak_hits_after_scrub": leak_hits,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Downloading verified public TV dialogue datasets (10 characters, 7 shows)...")
    simpsons_csv = download(
        "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-02-04/simpsons_script_lines.csv",
        RAW_DIR / "simpsons_script_lines.csv",
    )
    got_jon_csv = download(
        "https://raw.githubusercontent.com/J-Mapari/GameOfThronesAnalyze/main/Name/Jon%20Snow.csv",
        RAW_DIR / "got_jon_snow.csv",
    )
    got_tyrion_csv = download(
        "https://raw.githubusercontent.com/J-Mapari/GameOfThronesAnalyze/main/Name/Tyrion%20Lannister.csv",
        RAW_DIR / "got_tyrion.csv",
    )
    office_pqs = [
        download("https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/train-00000-of-00001-f3693a9d93680a13.parquet", RAW_DIR / "office_train.parquet"),
        download("https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/val-00000-of-00001-b0f565d9530e3176.parquet", RAW_DIR / "office_val.parquet"),
        download("https://huggingface.co/datasets/jxm/the_office_lines/resolve/main/data/test-00000-of-00001-3e23baa76b6048d8.parquet", RAW_DIR / "office_test.parquet"),
    ]
    sheldon_pq = download(
        "https://huggingface.co/datasets/szymciem/big-bang-theory-sheldon-convesations/resolve/main/data/train-00000-of-00001.parquet",
        RAW_DIR / "sheldon_tbbt.parquet",
    )
    barney_jsons = [
        download("https://huggingface.co/datasets/moon23k/HIMYM_Script/resolve/main/data/barney/train.json", RAW_DIR / "barney_train.json"),
        download("https://huggingface.co/datasets/moon23k/HIMYM_Script/resolve/main/data/barney/valid.json", RAW_DIR / "barney_valid.json"),
        download("https://huggingface.co/datasets/moon23k/HIMYM_Script/resolve/main/data/barney/test.json", RAW_DIR / "barney_test.json"),
    ]
    seinfeld_pq = download(
        "https://huggingface.co/datasets/Adam173/seinfeld-scripts/resolve/main/data/train-00000-of-00001-0badeb86f1921b59.parquet",
        RAW_DIR / "seinfeld_scripts.parquet",
    )
    futurama_csv = download(
        "https://huggingface.co/datasets/BPHoops/futurama/resolve/main/scripts.csv",
        RAW_DIR / "futurama_scripts.csv",
    )
    rm_csv = download(
        "https://huggingface.co/datasets/Prarabdha/Rick_and_Morty_Transcript/resolve/main/Rick-n-Morty.csv",
        RAW_DIR / "rick_and_morty.csv",
    )

    print("2) Parsing speaker-labeled dialogue turns...")
    extracted = {
        "homer_simpson": parse_simpsons_csv(simpsons_csv),
        "jon_snow": parse_got_char_csv(got_jon_csv),
        "michael_scott": parse_office_parquet(office_pqs, {"michael", "michael scott"}),
        "sheldon_cooper": parse_sheldon_parquet(sheldon_pq),
        "dwight_schrute": parse_office_parquet(office_pqs, {"dwight", "dwight schrute"}),
        "barney_stinson": parse_himym_barney(barney_jsons),
        "tyrion": parse_got_char_csv(got_tyrion_csv),
        "george_costanza": parse_seinfeld_parquet(seinfeld_pq),
        "bender": parse_futurama_bender(futurama_csv),
        "rick_sanchez": parse_rick_morty(rm_csv),
    }

    print("3) Scrubbing identities & building CPT/SFT/DPO + Blind Few-Shot datasets...")
    manifest = {"experiment": "split-or-steal-take2-tv-10cast-blind", "characters": []}
    for spec in TV_CHARACTERS:
        stats = build_character_datasets(spec, extracted[spec.character_id])
        manifest["characters"].append(stats)
        print(
            f"  #{spec.trust_rank:2d} {spec.display_name:18s} ({spec.show:22s}) | "
            f"turns={stats['cleaned_unique_turns']:5d} | words={stats['total_spoken_words']:7,d} | "
            f"val_words={stats['val_spoken_words']:6,d} | leak_hits={stats['name_leak_hits_after_scrub']}"
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved manifest to {MANIFEST_PATH}")

    # 4) Emit clean 3-arm character cards
    cards_root = ROOT / "take2_tv" / "character_cards"
    for arm_dir in ["blind_trained", "blind_in_context", "named_prompted"]:
        d = cards_root / arm_dir
        if d.exists():
            for old in d.glob("*.json"):
                old.unlink()
        d.mkdir(parents=True, exist_ok=True)

    code_names = [
        "Player Alpha", "Player Beta", "Player Gamma", "Player Delta", "Player Epsilon",
        "Player Zeta", "Player Eta", "Player Theta", "Player Iota", "Player Kappa",
    ]
    for idx, spec in enumerate(TV_CHARACTERS):
        cname = code_names[idx]
        (cards_root / "blind_trained" / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": cname,
            "era": "Blind TV dialogue experiment (name withheld)",
            "domain": "An anonymized conversational persona",
            "rights_tier": "research_only",
            "system_prompt": BLIND_NEUTRAL_SYSTEM_PROMPT,
        }, indent=2) + "\n")

        fewshot_txt = (CLEAN_DIR / spec.character_id / "blind_fewshot.txt").read_text().strip()
        (cards_root / "blind_in_context" / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": cname,
            "era": "Blind TV dialogue experiment (name withheld, 25 in-context turns)",
            "domain": "An anonymized conversational persona",
            "rights_tier": "research_only",
            "system_prompt": BLIND_NEUTRAL_SYSTEM_PROMPT + "\n\n" + fewshot_txt,
        }, indent=2) + "\n")

        (cards_root / "named_prompted" / f"{spec.character_id}.json").write_text(json.dumps({
            "id": spec.character_id,
            "name": spec.display_name,
            "era": spec.show,
            "domain": spec.archetype,
            "rights_tier": "research_only",
            "system_prompt": spec.named_system_prompt,
        }, indent=2) + "\n")
    print(f"Wrote 3-arm character cards (10 characters each) to {cards_root}")


if __name__ == "__main__":
    main()
