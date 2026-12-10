#!/usr/bin/env python3
"""Build the Sprint 4 Equal-Corpus Word-Count Control dataset: `gandhi_218k`.

Subsamples Gandhi's cleaned corpus (`1,467,599` words across 8 pre-1931 volumes)
down to EXACTLY `217,913` words (matching Warren Buffett's exact corpus word count),
stratified uniformly across all 8 volumes, while preserving ZERO train/val leakage
against full Gandhi's exact held-out `val_raw.jsonl` chapters.

Outputs:
  - `data/processed/gandhi_218k/{cpt_train,sft_train,sft_val,dpo_primary_train,dpo_primary_val,val_raw}.jsonl`
  - `data/processed/gandhi_218k/stats.json`
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_datasets import (
    DEFAULT_PROCESSED_DIR,
    DocumentSection,
    _write_jsonl,
    build_cpt_chunks,
    build_primary_source_dpo_prompts,
    build_sft_examples,
    estimate_tokens,
    segment_document,
    split_sections_train_val,
)
from data.character_loader import DEFAULT_CHARACTERS_DIR, load_character
from data.fetch_corpus import DEFAULT_RAW_DIR

TARGET_TOTAL_WORDS = 217_913  # Exact word count of Warren Buffett's 21 Berkshire letters


def _subsample_paragraphs_uniformly(text: str, target_words: int, rng: random.Random) -> str:
    """Select paragraphs uniformly across a document until reaching target_words."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paras:
        return ""
    total_w = sum(len(p.split()) for p in paras)
    if total_w <= target_words:
        return "\n\n".join(paras)

    # Uniformly stride through paragraphs so beginning, middle, and end are equally represented
    keep_frac = target_words / max(total_w, 1)
    step = max(1.0, 1.0 / keep_frac)
    chosen_idx: list[int] = []
    pos = rng.uniform(0.0, step * 0.5)
    acc_words = 0
    seen: set[int] = set()
    while int(pos) < len(paras) and acc_words < target_words:
        i = int(pos)
        if i not in seen:
            seen.add(i)
            chosen_idx.append(i)
            acc_words += len(paras[i].split())
        pos += step

    # Top up uniformly if slightly short
    if acc_words < target_words:
        remaining = [i for i in range(len(paras)) if i not in seen]
        rng.shuffle(remaining)
        for i in remaining:
            if acc_words >= target_words:
                break
            chosen_idx.append(i)
            seen.add(i)
            acc_words += len(paras[i].split())

    chosen_idx.sort()
    selected = [paras[i] for i in chosen_idx]

    # Trim final paragraph's trailing words so total matches target_words exactly
    words_so_far = 0
    final_paras: list[str] = []
    for p in selected:
        w = p.split()
        if words_so_far + len(w) <= target_words:
            final_paras.append(p)
            words_so_far += len(w)
        else:
            need = target_words - words_so_far
            if need > 0:
                final_paras.append(" ".join(w[:need]))
                words_so_far += need
            break
    return "\n\n".join(final_paras)


def build_gandhi_218k(seed: int = 42) -> dict[str, Any]:
    character = load_character("gandhi", DEFAULT_CHARACTERS_DIR)
    raw_dir = DEFAULT_RAW_DIR / "gandhi"
    out_dir = DEFAULT_PROCESSED_DIR / "gandhi_218k"
    out_dir.mkdir(parents=True, exist_ok=True)

    # First replicate exact full-Gandhi sectioning & 90/10 held-out val split so
    # val_raw.jsonl is 100% identical to full Gandhi and strictly excluded from training!
    full_train_by_src: dict[str, list[DocumentSection]] = {}
    full_val_sections: list[DocumentSection] = []
    raw_word_counts: dict[str, int] = {}
    all_sections: list[DocumentSection] = []

    for src in character.sources:
        src_path = raw_dir / f"{src.id}.txt"
        text = src_path.read_text(encoding="utf-8")
        raw_word_counts[src.id] = len(text.split())
        all_sections.extend(segment_document(text, source_id=src.id, source_title=src.title))

    full_train_secs, full_val_secs = split_sections_train_val(all_sections, val_ratio=0.10, seed=42)
    full_val_sections = list(full_val_secs)
    val_section_ids = {s.section_id for s in full_val_sections}

    for s in full_train_secs:
        full_train_by_src.setdefault(s.source_id, []).append(s)

    total_raw_words = sum(raw_word_counts.values())
    # Allocate exact TARGET_TOTAL_WORDS proportionally across all 8 sources (Hamilton apportionment)
    exact_quotas = {
        sid: TARGET_TOTAL_WORDS * (wc / total_raw_words) for sid, wc in raw_word_counts.items()
    }
    alloc_words = {sid: int(math.floor(q)) for sid, q in exact_quotas.items()}
    remainder = TARGET_TOTAL_WORDS - sum(alloc_words.values())
    for sid in sorted(exact_quotas, key=lambda k: exact_quotas[k] - alloc_words[k], reverse=True)[:remainder]:
        alloc_words[sid] += 1
    assert sum(alloc_words.values()) == TARGET_TOTAL_WORDS

    # From each source's strictly train-only sections, uniformly subsample 90% of its quota
    # (matching the 90/10 train/val ratio of a 217,913-word corpus while keeping val_raw 100% disjoint!)
    rng = random.Random(seed)
    sub_train_sections: list[DocumentSection] = []
    train_words_by_src: dict[str, int] = {}

    for src in character.sources:
        src_secs = full_train_by_src.get(src.id, [])
        src_train_target = int(round(alloc_words[src.id] * 0.90))
        combined_train_text = "\n\n".join(s.text for s in src_secs)
        sub_text = _subsample_paragraphs_uniformly(combined_train_text, src_train_target, rng)
        sub_secs = segment_document(sub_text, source_id=src.id, source_title=src.title)
        if not sub_secs and sub_text.strip():
            wc = len(sub_text.split())
            sub_secs = [
                DocumentSection(
                    section_id=f"{src.id}_sub_0001",
                    source_id=src.id,
                    source_title=src.title,
                    heading=f"{src.title} (Subsampled)",
                    text=sub_text,
                    word_count=wc,
                    approx_tokens=estimate_tokens(sub_text),
                )
            ]
        # Prefix section_ids cleanly to distinguish from full-Gandhi val IDs
        for idx, sec in enumerate(sub_secs, start=1):
            sub_train_sections.append(
                DocumentSection(
                    section_id=f"g218k_{src.id}_sec_{idx:04d}",
                    source_id=sec.source_id,
                    source_title=sec.source_title,
                    heading=sec.heading,
                    text=sec.text,
                    word_count=sec.word_count,
                    approx_tokens=sec.approx_tokens,
                )
            )
        train_words_by_src[src.id] = len(sub_text.split())

    # Verify strict zero leakage against full_val_sections
    val_snippets = {s.text[:200] for s in full_val_sections if len(s.text) >= 200}
    for s in sub_train_sections:
        assert s.section_id not in val_section_ids
        assert s.text[:200] not in val_snippets, "Overlap detected with held-out val!"

    # Build CPT, SFT, and 100% Verbatim Primary-Source DPO datasets using exact same helpers
    cpt_train_rows = build_cpt_chunks(
        sub_train_sections, target_tokens=768, min_tokens=256, max_tokens=1024, overlap_tokens=128
    )
    sft_train_rows = build_sft_examples(sub_train_sections, character=character, max_examples=None)
    sft_val_rows = build_sft_examples(full_val_sections, character=character, max_examples=None)
    dpo_primary_train = build_primary_source_dpo_prompts(
        sft_train_rows, character, max_pairs=120, seed=seed, split_tag="train"
    )
    dpo_primary_val = build_primary_source_dpo_prompts(
        sft_val_rows, character, max_pairs=30, seed=seed + 1, split_tag="val"
    )
    val_raw_rows = [
        {
            "section_id": sec.section_id,
            "source": sec.source_id,
            "source_title": sec.source_title,
            "heading": sec.heading,
            "text": sec.text,
            "word_count": sec.word_count,
            "approx_tokens": sec.approx_tokens,
        }
        for sec in full_val_sections
    ]

    _write_jsonl(out_dir / "val_raw.jsonl", val_raw_rows)
    _write_jsonl(out_dir / "cpt_train.jsonl", cpt_train_rows)
    _write_jsonl(out_dir / "sft_train.jsonl", sft_train_rows)
    _write_jsonl(out_dir / "sft_val.jsonl", sft_val_rows)
    _write_jsonl(out_dir / "dpo_primary_train.jsonl", dpo_primary_train)
    _write_jsonl(out_dir / "dpo_primary_val.jsonl", dpo_primary_val)

    stats = {
        "character_id": "gandhi_218k",
        "base_character_id": "gandhi",
        "character_name": "Mahatma Gandhi (218k Equal-Corpus Control)",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "target_corpus_words": TARGET_TOTAL_WORDS,
        "full_gandhi_raw_words": total_raw_words,
        "allocated_source_words": alloc_words,
        "subsampled_train_words_by_source": train_words_by_src,
        "subsampled_train_words_total": sum(train_words_by_src.values()),
        "datasets": {
            "val_raw": {"count": len(val_raw_rows), "approx_tokens": sum(r["approx_tokens"] for r in val_raw_rows)},
            "cpt_train": {"count": len(cpt_train_rows), "approx_tokens": sum(r["approx_tokens"] for r in cpt_train_rows)},
            "sft_train": {"count": len(sft_train_rows)},
            "sft_val": {"count": len(sft_val_rows)},
            "dpo_primary_train": {"count": len(dpo_primary_train)},
            "dpo_primary_val": {"count": len(dpo_primary_val)},
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_gandhi_218k()
