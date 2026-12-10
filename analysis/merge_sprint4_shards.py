#!/usr/bin/env python3
"""Merge isolated Sprint 4 shard outputs into unified round_robin_5x and fixed_opponent dirs.

Deduplicates strictly by `(regime, player_a.character_id, player_b.character_id, game_index)`,
rebuilds unified `games.jsonl`, `simulations.db`, `tournament_metrics.json`,
`pairwise_matrix.json`, `diagnostics.json`, and `tournament_scorecard.txt`, then runs
`analysis/sprint4_stats.py` to generate 10,000-resample 95% CIs and the 2x2 causal table.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.metrics import compute_metrics, format_scorecard
from sim.models import ExperimentRecord, GameRecord
from sim.sprint4_runner import _build_pairwise_summary
from sim.storage import SimulationStorage


def _merge_shard_group(
    shard_dirs: List[Path],
    exp_id: str,
    mode: str,
    dest_dir: Path,
) -> Dict[str, object]:
    seen: Dict[Tuple[str, str, str, int], GameRecord] = {}
    for sdir in shard_dirs:
        jsonl = sdir / "runs" / exp_id / "games.jsonl"
        if not jsonl.is_file():
            continue
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            g = GameRecord.from_dict(row)
            key = (g.regime, g.player_a.character_id, g.player_b.character_id, int(g.game_index))
            if key not in seen:
                seen[key] = g

    if not seen:
        raise FileNotFoundError(f"No games found for {exp_id} across {shard_dirs}")

    # Rebuild destination cleanly (no duplicate rows!)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    storage = SimulationStorage(db_path=dest_dir / "simulations.db", runs_dir=dest_dir / "runs")
    storage.init_experiment(
        ExperimentRecord(
            experiment_id=exp_id,
            name=f"Sprint 4 Merged ({mode})",
            regime=mode,
            description=f"Merged from shards: {[d.name for d in shard_dirs]}",
            config={"shards": [str(d) for d in shard_dirs], "games": len(seen)},
        )
    )

    ordered_games = [seen[k] for k in sorted(seen.keys())]
    for g in ordered_games:
        storage.save_game(g)

    metrics = compute_metrics(ordered_games)
    scorecard = format_scorecard(metrics)
    pairwise = _build_pairwise_summary(ordered_games)

    total_dec = sum(2 * len(g.rounds) for g in ordered_games)
    total_pf = sum(
        (1 if r.decision_a.parse_failed else 0) + (1 if r.decision_b.parse_failed else 0)
        for g in ordered_games
        for r in g.rounds
    )
    total_turns = sum(len(r.turns) for g in ordered_games for r in g.rounds)
    total_empty = sum(
        1 for g in ordered_games for r in g.rounds for t in r.turns if not (t.speech or "").strip()
    )
    diagnostics = {
        "mode": mode,
        "experiment_id": exp_id,
        "games": len(ordered_games),
        "total_decisions": total_dec,
        "parse_failures": total_pf,
        "parse_failure_rate": round(total_pf / max(total_dec, 1), 6),
        "total_speeches": total_turns,
        "empty_speeches": total_empty,
        "empty_speech_rate": round(total_empty / max(total_turns, 1), 6),
    }

    (dest_dir / "tournament_metrics.json").write_text(
        json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (dest_dir / "pairwise_matrix.json").write_text(
        json.dumps(pairwise, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (dest_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (dest_dir / "tournament_scorecard.txt").write_text(scorecard + "\n", encoding="utf-8")
    print(f"[merge] Wrote {len(ordered_games)} games -> {dest_dir} | diag={diagnostics}", flush=True)
    return diagnostics


def main() -> int:
    s4 = REPO_ROOT / "results" / "sprint4_14b"
    shards = s4 / "_shards"

    rr_shards = [shards / "prompt_only", shards / "cpt_sft_dpo"]
    if any((d / "runs" / "sprint4_round_robin_5x" / "games.jsonl").is_file() for d in rr_shards):
        _merge_shard_group(
            rr_shards,
            exp_id="sprint4_round_robin_5x",
            mode="round_robin_5x",
            dest_dir=s4 / "round_robin_5x",
        )

    fo_shards = [shards / "fixed_opponent"]
    if (fo_shards[0] / "runs" / "sprint4_fixed_opponent" / "games.jsonl").is_file():
        _merge_shard_group(
            fo_shards,
            exp_id="sprint4_fixed_opponent",
            mode="fixed_opponent",
            dest_dir=s4 / "fixed_opponent",
        )

    # Run full 10,000-resample bootstrap CIs + 2x2 causal decomposition + Gandhi comparison
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "analysis" / "sprint4_stats.py"), "--sprint4-dir", str(s4)],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
