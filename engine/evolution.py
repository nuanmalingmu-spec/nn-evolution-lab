"""0.5Bモデルの自動進化ループ（改造→学習→評価→継承）。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

from .config import EvolutionConfig, mutate
from .trainer import RUNS, load_results, train_once

BEST_FILE = RUNS / "best_evolution.json"


def _score(row: dict[str, Any]) -> float:
    if row.get("status") != "ok" or row.get("loss") is None:
        return float("inf")
    return float(row["loss"])


def evolve(
    generations: int = 2,
    population: int = 3,
    base: EvolutionConfig | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    rng = random.Random(20261129)
    current = base or EvolutionConfig()
    if BEST_FILE.exists():
        try:
            saved = json.loads(BEST_FILE.read_text(encoding="utf-8"))
            current = EvolutionConfig.from_dict(saved["config"])
        except Exception:
            pass
    total = max(1, generations) * (max(1, population) + 1)
    done = 0
    rows: list[dict[str, Any]] = []
    for gen in range(1, max(1, generations) + 1):
        candidates = [mutate(current, rng) for _ in range(max(1, population))] + [current]
        for i, cfg in enumerate(candidates):
            cfg.seed = current.seed + gen * 100 + i
            row = train_once(cfg)
            rows.append(row)
            done += 1
            if progress:
                progress(f"世代{gen} 個体{i+1}/{len(candidates)} loss={row.get('loss')}", done, total)
        scored = sorted(rows[-len(candidates) :], key=_score)
        if scored and _score(scored[0]) <= _score({"status": "ok", "loss": 999.0}):
            current = EvolutionConfig.from_dict(scored[0]["config"])
            current.seed += 1
    best = min(rows, key=_score) if rows else {}
    RUNS.mkdir(parents=True, exist_ok=True)
    BEST_FILE.write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"best": best, "generations": generations, "evaluated": done}


def make_report() -> str:
    rows = load_results(300)
    best = {}
    if BEST_FILE.exists():
        try:
            best = json.loads(BEST_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    lines = [
        "# 0.5B NN Evolution レポート",
        "",
        f"- 実験数: {len(rows)}",
        f"- ベスト损失: {best.get('loss')}",
        f"- ベストVRAM実測: {best.get('vram_peak_gb')} GB",
        "",
        "| 世代/改造 | loss | ppl | VRAM(GB) | 状態 | 設定 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in rows[-40:]:
        c = r.get("config", {})
        lines.append(
            "| {tag} | {loss} | {ppl} | {vram} | {st} | {cfg} |".format(
                tag=",".join(c.get("tags", [])) or "base",
                loss=r.get("loss"),
                ppl=r.get("perplexity"),
                vram=r.get("vram_peak_gb"),
                st=r.get("status"),
                cfg=f"lr={c.get('lr')} norm={c.get('norm')} attn={c.get('attention')} sparse={c.get('sparsity')}",
            )
        )
    return "\n".join(lines)
