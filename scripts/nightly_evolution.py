"""夜間の自律改造ランナー（GitHub Actions / ローカルの両方で動く）。

自分の「ソースコード」は書き換えない。
許可された範囲の数値（lr / weight_decay / grad_clip / 層数 / 活性化 /
正規化 / Optimizer）だけを突然変異させ、学習→評価→継承を回す。
勝った設定は experiments/best.json に残る。

使い方:
    python scripts/nightly_evolution.py --generations 2 --population 4
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import experiments
NIGHTLY_LOG = ROOT / "experiments" / "nightly_log.jsonl"
REPORT = ROOT / "experiments" / "NIGHTLY_REPORT.md"


def log_run(entry: dict[str, Any]) -> None:
    NIGHTLY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with NIGHTLY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def write_report(limit: int = 20) -> None:
    rows: list[dict[str, Any]] = []
    if NIGHTLY_LOG.exists():
        for line in NIGHTLY_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    recent = rows[-limit:]
    best = experiments.load_best() or {}
    lines = [
        "# 夜間自律改造レポート",
        "",
        "GitHub Actions が1時間ごとに実行する、小さなNNの設定改造ログ。",
        "ソースコードは変更せず、許可された数値だけを変えて学習・評価・継承している。",
        "",
        f"- 現在のベスト正解率: **{best.get('accuracy', 0.0):.2%}**",
        f"- これまでの夜間実行回数: **{len(rows)}**",
        "",
        "| 実行時刻(UTC) | 世代 | 評価数 | ベスト精度 | 変更点 |",
        "|---|---:|---:|---:|---|",
    ]
    for r in recent:
        cfg = r.get("config") or {}
        diff = ", ".join(f"{k}={v}" for k, v in (r.get("changed") or {}).items()) or "変更なし"
        lines.append(
            f"| {r.get('ts', '')} | {r.get('generations', 0)} | {r.get('evaluated', 0)} "
            f"| {r.get('accuracy', 0.0):.2%} | {diff} |"
        )
    lines += [
        "",
        "> 注: これは「8GB級で回るか」を測るsmall NNの実験。"
        " 0.5B本体の改造ループや、会話・コーディング能力の学習はまだ含まない。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="夜間自律改造ランナー")
    p.add_argument("--generations", type=int, default=2)
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--seed", type=int, default=None, help="省略時は時刻から決める")
    args = p.parse_args()

    before = experiments.load_best() or {}
    before_cfg = before.get("config") or {}

    seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000_000
    result = experiments.evolve(
        generations=max(1, args.generations),
        population=max(2, args.population),
        seed=seed,
    )
    best = experiments.load_best() or result["best"]
    cfg = best.get("config") or {}

    changed: dict[str, Any] = {}
    for key in ("lr", "weight_decay", "grad_clip", "n_hidden", "activation", "norm", "optimizer"):
        if cfg.get(key) != before_cfg.get(key):
            changed[key] = cfg[key]

    entry = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "generations": result["generations"],
        "evaluated": result["evaluated"],
        "accuracy": best.get("accuracy", 0.0),
        "config": cfg,
        "changed": changed,
    }
    log_run(entry)
    write_report()

    # 標準出力にも構造化結果を出す（Actions ログから読める）
    print(json.dumps({"ok": True, **entry}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
