"""Colab向けノートブックを生成する。画面のダウンロードからも使える。"""
from __future__ import annotations

from typing import Any


def make_05b_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    def md(src: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})

    def code(src: str) -> None:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": src.splitlines(keepends=True),
            }
        )

    md(
        """# 0.5B Neural Network Evolution Project
最初に作った「0.5Bモデルの根本改造・数値調整・学習を自動で回すAI」の本体です。

- 議長: ChatGPT（AI円卓会議の最終統合を反映）
- 実装: PyTorch学習基盤 + Mojoカーネル実験（任意）
- VRAM: 約8GB（T4想定）。0.5B固定ではなく段階的にパラメータ増加
- APIキー不要・無料枠で動く

上から順に実行してください。"""
    )
    code("!pip install -q torch transformers accelerate datasets safetensors bitsandbytes")
    code(
        """import sys, os
if not os.path.exists('nn-evolution-lab'):
    !git clone -q https://github.com/nuanmalingmu-spec/nn-evolution-lab.git
sys.path.insert(0, 'nn-evolution-lab')
from engine.config import EvolutionConfig, estimate_vram, scale_plan
from engine.trainer import train_once, load_results
from engine.evolution import evolve, make_report
print('engine loaded')"""
    )
    md("## 1. VRAM試算（まず数値で確認）")
    code(
        """cfg = EvolutionConfig()
print(estimate_vram(cfg))
print('--- scale plan ---')
print('\\n'.join(scale_plan(0.5, 8.0)))"""
    )
    md("## 2. 基準個体を学習（改造なし）")
    code("base = train_once(cfg)\nprint(base)")
    md("## 3. 自動進化ループ（改造→学習→評価→継承）")
    code("result = evolve(generations=1, population=2, base=cfg)\nprint(result['best'])")
    md("## 4. レポート")
    code("print(make_report())")
    md(
        """## 5. Mojoを試す（任意）
Colabでは `max` を導入すると Mojo セルが使えます。学習本体は PyTorch のまま、
独自カーネル（スパースTop-Kなど）だけを Mojo で実験します。失敗しても無視してください。"""
    )
    code(
        """# !pip install -q max
# import mojo.notebook
# print('Mojo notebook enabled')"""
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
