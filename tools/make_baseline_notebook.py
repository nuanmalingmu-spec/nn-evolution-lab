"""Colab用の基準学習ノートブックを生成する（external deps なし）。"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "colab" / "00_baseline.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


cells = [
    md(
        """
# 0.5B 基準学習（Neural Network Evolution Project / 議長 ChatGPT 決定版）

目的: 0.5Bモデルを **FP16 / AdamW8bit / batch1 / seq512 / accum16 / checkpointing** で
100 optimizer steps 回し、8GBで基準学習が成立することを実測で確認する。

性能改善はここでは狙いません。まず「測れる研究基盤」を作ります。
ランタイムを **GPU（T4）** に切り替えてから上から順に実行してください。
"""
    ),
    code(
        """
!pip -q install torch transformers accelerate safetensors bitsandbytes
"""
    ),
    code(
        """
!git clone -q https://github.com/nuanmalingmu-spec/nn-evolution-lab.git || echo "already cloned"
import os, sys
os.chdir("nn-evolution-lab")
sys.path.insert(0, os.getcwd())
print("cwd:", os.getcwd())
"""
    ),
    code(
        """
import json
from engine.environment import check, assert_colab_ready
print(json.dumps(check(), ensure_ascii=False, indent=2))
info = assert_colab_ready()
print("READY:", info["device"], info["capability"], info["memory_gib"])
"""
    ),
    code(
        """
from engine.baseline import run_baseline
import json

# 時間が足りない場合は steps=20 に下げて動作確認だけでもOK
result = run_baseline(steps=100, ckpt_path="checkpoints/baseline.pt")
print(json.dumps(result, ensure_ascii=False, indent=2))
"""
    ),
    code(
        """
from engine.baseline import load_baseline, load_checkpoint
tok, model = load_baseline()
load_checkpoint(model, "checkpoints/baseline.pt")
print("checkpoint restore OK")

assert result["loss_finite"], "損失がNaN/Inf"
assert result["restored"], "チェックポイント復元失敗"
print("BASELINE PASS peak_vram_gib =", result["peak_vram_gib"])
"""
    ),
    md(
        """
## 次にやること

1. ピークVRAMが **7.2GiB以下** なら合格。超えたら seq_len を 256 に下げる（LoRAには自動切替しない）。
2. 次は勾配クリップ 0.5 / 1.0 / 2.0 を1変数ずつ比較する。
3. その後 RMSNorm ε、AdamW β2、残差スケーリングの順に進む。
4. 詳細は `docs/FINAL_ROUNDTABLE_JA.md` を読む。
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes", len(cells), "cells")
