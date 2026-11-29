# Colab 0.5B 基準学習 実行ログ（2026-11-30）

## 結論

- **100 optimizer steps 完走**（`steps=100`）
- **NaN / Inf 0件**（`loss_finite=True`）
- **ピークVRAM 3.846 GiB ≤ 7.2 GiB**（`pass_7_2gib=True`）
- **チェックポイント復元成功**（`restored=True`）
- セル最終出力: `BASELINE PASS peak_vram_gib = 3.846`

## 実行環境

- GPU: Tesla T4（compute capability [7, 5]）
- PyTorch: 2.14.1+cu130
- CUDA: True / FP16: True / BF16: True
- Colab表示VRAM: 14.56 GiB total / 14.46 GiB free
- ノートブック: `colab/00_baseline.ipynb`（GitHubから読み込み、ランタイム T4 GPU）

## 学習設定

| 項目 | 値 |
|---|---|
| モデル | Qwen/Qwen2.5-0.5B |
| 精度 | FP16 |
| Optimizer | adamw8bit |
| Micro batch | 1 |
| Sequence | 512 |
| Gradient accumulation | 16 |
| Gradient clipping | 1.0 |
| Checkpointing | ON |

## 損失・勾配・VRAMの推移

| step | loss | grad_norm | peak VRAM (GiB) |
|---:|---:|---:|---:|
| 1 | 13.64469 | 133.875 | 2.953 |
| 10 | 15.47531 | 46.6875 | 3.846 |
| 20 | 16.8659 | 30.82812 | 3.846 |
| 30 | 17.32953 | 21.23438 | 3.846 |
| 40 | 17.72731 | 18.8125 | 3.846 |
| 50 | 18.38214 | 23.85938 | 3.846 |
| 60 | 18.95222 | 23.20312 | 3.846 |
| 70 | 19.45449 | 16.42188 | 3.846 |
| 80 | 20.27545 | 18.625 | 3.846 |
| 90 | 20.87418 | 17.375 | 3.846 |
| 100 | 21.1711 | 23.42188 | 3.846 |

## チェックポイント

- 保存先: `checkpoints/baseline.pt`
- 復元: `checkpoint restore OK` / `restored=True`

## 生ログ

`reports/colab_baseline_100step_raw.txt` に Colab セルの出力全文を保存。
構造化結果は `reports/colab_baseline_100step.json`。

> 補足: この実行は合成トークンによる「学習が8GB級で成立するか」の検証であり、
> 性能向上を狙ったものではない。 LossはRandom下一述語予測のため上昇している。
