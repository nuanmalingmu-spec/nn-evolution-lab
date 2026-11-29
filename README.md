# NN進化ラボ（NN Evolution Lab）

ニューラルネットワークの**改造する数値**を1つずつ変えて、学習・比較・自動進化させる実験箱です。

- 外部环境: Python 3.10以上のみ（追加ライブラリ不要・APIキー不要・無料）
- 画面: ローカルWeb（`http://127.0.0.1:8766/`）
- 起動: デスクトップの **「NN進化ラボ」** ショートカット、または `start.bat`
- GitHub: https://github.com/nuanmalingmu-spec/nn-evolution-lab

> これは「まず小さなNNで改造の効果を科学的に判定する基盤」です。
> 0.5Bモデル自体をここで学習させるのではなく、Colabに渡すための設計と実験手順を伴っています。
> Colab用のノートブックは画面の「ColabノートブックをDL」から取得できます。

---

## 30秒でわかる使い方

1. デスクトップの **「NN進化ラボ」** をダブルクリック
2. ブラウザに画面が開く
3. 上から順にボタンを押すだけ

| ボタン | 何をするか | 見るところ |
|---|---|---|
| ① 基準モデル | 標準設定で学習 | 正解率・損失 |
| ② Optimizer比較 | SGD / Momentum / Adam を同じ条件で比較 | どの更新則が効くか |
| ③ 構造比較 | RMSNorm・tanh・スパース30%・局所学習・int8丸めを比較 | 改造する部位の候補 |
| ④ 自動進化ループ | 改造→学習→評価→継承を世代交代で自動実行 | 最高精度の推移 |

結果は `experiments/results.jsonl` と `experiments/best.json` に保存され、画面下の表とレポートに出ます。

---

## いま改造できる「数値」と意味

`core/nn.py` と `core/experiments.py` の設定項目が、そのまま実験のつまみです。

| 項目 | 既定値 | 意味 |
|---|---:|---|
| `optimizer` | `adam` | 重みの更新則（sgd / momentum / adam） |
| `lr` | 0.01 | 学習率 |
| `weight_decay` | 0.0 | L2正則化（重みを小さく保つ） |
| `grad_clip` | 1.0 | 勾配の最大値（発散防止） |
| `norm` | `none` | 正規化（`none` / `rms`） |
| `activation` | `relu` | 活性化（relu / tanh / sigmoid / linear） |
| `sparsity` | 0.0 | 隠れ单元のうち小さいものを0にする割合 |
| `local_learning` | false | 逆伝播の代わりに固定フィードバックを使う局所学習 |
| `precision` | `fp32` | 数値精度の丸めシミュレーション（fp32 / fp16 / int8） |
| `n_hidden` | 8 | 隠れ層のニューロン数 |

**ルール: 一度に変えるのは1項目だけ。** そうしないと、どの改造が効いたか分からなくなります。

---

## 0.5B / VRAM 8GB について

ChatGPTが議長の円卓最終決定（`docs/FINAL_ROUNDTABLE_JA.md`）の試算:

- T4（sm_75）は Tensor Core の BF16 非対応 → **FP16 を使う**
- FP16 重み: 約1GB
- FP32 勾配: 約2GB（実装依存）
- FP32 マスター重み: 約2GB（実装依存。外せる実装なら外す）
- AdamW8bit の状態: 約1GB
- logits: batch1・seq512・語彙151936 なら FP16 で約0.156GB / FP32 で約0.311GB。
  batch8・FP32 なら約2.49GBになるため、初期実験は batch1 に固定する。
- 合計 約5〜7GB ＋ 活性値・CUDA作業領域 → **理論値ではなく `torch.cuda.max_memory_allocated()` で実測する**

初期設定と合格条件:

- 精度 `fp16` / Optimizer `AdamW8bit` / `gradient_checkpointing_enable()`
- マイクロバッチ1 / シーケンス512 / 勾配蓄積16 / grad clip 1.0
- 100 optimizer steps 完走・NaN/Inf 0件・**ピークVRAM 7.2GiB以下**・CKPT復元成功

パラメータを増やすときは、8Bに固定するのではなく、
0.5B → 0.75B → 1B → 1.5B → 2B以上 と段階的に増やしながら
「8-bit Optimizer → チェックポイント → FP32マスター削除 → CPUオフロード → シーケンス長256」の順で削ります。

### Mojo について

Colabでは `pip install max` 後に `import mojo.notebook` でMojoセルを使える形を採用しています。
ただし研究本体をいきなりMojoで書き直すと遅れるため、役割分担を推奨します。

- **PyTorch**: 学習基盤・実験の再現
- **Mojo**: 独自演算カーネルの実験（ローカルのRTX 5060でも検証可能）

ノートブックのMojoセルは最初コメントアウトしてあります。動かなければ無視して進めます。

---

## ファイル構成（どこを読めばいいか）

```text
nn-evolution-lab/
├─ start.bat              # ダブルクリック用（ショートカットはこれを指す）
├─ server.py              # Webサーバー / API / Colabノートブック生成
├─ web/index.html         # 画面（日本語UI）
├─ core/
│  ├─ nn.py               # 小さなNN本体。重み・勾配・Optimizer・丸めを明示
│  └─ experiments.py      # 比較実験・自動進化・レポート生成
├─ engine/                # 0.5B本体（下記セクション参照）
├─ colab/
│  └─ 00_baseline.ipynb   # 100step基準学習・VRAM実測・CKPT復元
├─ docs/
│  └─ FINAL_ROUNDTABLE_JA.md  # 議長ChatGPTの最終統合計画
├─ tools/
│  └─ make_baseline_notebook.py
├─ tests/                 # 自動テスト（16件）
├─ experiments/           # 実行すると results.jsonl / best.json ができる
└─ README.md              # この説明
```

---

## 開発・テスト

```bat
cd /d "%~dp0"
python -m unittest discover -s tests -v
python server.py --no-open
```

GitHubへの反映（認証済みの環境で）:

```bat
git add -A
git commit -m "update"
git push origin main
```

---

## 0.5B AI本体（engine/）

最初に作りたかった「0.5Bモデルの根本改造・数値調整・自動学習」の本体です。

```text
engine/
├─ config.py     # 0.5B設定・VRAM試算（logits/FP32マスター込み）・削り順・突然変異
├─ environment.py# GPU検査（torchが無いローカルでも安全。ColabでT4/FP16を確認）
├─ baseline.py   # 100step基準学習・ピークVRAM実測・CKPT保存/復元
├─ mods.py       # RMSNorm / スパース化 / SDPA / 精度変換 / 局所学習 の改造
├─ trainer.py    # PyTorch学習ループ（勾配蓄積・実VRAM・NaN停止・CKPT保存）
├─ evolution.py  # 改造→学習→評価→継承の自動ループ
├─ colab.py      # Colabノートブック生成（画面のDLボタンはこれを出す）
└─ mojo_kernels/ # Mojoカーネルの置き場所（任意。無ければPythonフックで動く）
```

### Colabでの起動

1. **まず `colab/00_baseline.ipynb` を開く**（GitHub上にある。GPU T4を選択）
   - 環境検査 → 0.5B読込 → 100step学習 → VRAM実測 → CKPT復元まで一発で回る
   - **実行済みログ**: [reports/colab_baseline_100step.md](reports/colab_baseline_100step.md)
     （100 steps 完走 / peak VRAM 3.846 GiB / NaN・Inf 0 / CKPT復元OK）
2. 次に画面の「ColabノートブックをDL」で `colab_05b.ipynb` を取得
3. 上から順に実行 → `engine` をcloneして改造＋進化ループが回る

VRAM 8GBの目算は `engine/config.py` の `estimate_vram()` で確認できます。
0.5B固定ではなく、`scale_plan()` に従って AdamW8bit → チェックポイント →
CPUオフロード → 選択的学習 → seq 256 の順に削りながらパラメータを増やします。

### 寝てる間の自律改造（無料）

`.github/workflows/nightly-evolution.yml` が **1時間ごと（UTC）** に
`scripts/nightly_evolution.py` を実行します。public repo なので GitHub Actions の無料枠で動きます。
ソースコードは書き換えず、許可された数値（lr / weight_decay / grad_clip / 層数 / 活性化 / 正規化 / Optimizer）だけを突然変異させ、
勝った設定を `experiments/best.json` に自動コミットします。ログは `experiments/NIGHTLY_REPORT.md`。

> 注意: 今の夜間ループは**小さなNNの設定改造**だけです。0.5B本体の改造ループ、会話・コーディング能力の学習はまだ含みません。
> おもちゃ課題は既に100%なので「変更なし」が続くことがあります（勝ちが出ていないだけ）。

PyTorchはローカルには入れていません（RTX 5060 8GBの実機検証は任意）。
ローカルでは標準ライブラリの小さなNN（`core/`）で改造効果を検証し、
重い学習はColabに回す役割分担です。

---

## ライセンス

MIT License. 自由に使ってください。詳細は `LICENSE`。
