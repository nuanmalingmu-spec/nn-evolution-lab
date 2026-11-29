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

ChatGPTが議長の円卓で整理した試算:

- 0.5B の BF16 重み: 約1GB
- FP32 勾配: 約2GB
- Adam の状態2つ（FP32）: 約4GB
- 合計 約7GB ＋ 活性値 → **8GBでは通常の全パラメータ学習は厳しい**

Colabノートブックでは、この問題に対して次を採用しています。

- `torch.bfloat16`
- `bitsandbytes` の `AdamW8bit`
- `gradient_checkpointing_enable()`
- シーケンス長512 / マイクロバッチ1 / 勾配蓄積16

パラメータを増やすときは、8Bに固定するのではなく、段階的に増やしながら
「8-bit Optimizer → チェックポイント → CPUオフロード → 選択的学習 → シーケンス長256」の順でメモリを削ります。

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
├─ tests/test_core.py     # 自動テスト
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
├─ config.py     # 0.5B設定・VRAM試算・パラメータ拡張時の削り順・突然変異
├─ mods.py       # RMSNorm / スパース化 / SDPA / 精度変換 / 局所学習 の改造
├─ trainer.py    # PyTorch学習ループ（勾配蓄積・実VRAM・NaN停止・CKPT保存）
├─ evolution.py  # 改造→学習→評価→継承の自動ループ
├─ colab.py      # Colabノートブック生成（画面のDLボタンはこれを出す）
└─ mojo_kernels/ # Mojoカーネルの置き場所（任意。無ければPythonフックで動く）
```

### Colabでの起動

1. 画面の「ColabノートブックをDL」で `colab_05b.ipynb` を取得
2. Google Colab で開く（ログイン済み・GPU T4選択）
3. 上から順に実行 → `engine` をcloneして基準学習＋進化ループが回る

VRAM 8GBの目算は `engine/config.py` の `estimate_vram()` で確認できます。
0.5B固定ではなく、`scale_plan()` に従って AdamW8bit → チェックポイント →
CPUオフロード → 選択的学習 → seq 256 の順に削りながらパラメータを増やします。

PyTorchはローカルには入れていません（RTX 5060 8GBの実機検証は任意）。
ローカルでは標準ライブラリの小さなNN（`core/`）で改造効果を検証し、
重い学習はColabに回す役割分担です。

---

## ライセンス

MIT License. 自由に使ってください。詳細は `LICENSE`。
