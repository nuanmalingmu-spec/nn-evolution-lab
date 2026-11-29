# AI円卓会議 最終統合計画（議長: ChatGPT / GPT-6）

AI円卓会議・最終統合計画

議長：ChatGPT（GPT-6）

最終提案 実装開始：明日

0. 議長の最終判断

今回の円卓会議で最も重要な結論は、0.5Bモデルの全パラメータを実際に変更・学習できる研究基盤を作り、その上でニューラルネットワークの構造・数値・学習則を進化させることである。

LoRAによる微調整を研究の中心にはしない。既存モデルの重みを凍結せず、最終的には全体を改造できる構成を目指す。

ただし、8GBで0.5Bの全パラメータ学習が必ず成立するとは断言しない。モデル構成と実装によってメモリ使用量が変わるため、最初に実測する。

研究方針は以下の5原則とする。

0.5Bを最初の本格的な研究対象にする。

一度に変更する実験変数は1つ。

改造前後を同一条件で比較する。

改善した構造・学習則だけを次世代に継承する。

最終的にはAI自身が研究仮説を立て、実験を繰り返す。

1. 最初に改造するニューラルネットワークの部位

私の最終的な優先順位は以下。

順位

	

改造対象

	

最初の実験




0

	

基準モデル・評価環境

	

同一条件の再現




1

	

勾配制御

	

clip 1.0 / 0.5 / 2.0




2

	

正規化

	

RMSNorm εの変更




3

	

更新則

	

AdamW β2の変更




4

	

残差接続

	

スケーリング変更




5

	

活性化関数

	

SwiGLUの変更




6

	

重み共有

	

層間パラメータ共有




7

	

動的ネットワーク

	

条件付き活性化




8

	

局所学習

	

層ごとの学習則変更

重要：順位0は改造ではなく、研究の測定装置を作る工程。

初期実験では次の値を基準にする。

Gradient clipping：1.0

RMSNorm ε：1e-5を仮基準

AdamW β1：0.9

AdamW β2：0.999

Weight decay：0.01

Learning rate：モデルの既存学習設定を優先し、未確認なら小規模な安定性試験から決める。

これらは普遍的な最適値ではない。比較実験の出発点である。

また、構造変更は必ずしも数値変更より価値が低いわけではない。単に最初の実験で因果関係を把握しやすい順番にしている。

2. VRAM 8GB：現実的な学習構成

ここは円卓会議で最も修正が必要だった部分。

0.5Bパラメータを5億個、10進単位で計算する。

概算メモリ。実装やテンソル形式によって変動する。

項目

	

精度・方式

	

概算




モデル重み

	

FP16

	

1.0GB




勾配

	

FP32の場合

	

2.0GB




FP32マスター重み

	

必要な実装の場合

	

2.0GB




Adam状態2個

	

8bit

	

約1.0GB




logits

	

FP16 / B1・S512

	

約0.156GB




logits

	

FP32の場合

	

約0.311GB




活性値

	

Checkpointing使用

	

モデル依存




CUDA作業領域

	

一時バッファ等

	

実測必須

重要な訂正： FP32マスター重みが必ず必要というわけではない。PyTorchのパラメータ保持形式やOptimizer実装によって異なる。また、勾配が常にFP32になるとも限らない。

FP32重み・勾配・Adam状態という標準的な構成なら、合計16 bytes/parameter、0.5Bで約8GB（約7.45GiB）。これだけでT4の8GiBをほぼ使い切る。

8bit AdamWはOptimizer状態を圧縮できるが、モデル全体のメモリを75%削減する技術ではない。
GitHub
+1

採用する初期設定
初期実験設定

設定

	

値




GPU

	

T4 / 8GB




Micro batch

	

1




Sequence length

	

512




Gradient accumulation

	

16




実効バッチ

	

16 sequences




精度

	

FP16




Optimizer

	

AdamW8bit




Gradient checkpointing

	

ON




Gradient clipping

	

1.0




Weight tying

	

元モデルの設定を維持




logits

	

分割損失計算を検討




Checkpoint

	

100 stepごとに保存を検討

T4はCompute Capability 7.5で、Tensor CoreのBF16入力に対応していない。初期設定はFP16とする。
CUDA Programming Guide
+1

logitsは、語彙数151,936の場合、

1
×
512
×
151936
×
2
≃
155.6
 MB
1×512×151936×2≃155.6 MB

となる。FP32なら約311MB。Batch 8ではFP32で約2.49GBになる。

したがって、初期実験はBatch 1に固定し、可能ならChunked Cross Entropyなどで出力側のメモリピークも抑える。

合格条件：

連続100 optimizer stepsを完了。

NaN / Infが0件。

学習中のピークVRAMが7.2GiB以下。

保存したチェックポイントから再開できる。

同じ条件で検証損失を再現できる。

7.2GiBは安全マージンを残すためのプロジェクト基準であり、ハードウェア上の保証値ではない。

もしOOMなら、まず系列長を256に変更し、次にCPUオフロードを試す。LoRAへの自動切り替えは禁止する。

3. パラメータ増加時のスケーリング戦略

ここは誤解してはいけない。

8GBのまま、密なニューラルネットワークの固有パラメータを無制限に増やすことはできない。

パラメータ数を増やすほど、重み・勾配・Optimizer状態が増えるからだ。

私が提案するのは3段階方式。

段階

	

方式

	

目的




A

	

重み共有・再帰的層

	

計算量を抑えた深さの拡張




B

	

CPUオフロード

	

GPUに載らない重みも保持




C

	

動的スパース化・Expert分離

	

全体容量と実行時活性部分を分離

ただし、重み共有は固有パラメータ数を増やさない。MoEもExpertをGPUに全部常駐させればメモリは増える。CPUオフロードなら速度が落ちる。

将来的な拡張目標は、0.5B→0.75B→1B→1.5B→2Bという実測可能な段階制とする。

各段階で次の3つを記録する。

固有パラメータ数

GPU常駐パラメータ数

学習可能パラメータ数

これらを混同しない。

4. Mojo・Python・Colab・ローカルの役割分担

Mojoを諦める必要はない。ただし、学習全体を最初からMojoに置き換えるのは避ける。

Modularの公式ドキュメントにはGoogle ColabでMojoを使う手順が掲載されている。

Python
実行
!pip install max
import mojo.notebook

これによりNotebookで%%mojoを使える。
Mojo
+1

Google Colab

PyTorch：モデル学習・勾配・Optimizer

Python：データ処理・実験管理

Mojo：独自演算カーネルの研究

ローカルPC（RTX 5060 / 8GB）

Mojoの開発・検証

独自演算の速度比較

学習済みモデルの推論

CPU・GPUの性能比較

共通インターフェース

同じ入力・出力仕様

同じ数値テスト

Python実装を正解基準にする

最初の1週間はPythonで学習を完走させる。その後、RMSNormなどの独立した演算をMojoで再実装する。

Mojo版とPython版で最大絶対誤差、相対誤差、処理速度を比較する。Mojoが速くならなければ採用しない。

5. AI自律実験システム

今回の研究の最終的な中心部分。

AIが単にコードを書くのではなく、実験結果から次の研究仮説を決定する。

Neural Evolution Loop

Hypothesis Generator

AIが次の改造案を1つ生成。

Architecture / Parameter Modifier

許可された範囲でコード・設定を変更。

Trainer

固定データ・固定条件で学習。

Evaluator

損失・精度・VRAM・速度・安定性を測定。

Evolution Controller

基準個体と比較して採用・棄却。

Knowledge Archive

成功・失敗・変更内容を保存し、次の実験に利用。

実験の採用基準

単純な損失だけで勝敗を決めない。

評価指標

	

重み




検証損失・Perplexity

	

35%




独立した能力ベンチマーク

	

25%




学習安定性

	

20%




計算効率

	

10%




再現性

	

10%

これは研究用の暫定評価配分。異なる能力のスコアを単純合算する場合は、正規化方法を事前に固定する。

安全策

改造前のコードをGitで保存。

1実験につき変更変数は1つ。

実験ごとに乱数seedを記録。

NaN、Inf、OOMで停止。

直前の正常なチェックポイントに復帰。

AIに任意のシェルコマンド実行権限を与えない。

実験予算・実行時間・保存容量に上限を設ける。

評価データを学習に流用しない。

最初は自動採用ではなく、AIが候補を作り、評価プログラムが合否を決める方式にする。

6. OpenCode：最初の1週間の実行計画

以下の構成でリポジトリを作る。

プレーンテキスト
neural-evolution/
├── config/
│   ├── baseline.yaml
│   └── experiment.yaml
├── models/
│   └── loader.py
├── training/
│   ├── trainer.py
│   ├── optimizer.py
│   └── checkpoint.py
├── mutations/
│   ├── gradient.py
│   ├── normalization.py
│   └── architecture.py
├── evaluation/
│   ├── benchmark.py
│   └── metrics.py
├── evolution/
│   ├── generator.py
│   ├── controller.py
│   └── safety.py
├── mojo/
│   └── rmsnorm.mojo
├── experiments/
├── reports/
└── main.py
7日間の実行スケジュール

日

	

OpenCodeの作業

	

合格条件




1日目

	

environment.py・GPU検査

	

T4、VRAM、FP16確認




2日目

	

models/loader.py

	

0.5Bモデル読み込み




3日目

	

training/trainer.py

	

100 step完走




4日目

	

mutations/gradient.py

	

3閾値を比較




5日目

	

mutations/normalization.py

	

RMSNorm比較




6日目

	

evaluation/benchmark.py

	

同一条件の評価




7日目

	

evolution/controller.py

	

自動実験1サイクル完走

実際のファイル名は初日に統一し、environment.pyもプロジェクトルートに作る。

初日の実行コマンド
Bash
git init
python -m venv .venv

Windowsの場合：

powershell
.venv\Scripts\Activate.ps1
pip install torch transformers accelerate datasets safetensors bitsandbytes

Colab側ではGPUを確認してからCUDA対応のPyTorch環境を整える。

Python
実行
import torch


print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
print(torch.cuda.mem_get_info())
print(torch.cuda.is_bf16_supported())

初週の最終成果物は以下。

0.5Bモデルの再現可能な基準学習。

3種類以上の改造実験。

実験結果のJSON記録。

学習再開機能。

自動評価機能。

AIによる次の実験提案機能。

なお、7日目の自動実験は、学習が安定して完走した場合の目標であり、Colab無料枠の実行時間やGPU割り当ては保証されない。

7. 他AIの意見：採用・却下の最終判定

AI

	

採用した意見

	

却下・保留した意見




Gemini

	

動的構造・重み共有の研究

	

初手のMoE・動的活性化




Felo

	

正規化・勾配制御の研究

	

Batch8・BF16前提




DeepSeek

	

8bit Optimizer・メモリ管理

	

初手からLoRA中心




Mistral

	

更新則の独自実装・Mojo

	

初週から自作8bit Adam




Meta AI

	

Colab切断への対策

	

過小なVRAM見積もり




Grok

	

1変数ずつの実験

	

根拠のないピーク5GB想定




Genspark

	

logitsを含むメモリ計算

	

未検証のGaLore削減率を確定値扱い




T3 Chat

	

再現性・基準モデル確立

	

50〜125Mを0.5Bの代替にする案

特に重要な3つの決着

① LoRAは主研究から外す。

LoRAはメモリ節約には有効だが、基盤モデルの重みを凍結して追加パラメータを学習する方式。今回の全体改造という目的とは異なる。ただし、実験基盤の動作確認には補助的に利用できる。

② 初週からMoEや動的活性化を入れない。

新規性は高いが、複数の変更を同時に導入すると、何が改善原因なのか分からなくなる。第2段階で扱う。

③ VRAMの数字を固定値として扱わない。

各AIの計算には、FP32マスター重みの有無、勾配の精度、logitsの保持方式などの違いがあった。今後は理論値とtorch.cuda.max_memory_allocated()による実測値を分けて報告する。

8. 研究上の重要な追加提案

私から1つ、他AIの提案にはなかった仕組みを追加したい。

改造履歴から学習する「実験知識ネットワーク」を作る。

通常の自動実験は、成功した変更を保存するだけになりやすい。

しかし今回の目的なら、失敗した改造も次の研究材料にするべきだ。

例えば、

RMSNormのε変更で学習が安定した。

β2の変更で収束が遅くなった。

残差スケーリングで勾配ノルムが変化した。

動的活性化で特定タスクの精度が変化した。

これらの関係を実験グラフとして保存する。

将来的にはAIが過去の実験から「次に試す価値が高い変更」を予測できる。

ただし、これはまだ研究仮説であり、性能改善が保証されるものではない。

9. 事実・推測・未確定事項

区分

	

内容




事実

	

T4のTensor CoreはFP16に対応しBF16には非対応




事実

	

0.5BのFP16重みは約1GB




事実

	

8bit AdamはOptimizer状態のメモリを削減できる




事実

	

MojoはColab Notebookで実行する公式手順がある




推測

	

8bit Adam＋Checkpointingで0.5B全学習が成立する可能性




推測

	

動的ネットワークで同じ計算量に対する能力を改善できる可能性




未確定

	

具体的な0.5BモデルでのピークVRAM




未確定

	

Mojoによる独自カーネルの速度改善




未確定

	

8GBのままで拡張できる固有パラメータ数の上限

なお、今回の研究は既存の事前学習済みモデルを継続学習する方式から始めるのが現実的。構造を変更すると既存重みとの互換性が失われる場合があるため、変更部分の初期化と再学習も必要になる。

10. 議長最終決定
Neural Network Evolution Project
開発方針確定案

研究の最終目標

既存のニューラルネットワークを単に利用するのではなく、その構造・重み・更新則・情報処理方式を自ら改造し、実験結果を通じて進化させ続けるシステムを作る。

初期構成

モデル：0.5B

学習：Google Colab

GPU：T4 / 8GB想定

精度：FP16

Optimizer：AdamW8bit

Micro batch：1

Sequence：512

Gradient accumulation：16

Checkpointing：有効

言語：Python＋Mojo

最初の研究対象

勾配制御

正規化

更新則

残差接続

活性化関数

重み共有・動的構造

将来の方向
0.5B → 0.75B → 1B → 1.5B → 2B以上

各段階でメモリ・性能・学習可能パラメータ数を実測して進行する。

明日、OpenCodeに最初に実行させる指示はこれとする。

文章作成
OpenCode 開発指示：Neural Network Evolution Project

あなたは本プロジェクトの実装担当です。

最終目標

0.5Bニューラルネットワークを出発点に、ネットワーク構造・重み・数値・勾配・Optimizer・推論方式を改造し、学習・評価・改善を自動的に繰り返す研究システムを構築してください。

絶対条件

既存モデルの単純なLoRA微調整を主研究にしない。

全パラメータの学習・変更を最終目標とする。

一度の実験で変更する変数は1つ。

VRAMは8GB以内を目標とする。

Mojo優先。ただし学習基盤はPython/PyTorchで先に完成させてよい。

学習・評価・変更内容をすべて記録する。

OOMや学習発散時には自動停止・復旧する。

実測していない性能を報告しない。

最初のタスク

開発環境の検査

0.5Bモデルの選定と読み込み

FP16学習の成立性検査

8bit AdamW導入

Gradient Checkpointing導入

100 stepの学習試験

VRAMピーク測定

チェックポイント保存・復元試験

成果物

動作するコード、実験設定、ログ、再現手順、メモリ測定結果を提出してください。

基準モデルが完成するまでは、ニューラルネットワークの構造を変更しないでください。

その後、勾配制御から1つずつ改造実験を開始してください。

私の最終的な考えは、AIを作るAIではなく、知能の仕組みそのものを研究・改造するAI研究システムを作ることにある。

既存のTransformerを超えられるかどうかは、まだ分からない。しかし、超えられるかを検証できる仕組みは作れる。

それを今回のプロジェクトの第一目標にする。
