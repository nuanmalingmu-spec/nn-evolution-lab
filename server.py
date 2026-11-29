"""NN進化ラボ ローカルWebサーバー（標準ライブラリのみ）。

起動: python server.py [--port 8766] [--no-open]
画面: http://127.0.0.1:8766/
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from core import experiments
from engine.colab import make_05b_notebook

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
PORT = 8766

STATE: dict[str, Any] = {
    "running": False,
    "kind": "",
    "message": "待機中",
    "done": 0,
    "total": 1,
    "started": 0.0,
}
LOCK = threading.Lock()


def set_state(**kwargs: Any) -> None:
    with LOCK:
        STATE.update(kwargs)


def run_job(kind: str, opts: dict[str, Any]) -> None:
    set_state(running=True, kind=kind, done=0, total=1, message="準備中", started=time.time())
    try:
        if kind == "baseline":
            experiments.train_one_config(opts.get("config"), label="baseline:0.5B相当")
            set_state(message="基準モデル学習 完了", done=1, total=1)
        elif kind == "optimizer":
            rows = experiments.optimizer_lab(opts.get("config"))
            set_state(message="Optimizer比較 完了", done=len(rows), total=len(rows))
        elif kind == "architecture":
            rows = experiments.architecture_lab(opts.get("config"))
            set_state(message="アーキテクチャ比較 完了", done=len(rows), total=len(rows))
        elif kind == "evolution":
            def progress(msg: str, done: int, total: int) -> None:
                set_state(message=msg, done=done, total=max(1, total))

            result = experiments.evolve(
                generations=int(opts.get("generations") or 3),
                population=int(opts.get("population") or 4),
                base=opts.get("config"),
                progress=progress,
            )
            set_state(message=f"進化ループ 完了（最高 {result['best'].get('accuracy', 0):.1%}）")
        else:
            set_state(message=f"不明な実験: {kind}")
    except Exception as exc:  # noqa: BLE001
        set_state(message=f"エラー: {exc}")
    finally:
        set_state(running=False)


def make_notebook() -> dict[str, Any]:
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
        """# NN進化ラボ → Colab 0.5B 実験ノート
このノートブックは、ローカルの「NN進化ラボ」で比較した数値を Colab の 0.5B モデルに引き継ぐための雛形です。
Google Colab（無料・T4 GPU想定）で開いて上から順に実行してください。APIキーは不要です。

方針（ChatGPT議長のまとめ）:
- 学習基盤は PyTorch、Mojo は独自カーネル実験用（まずはコメントアウト）
- VRAM 8GB: BF16 + AdamW 8bit + 勾配チェックポイント + 勾配蓄積
- 一度に変えるのは1項目だけ。結果は JSON で保存する
"""
    )
    code("!pip install -q torch transformers accelerate datasets bitsandbytes safetensors")
    md("## 1. 環境確認（VRAM・GPU）")
    code(
        """import torch
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print('VRAM GB', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
"""
    )
    md("## 2. Mojo を試す（任意。失敗しても無視してOK）\nColab では `max` を入れて `mojo.notebook` を有効化できます。学習本体は PyTorch のまま。")
    code(
        """# 任意: まずはコメントを外して実行
# !pip install -q max
# import mojo.notebook
# print('Mojo notebook enabled')
"""
    )
    md("## 3. 0.5B モデルと学習設定（VRAM 8GB 用）")
    code(
        """from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

name = 'Qwen/Qwen2.5-0.5B'
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, torch_dtype=torch.bfloat16, device_map='auto'
)
model.gradient_checkpointing_enable()
model.config.use_cache = False

seq_len = 512
micro_bs = 1
accum = 16
lr = 1e-5
"""
    )
    code(
        """import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
print('optimizer: AdamW8bit / bf16 / checkpointing / accumulation', accum)
"""
    )
    md("## 4. 1ステップ（改造した数値をここに当てる）\n`lr`, `seq_len`, `accum`, `weight_decay` を 1つだけ変えて実験してください。")
    code(
        """def train_step(batch):
    out = model(**batch, labels=batch['input_ids'])
    loss = out.loss / accum
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    return float(loss.detach()) * accum
# 実データでのループは datasets で用意した batch を渡す
"""
    )
    md("## 5. 結果をローカルの NN進化ラボと同じ形で保存")
    code(
        """import json, time
record = {
    'label': 'colab:baseline',
    'accuracy': None,   # 評価タスクを決めて入力する
    'loss': None,
    'config': {'seq_len': seq_len, 'micro_bs': micro_bs, 'accum': accum, 'lr': lr},
    'seconds': None,
}
with open('colab_result.json', 'w', encoding='utf-8') as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
print(record)
"""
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


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length") or 0)
        if not size:
            return {}
        return json.loads(self.rfile.read(size).decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            with LOCK:
                snap = dict(STATE)
            snap["best"] = experiments.load_best()
            snap["experiments"] = len(experiments.load_results(1000))
            self._json(snap)
            return
        if path == "/api/history":
            self._json({"rows": experiments.load_results(300)})
            return
        if path == "/api/report":
            self._send(
                200,
                experiments.make_report().encode("utf-8"),
                "text/markdown; charset=utf-8",
            )
            return
        if path == "/api/notebook":
            data = json.dumps(make_05b_notebook(), ensure_ascii=False, indent=1).encode("utf-8")
            self._send(
                200,
                data,
                "application/json; charset=utf-8",
                {"Content-Disposition": 'attachment; filename="colab_05b.ipynb"'},
            )
            return
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (WEB / rel).resolve()
        if WEB.resolve() not in target.parents and target != WEB.resolve():
            self._send(403, b"forbidden", "text/plain; charset=utf-8")
            return
        if not target.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        ctype = "text/html; charset=utf-8" if target.suffix == ".html" else "text/plain; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json()
            if path == "/api/run":
                with LOCK:
                    if STATE["running"]:
                        self._json({"error": "実験はすでに実行中です"}, 400)
                        return
                kind = body.get("kind", "")
                if kind not in ("baseline", "optimizer", "architecture", "evolution"):
                    self._json({"error": f"不明な実験: {kind}"}, 400)
                    return
                threading.Thread(target=run_job, args=(kind, body), daemon=True).start()
                self._json({"ok": True, "kind": kind})
                return
            if path == "/api/stop":
                # 実験は短い処理単位なので、停止は「次の実験を開始しない」だけ行う
                set_state(message="停止要求を受け付けました（実行中の実験は完了します）")
                self._json({"ok": True})
                return
            self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 400)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    experiments.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"NN Evolution Lab: {url}")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
