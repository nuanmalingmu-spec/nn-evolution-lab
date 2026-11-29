"""0.5B基準学習（100 optimizer steps）。

ChatGPT 議長の初週計画をそのまま実行する:
  - FP16 / Micro batch 1 / seq 512 / accumulation 16
  - AdamW8bit（無ければ AdamW にフォールバック）
  - gradient checkpointing / grad clip 1.0
  - NaN・Inf で停止、ピーク VRAM を実測、CKPT 保存→復元

合成トークンを使うためデータダウンロード不要。目的は性能ではなく
「8GBで基準学習が成立するか」の検証である。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"


def load_baseline(model_name: str = DEFAULT_MODEL, checkpointing: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.cuda()
    if checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return tok, model


def make_optimizer(model, lr: float = 1e-5, weight_decay: float = 0.01, use_8bit: bool = True):
    import torch

    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=weight_decay), "adamw8bit"
        except Exception as exc:  # Colabでbitsandbytesが使えない場合の最小フォールバック
            print(f"[warn] AdamW8bitを利用できないためAdamWに戻します: {exc}")
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay), "adamw"


def train_steps(
    model,
    tok,
    steps: int = 100,
    micro_bs: int = 1,
    seq_len: int = 512,
    accum: int = 16,
    grad_clip: float = 1.0,
    use_8bit: bool = True,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    optimizer, opt_name = make_optimizer(model, use_8bit=use_8bit)
    model.train()
    history: list[dict[str, float]] = []
    vocab = min(int(tok.vocab_size), 151936)

    for step in range(1, steps + 1):
        total_loss = 0.0
        for _ in range(accum):
            ids = torch.randint(0, vocab, (micro_bs, seq_len), device="cuda")
            out = model(input_ids=ids, labels=ids)
            loss = out.loss / accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"step {step} で損失がNaN/Infになりました")
            loss.backward()
            total_loss += float(loss.detach())

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"step {step} で勾配がNaN/Infになりました")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % 10 == 0 or step == steps:
            history.append(
                {
                    "step": step,
                    "loss": round(total_loss, 5),
                    "grad_norm": round(float(grad_norm), 5),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                }
            )

    peak = torch.cuda.max_memory_allocated() / 1024**3
    return {
        "steps": steps,
        "optimizer": opt_name,
        "micro_bs": micro_bs,
        "seq_len": seq_len,
        "accum": accum,
        "grad_clip": grad_clip,
        "peak_vram_gib": round(peak, 3),
        "loss_finite": all(math.isfinite(h["loss"]) for h in history),
        "pass_7_2gib": peak <= 7.2,
        "history": history,
    }


def save_checkpoint(model, tok, path: str | Path) -> Path:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_type": model.config.model_type,
            "vocab_size": len(tok),
        },
        p,
    )
    return p


def load_checkpoint(model, path: str | Path) -> bool:
    import torch

    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(data["model"])
    return True


def run_baseline(
    model_name: str = DEFAULT_MODEL,
    steps: int = 100,
    ckpt_path: str = "checkpoints/baseline.pt",
) -> dict[str, Any]:
    from .environment import assert_colab_ready

    info = assert_colab_ready()
    tok, model = load_baseline(model_name)
    result = train_steps(model, tok, steps=steps)
    p = save_checkpoint(model, tok, ckpt_path)
    restored = load_checkpoint(model, p)
    result["environment"] = info
    result["checkpoint"] = str(p)
    result["restored"] = restored
    return result
