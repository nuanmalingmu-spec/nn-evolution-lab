"""PyTorch学習ループ（Colab / GPU想定）。

- データは外部ダウンロードなしの小さなコーパスで.verification可能
- 実データに差し替える場合は build_batch() を差し替えるだけでよい
- VRAM実測・NaN/発散停止・チェックポイント保存・改造の適用/解除を含む
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .config import EvolutionConfig, estimate_vram
from .mods import apply_mods, clear_mods

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CORPUS = (
    "ニューラルネットワークの構造を改造し、数値を調整して学習させる。"
    "小さなモデルから始めて、パラメータを段階的に増やし、8GBのVRAMで動く範囲を探る。"
    "Real AI research starts with measurable experiments, not guesses. "
) * 40


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required. Install it in Colab: !pip install torch transformers")


def load_model(cfg: EvolutionConfig) -> tuple[Any, Any]:
    _require_torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    if cfg.checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()
    return model, tok


def build_batch(tok: Any, cfg: EvolutionConfig, seed: int = 0) -> dict[str, Any]:
    """実データの代わりに決定的なトークン列を作る。実験の再現用。"""
    ids = tok(CORPUS, return_tensors="pt")["input_ids"][0]
    need = cfg.seq_len + 1
    if len(ids) < need:
        ids = ids.repeat(math.ceil(need / len(ids)))
    g = torch.Generator().manual_seed(seed)
    start = int(torch.randint(0, max(1, len(ids) - need), (1,), generator=g).item())
    chunk = ids[start : start + need].unsqueeze(0)
    return {"input_ids": chunk, "labels": chunk.clone()}


def make_optimizer(model: Any, cfg: EvolutionConfig) -> Any:
    _require_torch()
    if cfg.optimizer == "adamw8bit":
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.AdamW8bit(
                model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
            )
        except Exception:
            pass  # 8bitが無ければ通常のAdamWへフォールバック
    if cfg.optimizer == "adafactor":
        from transformers.optimization import Adafactor  # type: ignore

        return Adafactor(model.parameters(), lr=cfg.lr, scale_parameter=False, relative_step=False)
    return torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
    )


def train_once(cfg: EvolutionConfig, model: Any = None, tok: Any = None) -> dict[str, Any]:
    """1設定で学習し、数値結果を返す。例外が起きても結果を返す。"""
    _require_torch()
    started = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    estimate = estimate_vram(cfg)
    result: dict[str, Any] = {
        "config": cfg.to_dict(),
        "estimate": estimate,
        "device": device,
        "status": "ok",
        "loss": None,
        "perplexity": None,
        "vram_peak_gb": None,
        "seconds": 0.0,
        "note": "",
    }
    try:
        if model is None or tok is None:
            model, tok = load_model(cfg)
        state = apply_mods(model, cfg)
        opt = make_optimizer(model, cfg)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        history: list[dict[str, float]] = []
        running_loss = 0.0
        micro = 0
        opt.zero_grad(set_to_none=True)
        for step in range(1, cfg.steps + 1):
            batch = build_batch(tok, cfg, seed=cfg.seed + step)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / cfg.accum
            loss.backward()
            running_loss += float(loss.detach()) * cfg.accum
            micro += 1
            if micro % cfg.accum == 0 or step == cfg.steps:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if not math.isfinite(float(grad_norm)):
                    result["status"] = "diverged"
                    result["note"] = "NaN/Inf gradient detected"
                    break
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
            if step % cfg.eval_interval == 0 or step == cfg.steps:
                avg = running_loss / max(1, min(step, cfg.eval_interval))
                history.append({"step": step, "loss": round(avg, 5)})
                running_loss = 0.0
        final_loss = history[-1]["loss"] if history else None
        result["loss"] = final_loss
        result["perplexity"] = round(math.exp(min(20.0, final_loss)), 3) if final_loss else None
        result["history"] = history
        if device == "cuda":
            result["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        RUNS.mkdir(parents=True, exist_ok=True)
        ckpt = RUNS / f"ckpt_{cfg.tags[-1] if cfg.tags else 'base'}_{cfg.seed}.pt"
        torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, ckpt)
        result["checkpoint"] = str(ckpt)
        clear_mods(model, state)
    except Exception as exc:  # OOMなども例外ではなく結果として返す
        result["status"] = "error"
        result["note"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.time() - started, 2)
    save_result(result)
    return result


def save_result(result: dict[str, Any]) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "results.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_results(limit: int = 200) -> list[dict[str, Any]]:
    path = RUNS / "results.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows[-limit:]
