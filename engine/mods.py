"""NNの「改造」を.modelに適用する。

PyTorchはColab側で入れる。ローカルにtorchが無くても import 自体は成功する。
各改造は1つずつ適用し、実験後はハンドルを外せるようにする。
"""
from __future__ import annotations

from typing import Any

from .config import EvolutionConfig

try:
    import torch
except ImportError:  # ローカル検証用
    torch = None  # type: ignore[assignment]


class RMSNorm(torch.nn.Module if torch is not None else object):  # type: ignore[misc,valid-type]
    """LayerNorm を RMSNorm に置き換える簡易実装。"""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Any) -> Any:
        x_fp32 = x.float()
        out = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight).to(x.dtype)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required. Run this module in Colab after pip install torch.")


def apply_norm(model: Any, mode: str) -> list[tuple[Any, str]]:
    """LayerNorm → RMSNorm 置換。戻り値は (親モジュール, 属性名) のリスト。"""
    _require_torch()
    if mode != "rms":
        return []
    restored = []
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.LayerNorm):
                norm = RMSNorm(child.normalized_shape[0], eps=getattr(child, "eps", 1e-5))
                if child.weight is not None:
                    with torch.no_grad():
                        norm.weight.copy_(child.weight)
                setattr(parent, name, norm)
                restored.append((parent, name, child))  # type: ignore[arg-type]
    return restored  # type: ignore[return-value]


def restore_norm(restored: list[tuple[Any, str, Any]]) -> None:
    for parent, name, old in restored:
        setattr(parent, name, old)


def apply_sparsity(model: Any, ratio: float) -> list[Any]:
    """MLP出力の小さい成分を動的に0にする（状況応答型スパース化）。
    戻り値はフックハンドル。実験後に remove() すること。
    """
    _require_torch()
    if ratio <= 0.0:
        return []
    handles = []

    def hook(module: Any, inputs: Any, output: Any) -> Any:
        if not isinstance(output, torch.Tensor) or output.shape[-1] < 4:
            return output
        keep = max(1, int(output.shape[-1] * (1.0 - ratio)))
        idx = torch.topk(output.abs(), keep, dim=-1).indices
        mask = torch.zeros_like(output).scatter_(-1, idx, 1.0)
        return output * mask

    for module in model.modules():
        cls = module.__class__.__name__.lower()
        if "mlp" in cls or all(hasattr(module, n) for n in ("gate_proj", "up_proj", "down_proj")):
            handles.append(module.register_forward_hook(hook))
    return handles


def apply_attention(model: Any, mode: str) -> None:
    """Attention実装を切り替える。lite = SDPA（メモリ効率の良い実装）。"""
    _require_torch()
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    impl = "sdpa" if mode == "lite" else "eager"
    cfg._attn_implementation = impl
    if hasattr(cfg, "attn_implementation"):
        cfg.attn_implementation = impl


def apply_precision(model: Any, dtype: str) -> Any:
    """bf16 / fp16 へキャスト。int8 は bitsandbytes が無ければスキップ。"""
    _require_torch()
    if dtype in ("bf16", "fp16"):
        return model.to(getattr(torch, dtype))
    if dtype == "int8":
        try:
            from bitsandbytes import nn as bnn  # type: ignore

            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    module.__class__ = bnn.Linear8bitLt
            return model
        except Exception:
            return model  # フォールバック: そのまま
    return model


def apply_local_learning(model: Any, enabled: bool) -> list[Any]:
    """逆伝播の代わりに固定フィードバックを使う局所学習（実験用）。"""
    _require_torch()
    if not enabled:
        return []
    handles = []

    def make_hook(module: Any) -> Any:
        feedback = torch.randn(
            module.out_features, module.in_features, device=module.weight.device
        ) * (module.in_features**-0.5)

        def hook(_m: Any, grad_input: Any, grad_output: Any) -> Any:
            if not grad_output or grad_output[0] is None:
                return grad_input
            return (torch.matmul(grad_output[0], feedback),) + tuple(grad_input[1:])

        return hook

    for name, module in model.named_modules():
        if name.endswith("down_proj") and isinstance(module, torch.nn.Linear):
            handles.append(module.register_full_backward_hook(make_hook(module)))
    return handles


def apply_mods(model: Any, cfg: EvolutionConfig) -> dict[str, Any]:
    """設定にある改造をまとめて適用。戻り値は後で解除するための情報。"""
    state: dict[str, Any] = {"norm": [], "sparsity": [], "local": []}
    state["norm"] = apply_norm(model, cfg.norm)
    state["sparsity"] = apply_sparsity(model, cfg.sparsity)
    state["local"] = apply_local_learning(model, cfg.local_learning)
    apply_attention(model, cfg.attention)
    apply_precision(model, cfg.dtype)
    return state


def clear_mods(model: Any, state: dict[str, Any]) -> None:
    restore_norm(state.get("norm", []))
    for h in state.get("sparsity", []) + state.get("local", []):
        try:
            h.remove()
        except Exception:
            pass
