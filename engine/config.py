"""0.5B進化エンジンの設定とVRAM試算。

方針: 8Bに固定するのではなく、0.5Bを出発点に段階的にパラメータを増やす。
そのとき「どこを削れば同じ8GBで動くか」を数値で判断するための計算を持つ。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1}


@dataclass
class EvolutionConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B"
    params_b: float = 0.5
    hidden: int = 896
    layers: int = 24
    seq_len: int = 512
    micro_bs: int = 1
    accum: int = 16
    dtype: str = "fp16"  # T4(sm_75)はBF16非対応。まずFP16を採用する
    vocab_size: int = 151936
    fp32_master: bool = False  # 実装依存。必要な場合だけFP32マスター重みを持つ
    optimizer: str = "adamw8bit"  # adamw8bit / adamw / adafactor
    lr: float = 1e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    checkpointing: bool = True
    cpu_offload: bool = False
    # 改造するつまみ（1変数ずつ変えること）
    norm: str = "layer"  # layer / rms
    activation: str = "default"  # default / gelu / swish
    sparsity: float = 0.0  # MLP中間活性の上位保持率の削る割合
    attention: str = "default"  # default / lite
    local_learning: bool = False
    target_vram_gb: float = 8.0
    steps: int = 20
    eval_interval: int = 10
    seed: int = 0
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvolutionConfig":
        base = cls()
        for k, v in data.items():
            if hasattr(base, k):
                setattr(base, k, v)
        return base


def estimate_vram(cfg: EvolutionConfig) -> dict[str, float]:
    """パラメータ・勾配・Optimizer状態・活性値の概算GB。

    実測ではなく設計用の目安。実測は trainer.py の nvidia-smi / torch.cuda で取る。
    """
    p = max(0.01, cfg.params_b) * 1e9
    dtype_bytes = DTYPE_BYTES.get(cfg.dtype, 2)
    weights = p * dtype_bytes / 1024**3
    grads = p * dtype_bytes / 1024**3
    if cfg.optimizer == "adamw8bit":
        opt = p * 2 / 1024**3
    elif cfg.optimizer == "adafactor":
        opt = p * 0.5 / 1024**3
    else:
        opt = p * 8 / 1024**3
    act_factor = 2.0 if cfg.checkpointing else 10.0
    act = (
        cfg.seq_len
        * cfg.hidden
        * cfg.layers
        * cfg.micro_bs
        * dtype_bytes
        * act_factor
        / 1024**3
    )
    # logitsは語彙数に比例する。Batch8・seq512・vocab151936・FP32なら約2.49GBになる。
    logits = cfg.micro_bs * cfg.seq_len * cfg.vocab_size * dtype_bytes / 1024**3
    master = p * 4 / 1024**3 if cfg.fp32_master else 0.0
    overhead = 0.6
    if cfg.cpu_offload:
        opt = max(0.0, opt - p * 1.5 / 1024**3)
    total = weights + grads + master + opt + act + logits + overhead
    return {
        "weights_gb": round(weights, 3),
        "grads_gb": round(grads, 3),
        "fp32_master_gb": round(master, 3),
        "optimizer_gb": round(opt, 3),
        "activations_gb": round(act, 3),
        "logits_gb": round(logits, 3),
        "overhead_gb": round(overhead, 3),
        "total_gb": round(total, 3),
        "fits_8gb": total <= cfg.target_vram_gb,
    }


def scale_plan(params_b: float, target_gb: float = 8.0) -> list[str]:
    """パラメータ増加時に同じVRAMで動かすための削り順。"""
    cfg = EvolutionConfig(params_b=params_b, target_vram_gb=target_gb)
    steps = []
    if not estimate_vram(cfg)["fits_8gb"]:
        steps.append("AdamW → AdamW8bit（Optimizer状態を1/4に）")
        cfg.optimizer = "adamw8bit"
    if not estimate_vram(cfg)["fits_8gb"]:
        steps.append("gradient_checkpointing を有効化（活性値を大幅削減）")
        cfg.checkpointing = True
    if not estimate_vram(cfg)["fits_8gb"] and cfg.fp32_master:
        steps.append("FP32マスター重みを外す（実装依存。必要なら最後に復帰を検討）")
        cfg.fp32_master = False
    if not estimate_vram(cfg)["fits_8gb"]:
        steps.append("Optimizer状態をCPUへオフロード")
        cfg.cpu_offload = True
    if not estimate_vram(cfg)["fits_8gb"]:
        steps.append("学習対象を選択的（一部レイヤーのみ）に切り替え")
        cfg.params_b = params_b * 0.7
    if not estimate_vram(cfg)["fits_8gb"]:
        steps.append("シーケンス長を512→256に短縮")
        cfg.seq_len = 256
    steps.append("ここまでで目標VRAM内に収める。0.5B固定ではなく段階的に拡張する。")
    return steps


def mutate(cfg: EvolutionConfig, rng: Any) -> EvolutionConfig:
    """1変数だけ変更する安全な突然変異。"""
    import copy
    import random

    r = rng if isinstance(rng, random.Random) else random
    keys = ("lr", "weight_decay", "grad_clip", "norm", "activation", "sparsity", "attention", "seq_len")
    choice = 7
    for _ in range(12):
        c = copy.deepcopy(cfg)
        choice = r.randrange(8)
        if choice == 0:
            c.lr = float(max(1e-6, min(1e-3, c.lr * r.choice([0.5, 0.7, 1.5, 2.0]))))
        elif choice == 1:
            c.weight_decay = round(max(0.0, min(0.1, c.weight_decay + r.choice([-0.005, 0.005]))), 5)
        elif choice == 2:
            c.grad_clip = float(max(0.1, min(5.0, c.grad_clip + r.choice([-0.3, 0.3]))))
        elif choice == 3:
            c.norm = r.choice(["layer", "rms"])
        elif choice == 4:
            c.activation = r.choice(["default", "gelu", "swish"])
        elif choice == 5:
            c.sparsity = float(r.choice([0.0, 0.1, 0.2, 0.3]))
        elif choice == 6:
            c.attention = r.choice(["default", "lite"])
        else:
            c.seq_len = int(r.choice([256, 384, 512]))
        if any(getattr(c, k) != getattr(cfg, k) for k in keys):
            break
    else:
        c = copy.deepcopy(cfg)
        c.norm = "rms" if cfg.norm == "layer" else "layer"
        choice = 3
    c.tags = list(c.tags) + [f"m{choice}"]
    return c
