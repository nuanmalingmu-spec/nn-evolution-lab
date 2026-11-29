"""GPU/実行環境の検査。

torch が入っていないローカルでも例外を出さず、Colab では T4/FP16 の確認に使う。
ChatGPT 議長の「初日: environment.py・GPU検査」に対応する。
"""
from __future__ import annotations

import json
from typing import Any


def check() -> dict[str, Any]:
    out: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "cuda_available": False,
        "device": None,
        "capability": None,
        "memory_gib": None,
        "bf16_supported": False,
        "fp16_supported": False,
    }
    try:
        import torch
    except ImportError:
        return out

    out["torch_available"] = True
    out["torch_version"] = torch.__version__
    out["cuda_available"] = bool(torch.cuda.is_available())
    if not out["cuda_available"]:
        return out

    out["device"] = torch.cuda.get_device_name(0)
    out["capability"] = list(torch.cuda.get_device_capability(0))
    free, total = torch.cuda.mem_get_info()
    out["memory_gib"] = {
        "free": round(free / 1024**3, 2),
        "total": round(total / 1024**3, 2),
    }
    out["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    # sm_75(T4)以降のTensor CoreはFP16に対応する
    out["fp16_supported"] = out["capability"][0] >= 7
    return out


def assert_colab_ready() -> dict[str, Any]:
    """ColabでGPUが使えるかを検査し、結果を返す。"""
    info = check()
    if not info["cuda_available"]:
        raise RuntimeError("CUDA GPUが見つかりません。ColabのランタイムをGPUに切り替えてください。")
    if not info["fp16_supported"]:
        raise RuntimeError("このGPUはFP16 Tensor Core非対応です。構成を見直してください。")
    if info["memory_gib"]["total"] < 7.0:
        raise RuntimeError(f"VRAMが不足しています: {info['memory_gib']['total']}GiB")
    return info


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
