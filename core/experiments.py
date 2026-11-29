"""実験・比較・自動進化ループ。

ChatGPTが議長として出した「最初の1週間」の計画を、小さく動く形に落とし込む。
- baseline.py   : 基準個体の再現
- optimizer_lab: 更新則の比較
- architecture_lab: 正規化・活性化・スパース化の比較
- evolution.py : 改造→学習→評価→継承の自動ループ
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

from .nn import (
    ACTIVATIONS,
    NORMALIZATIONS,
    OPTIMIZERS,
    PRECISIONS,
    TinyMLP,
    make_data,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments"
RESULTS_FILE = RESULTS_DIR / "results.jsonl"
BEST_FILE = RESULTS_DIR / "best.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "n_hidden": 8,
    "activation": "relu",
    "norm": "none",
    "precision": "fp32",
    "sparsity": 0.0,
    "local_learning": False,
    "lr": 0.01,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "optimizer": "adam",
    "epochs": 160,
    "seed": 0,
}


def normalize_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_CONFIG)
    if cfg:
        out.update(cfg)
    out["n_hidden"] = int(max(2, min(64, out["n_hidden"])))
    out["activation"] = out["activation"] if out["activation"] in ACTIVATIONS else "relu"
    out["norm"] = out["norm"] if out["norm"] in NORMALIZATIONS else "none"
    out["precision"] = out["precision"] if out["precision"] in PRECISIONS else "fp32"
    out["sparsity"] = float(max(0.0, min(0.8, out["sparsity"])))
    out["local_learning"] = bool(out["local_learning"])
    out["lr"] = float(max(1e-5, min(1.0, out["lr"])))
    out["weight_decay"] = float(max(0.0, min(0.1, out["weight_decay"])))
    out["grad_clip"] = float(max(0.0, min(10.0, out["grad_clip"])))
    out["optimizer"] = out["optimizer"] if out["optimizer"] in OPTIMIZERS else "adam"
    out["epochs"] = int(max(10, min(1000, out["epochs"])))
    out["seed"] = int(out["seed"])
    return out


def _accuracy(net: TinyMLP, xs: list[list[float]], ys: list[float]) -> float:
    if not xs:
        return 0.0
    ok = sum(1 for x, y in zip(xs, ys) if (net.predict(x) >= 0.5) == (y >= 0.5))
    return ok / len(xs)


def _loss(net: TinyMLP, xs: list[list[float]], ys: list[float]) -> float:
    if not xs:
        return 0.0
    total = 0.0
    for x, y in zip(xs, ys):
        p = max(1e-9, min(1.0 - 1e-9, net.predict(x)))
        total += -math_log(p if y >= 0.5 else 1.0 - p)
    return total / len(xs)


def math_log(v: float) -> float:
    import math

    return math.log(v)


def train_one_config(cfg: dict[str, Any] | None, label: str = "") -> dict[str, Any]:
    """1つの設定で学習し、数値結果を返す。"""
    c = normalize_config(cfg)
    xs, ys = make_data(480, seed=c["seed"])
    split = int(len(xs) * 0.8)
    train_x, train_y = xs[:split], ys[:split]
    test_x, test_y = xs[split:], ys[split:]
    net = TinyMLP(
        4,
        c["n_hidden"],
        1,
        seed=c["seed"],
        activation=c["activation"],
        norm=c["norm"],
        precision=c["precision"],
        sparsity=c["sparsity"],
        local_learning=c["local_learning"],
    )
    rng = random.Random(c["seed"] + 1)
    history: list[dict[str, float]] = []
    started = time.time()
    for epoch in range(c["epochs"]):
        idx = list(range(len(train_x)))
        rng.shuffle(idx)
        for i in idx:
            net.train_one(
                train_x[i],
                train_y[i],
                lr=c["lr"],
                weight_decay=c["weight_decay"],
                grad_clip=c["grad_clip"],
                optimizer=c["optimizer"],
            )
        if (epoch + 1) % 20 == 0 or epoch == 0:
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": round(_loss(net, test_x, test_y), 5),
                    "acc": round(_accuracy(net, test_x, test_y), 4),
                }
            )
    elapsed = time.time() - started
    result = {
        "label": label or c["optimizer"],
        "config": c,
        "accuracy": round(_accuracy(net, test_x, test_y), 4),
        "loss": round(_loss(net, test_x, test_y), 5),
        "params": net.param_count(),
        "weights_bytes": net.estimated_bytes(),
        "seconds": round(elapsed, 2),
        "history": history,
    }
    save_result(result)
    return result


def save_result(result: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    best = load_best()
    better = (
        not best
        or result["accuracy"] > best.get("accuracy", 0.0)
        or (
            result["accuracy"] == best.get("accuracy")
            and result["loss"] < best.get("loss", float("inf"))
        )
    )
    if better:
        BEST_FILE.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def load_results(limit: int = 200) -> list[dict[str, Any]]:
    if not RESULTS_FILE.exists():
        return []
    rows = []
    for line in RESULTS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def load_best() -> dict[str, Any] | None:
    if not BEST_FILE.exists():
        return None
    try:
        return json.loads(BEST_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def optimizer_lab(base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    b = normalize_config(base)
    out = []
    for i, opt in enumerate(OPTIMIZERS):
        cfg = dict(b, optimizer=opt, seed=b["seed"] + i)
        out.append(train_one_config(cfg, label=f"optimizer:{opt}"))
    return out


def architecture_lab(base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    b = normalize_config(base)
    variants = [
        ("基準", {}),
        ("RMSNorm", {"norm": "rms"}),
        ("tanh", {"activation": "tanh"}),
        ("スパース30%", {"sparsity": 0.3}),
        ("局所学習", {"local_learning": True}),
        ("int8丸め", {"precision": "int8"}),
    ]
    out = []
    for i, (name, patch) in enumerate(variants):
        cfg = dict(b, **patch, seed=b["seed"] + i)
        out.append(train_one_config(cfg, label=f"architecture:{name}"))
    return out


def mutate(cfg: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    c = copy.deepcopy(cfg)
    choice = rng.randrange(7)
    if choice == 0:
        c["lr"] = float(max(1e-4, min(0.2, c["lr"] * rng.choice([0.5, 0.7, 1.4, 2.0]))))
    elif choice == 1:
        c["weight_decay"] = round(max(0.0, min(0.05, c["weight_decay"] + rng.choice([-0.005, 0.005]))), 5)
    elif choice == 2:
        c["grad_clip"] = float(max(0.0, min(5.0, c["grad_clip"] + rng.choice([-0.5, 0.5]))))
    elif choice == 3:
        c["n_hidden"] = int(max(4, min(32, c["n_hidden"] + rng.choice([-2, 2, 4]))))
    elif choice == 4:
        c["activation"] = rng.choice(list(ACTIVATIONS))
    elif choice == 5:
        c["norm"] = rng.choice(list(NORMALIZATIONS))
    else:
        c["optimizer"] = rng.choice(list(OPTIMIZERS))
    return normalize_config(c)


def evolve(
    generations: int = 3,
    population: int = 4,
    base: dict[str, Any] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """改造→学習→評価→継承を自動で回す最小ループ。

    seed を渡すと毎回ちがう改造案を試せる（夜間自動実行用）。
    省略時は従来どおり固定_seed で再現性を保つ。
    """
    rng = random.Random(20261129 if seed is None else seed)
    best = load_best() or {}
    current = normalize_config(best.get("config") or base)
    total = max(1, generations) * max(1, population)
    done = 0
    for gen in range(1, max(1, generations) + 1):
        candidates = [mutate(current, rng) for _ in range(max(1, population))]
        candidates.append(current)
        scored = []
        for i, cfg in enumerate(candidates):
            res = train_one_config(dict(cfg, seed=cfg["seed"] + gen * 100 + i), label=f"evolution:g{gen}:{i}")
            scored.append((res["accuracy"], cfg, res))
            done += 1
            if progress:
                progress(f"世代{gen} 個体{i+1}/{len(candidates)}", done, total)
        scored.sort(key=lambda x: (x[0], -x[2]["loss"]), reverse=True)
        best_acc, best_cfg, best_res = scored[0]
        if best_acc >= current.get("accuracy", 0.0):
            current = normalize_config(dict(best_cfg, accuracy=best_acc))
            current["seed"] = best_cfg["seed"] + 1
    final = load_best() or best_res
    return {"best": final, "generations": generations, "evaluated": done}


def make_report() -> str:
    rows = load_results(500)
    best = load_best() or {}
    lines = [
        "# NN進化ラボ 実験レポート",
        "",
        f"- 実験数: {len(rows)}",
        f"- 最高正解率: {best.get('accuracy', 0.0):.2%}",
        "",
        "| ラベル | 正解率 | 損失 | 時間(s) | Optimizer | 隠れ | 正規化 | 精度 |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    for r in rows[-30:]:
        c = r.get("config", {})
        lines.append(
            "| {label} | {acc:.1%} | {loss} | {sec} | {opt} | {hidden} | {norm} | {prec} |".format(
                label=r.get("label", ""),
                acc=r.get("accuracy", 0.0),
                loss=r.get("loss", 0.0),
                sec=r.get("seconds", 0.0),
                opt=c.get("optimizer", ""),
                hidden=c.get("n_hidden", 0),
                norm=c.get("norm", ""),
                prec=c.get("precision", ""),
            )
        )
    lines += ["", "※ このレポートはローカルの `experiments/results.jsonl` から生成されています。"]
    return "\n".join(lines)
