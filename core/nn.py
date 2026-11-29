"""最小ニューラルネットワークと「数値改造」の実験用カーネル。

外部ライブラリ不要（Python標準ライブラリのみ）。
目的は大規模モデルの再現ではなく、Optimizer / 正規化 / 勾配制御 / 数値精度 /
動的スパース化 / 局所学習 を 1 変数ずつ差し替えて比較できること。
"""
from __future__ import annotations

import math
import random
from typing import Any, Iterable

ACTIVATIONS = ("relu", "tanh", "sigmoid", "linear")
NORMALIZATIONS = ("none", "rms")
OPTIMIZERS = ("sgd", "momentum", "adam")
PRECISIONS = ("fp32", "fp16", "int8")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-_clamp(z, -30.0, 30.0)))


def activate(z: float, kind: str) -> float:
    if kind == "relu":
        return max(0.0, z)
    if kind == "tanh":
        return math.tanh(z)
    if kind == "sigmoid":
        return _sigmoid(z)
    return z


def activate_grad(z: float, a: float, kind: str) -> float:
    if kind == "relu":
        return 1.0 if z > 0.0 else 0.0
    if kind == "tanh":
        return 1.0 - a * a
    if kind == "sigmoid":
        return a * (1.0 - a)
    return 1.0


def quantize(v: float, precision: str) -> float:
    """数値精度の簡易シミュレーション（学習挙動の比較用）。"""
    if precision == "fp16":
        step = 2.0**-10  # おおよその fp16 相対精度的丸め
        return round(v / step) * step
    if precision == "int8":
        step = 2.0**-6
        return _clamp(round(v / step) * step, -2.0, 2.0)
    return v


class TinyMLP:
    """2層MLP。重み・勾配・Optimizer状態を明示的に保持する。"""

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        n_out: int = 1,
        *,
        seed: int = 0,
        activation: str = "relu",
        norm: str = "none",
        precision: str = "fp32",
        sparsity: float = 0.0,
        local_learning: bool = False,
        eps: float = 1e-5,
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if norm not in NORMALIZATIONS:
            raise ValueError(f"norm must be one of {NORMALIZATIONS}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if not 0.0 <= sparsity < 1.0:
            raise ValueError("sparsity must be in [0, 1)")

        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / max(1, n_in))
        s2 = math.sqrt(2.0 / max(1, n_hidden))
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.activation = activation
        self.norm = norm
        self.precision = precision
        self.sparsity = sparsity
        self.local_learning = local_learning
        self.eps = eps

        self.W1 = [[rng.gauss(0.0, s1) for _ in range(n_in)] for _ in range(n_hidden)]
        self.b1 = [0.0] * n_hidden
        self.W2 = [[rng.gauss(0.0, s2) for _ in range(n_hidden)] for _ in range(n_out)]
        self.b2 = [0.0] * n_out
        # 局所学習用の固定フィードバック行列（逆伝播の W2^T の代わり）
        self.feedback = [[rng.gauss(0.0, s2) for _ in range(n_out)] for _ in range(n_hidden)]
        self.t = 0
        self._m = self._zero_like()
        self._v = self._zero_like()

    def _zero_like(self) -> dict[str, list]:
        return {
            "W1": [[0.0] * self.n_in for _ in range(self.n_hidden)],
            "b1": [0.0] * self.n_hidden,
            "W2": [[0.0] * self.n_hidden for _ in range(self.n_out)],
            "b2": [0.0] * self.n_out,
        }

    def param_count(self) -> int:
        return (
            self.n_hidden * self.n_in
            + self.n_hidden
            + self.n_out * self.n_hidden
            + self.n_out
        )

    def estimated_bytes(self) -> int:
        """モデル重みのみの概算バイト数（比較用）。"""
        scale = {"fp32": 4, "fp16": 2, "int8": 1}[self.precision]
        return self.param_count() * scale

    def forward(self, x: list[float]) -> tuple[list[float], dict[str, list[float]]]:
        z1 = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(self.W1, self.b1)]
        a1 = [activate(z, self.activation) for z in z1]
        if self.norm == "rms":
            rms = math.sqrt(sum(v * v for v in a1) / max(1, len(a1)) + self.eps)
            a1 = [v / rms for v in a1]
        if self.sparsity > 0.0:
            keep = max(1, int(len(a1) * (1.0 - self.sparsity)))
            top = sorted(range(len(a1)), key=lambda i: abs(a1[i]), reverse=True)[:keep]
            mask = set(top)
            a1 = [v if i in mask else 0.0 for i, v in enumerate(a1)]
        z2 = [sum(w * a for w, a in zip(row, a1)) + b for row, b in zip(self.W2, self.b2)]
        y = [_sigmoid(z) for z in z2]
        return y, {"x": list(x), "a1": a1, "z1": z1}

    def predict(self, x: list[float]) -> float:
        return self.forward(x)[0][0]

    def train_one(
        self,
        x: list[float],
        target: float,
        *,
        lr: float,
        weight_decay: float = 0.0,
        grad_clip: float = 0.0,
        optimizer: str = "adam",
    ) -> float:
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        y, cache = self.forward(x)
        dy = [(yi - (1.0 if i == 0 else target)) for i, yi in enumerate(y)]
        # 1出力のみ使用するので 2出力目以降の誤差は捨てる
        dy = [y[0] - target] + [0.0] * (self.n_out - 1)

        a1 = cache["a1"]
        z1 = cache["z1"]
        gW2 = [[dy[o] * a1[h] for h in range(self.n_hidden)] for o in range(self.n_out)]
        gb2 = list(dy)

        if self.local_learning:
            dz1 = [
                sum(self.feedback[h][o] * dy[o] for o in range(self.n_out))
                * activate_grad(z1[h], a1[h], self.activation)
                for h in range(self.n_hidden)
            ]
        else:
            dz1 = [
                sum(self.W2[o][h] * dy[o] for o in range(self.n_out))
                * activate_grad(z1[h], a1[h], self.activation)
                for h in range(self.n_hidden)
            ]
        gW1 = [[dz1[h] * x[i] for i in range(self.n_in)] for h in range(self.n_hidden)]
        gb1 = list(dz1)

        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
        if grad_clip > 0.0:
            norm = math.sqrt(
                sum(g * g for key in grads for row in _rows(grads[key]) for g in row)
            )
            if norm > grad_clip:
                scale = grad_clip / norm
                for key in grads:
                    for row in _rows(grads[key]):
                        for j in range(len(row)):
                            row[j] *= scale

        self.t += 1
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        for key in ("W1", "b1", "W2", "b2"):
            for row_p, row_g, row_m, row_v in zip(
                _rows(params[key]), _rows(grads[key]), _rows(self._m[key]), _rows(self._v[key])
            ):
                for j, (w, g) in enumerate(zip(row_p, row_g)):
                    g = g + weight_decay * w
                    if optimizer == "sgd":
                        delta = lr * g
                    elif optimizer == "momentum":
                        row_m[j] = 0.9 * row_m[j] + g
                        delta = lr * row_m[j]
                    else:
                        row_m[j] = 0.9 * row_m[j] + 0.1 * g
                        row_v[j] = 0.999 * row_v[j] + 0.001 * g * g
                        mhat = row_m[j] / (1.0 - 0.9 ** self.t)
                        vhat = row_v[j] / (1.0 - 0.999 ** self.t)
                        delta = lr * mhat / (math.sqrt(vhat) + 1e-8)
                    row_p[j] = quantize(w - delta, self.precision)
        loss = -math.log(max(1e-9, y[0] if target > 0.5 else 1.0 - y[0]))
        return loss


def _rows(obj: Any) -> Iterable[list]:
    """行列(list[list])もベクトル(list[float])も行のリストとして返す。"""
    if obj and isinstance(obj[0], list):
        return obj
    return [obj]  # type: ignore[list-item]


def make_data(n: int = 400, seed: int = 0) -> tuple[list[list[float]], list[float]]:
    """非線形（XOR風）分類データを作る。入力4次元・ラベル0/1。"""
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[float] = []
    for _ in range(n):
        a = rng.uniform(-1.0, 1.0)
        b = rng.uniform(-1.0, 1.0)
        label = 1.0 if a * b < 0.0 else 0.0  # 象限（XOR）分類
        xs.append([a, b, a * b, a * a + b * b])
        ys.append(label)
    return xs, ys
