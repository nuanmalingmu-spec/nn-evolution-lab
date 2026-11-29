# Mojoカーネルの雛形（実験用）
# PyTorch側の forward hook と同じ「小さい活性を0にする」処理を、
# 将来的に独自カーネルとして差し替えるための置き場所。
#
# Colab: !pip install max -> import mojo.notebook でセル実行
# ローカル: Mojoが無い場合は Python フック(engine/mods.py)を使う

fn sparse_topk_mask(values: Tensor, keep: Int) -> Tensor:
    """TODO: Top-Kマスクを返すカーネル。
    まずは mods.apply_sparsity() の動作を確認してから実装する。
    """
    return values
