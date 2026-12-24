"""``two_axis_s_r3`` を 5 分位に離散化したスコアを、bax の alpha 入力の形式で書き出す。

各月の構成銘柄を 5 分位に分け、分位ごとに決めた期待リターンを置く（``two_axis_s_r3_q5``）。

====== ===================== ==========
分位    月内の順位             値
====== ===================== ==========
Q5      上位 20%               +0.50
Q4      20〜40%                +0.25
Q3      40〜60%                0
Q2      60〜80%                −0.25
Q1      下位 20%               −0.50
====== ===================== ==========

書き出し済みの ``two_axis_s_r3/*.dat`` だけから作る（元のスコアを計算し直さないので、封印は関係しない）。
分位の切り方は :mod:`auto_research_india.common.standalone` と同じで、``(順位 − 0.5) ÷ 銘柄数`` を 5 等分する。

実行::

    uv run python -m auto_research_india.bax_export.discretize
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.dates import to_timestamp
from alphaeval.io import read_score_file
from auto_research_india.bax_export import run as bx

SOURCE: str = "two_axis_s_r3"
NAME: str = f"{SOURCE}_q5"
#: Q1（低い）〜 Q5（高い）に置く期待リターン
VALUES: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5)


def discretize(z: pd.DataFrame, values: Sequence[float] = VALUES) -> pd.DataFrame:
    """各月の値を分位に分け、分位ごとの値に置き換える。

    Args:
        z (pd.DataFrame): スコア月 × 銘柄の値（高いほど良い）。
        values (Sequence[float]): 低い分位から順の値。長さが分位の数になる。

    Returns:
        pd.DataFrame: ``z`` と同じ形。値の無い銘柄は NaN のまま。同じ値の銘柄は同じ分位に入る。

    Examples:
        >>> z = pd.DataFrame([[0.1, 0.9, 0.5, 0.3, 0.7, float("nan")]])
        >>> discretize(z).iloc[0].tolist()
        [-0.5, 0.5, 0.0, -0.25, 0.25, nan]
    """
    n = z.notna().sum(axis=1)
    pct = (z.rank(axis=1) - 0.5).div(n, axis=0)
    q = np.floor(pct * len(values)).clip(0, len(values) - 1)
    lookup = np.asarray(values, dtype=float)
    out = np.full(z.shape, np.nan)
    ok = q.notna().to_numpy()
    out[ok] = lookup[q.to_numpy()[ok].astype(int)]
    return pd.DataFrame(out, index=z.index, columns=z.columns)


def read_scores(folder: Path) -> pd.DataFrame:
    """``YYYYMM.dat`` のフォルダを、スコア月 × 銘柄の表に読む。

    Args:
        folder (Path): スコアのフォルダ。

    Returns:
        pd.DataFrame: スコア月（月末）× 銘柄。

    Examples:
        >>> read_scores(bx.COMPOSITE_DIR / SOURCE).shape[0]  # doctest: +SKIP
        223
    """
    rows = {
        to_timestamp(int(p.stem)): read_score_file(p)
        for p in sorted(folder.glob("*.dat"))
    }
    return pd.DataFrame(rows).T.sort_index()


def main() -> None:
    """:data:`SOURCE` を読み、離散化して :data:`NAME` に書き出す。"""
    q = discretize(read_scores(bx.COMPOSITE_DIR / SOURCE))
    months = bx.write_values(q, bx.COMPOSITE_DIR / NAME, NAME)
    share = q.stack().value_counts(normalize=True).sort_index()
    print(f"{NAME}: {len(months)} files, {months[0]}–{months[-1]}")
    print(share.round(4).to_string())


if __name__ == "__main__":
    main()
