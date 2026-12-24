"""a10: 税前の BM 超過が、どれだけ少数の銘柄に頼っているか（開発期間）。

税前の超過 ``port − bm`` は、銘柄ごとの寄与 ``(w_i − b_i) · (r_i − r_bm)`` の和に分けられる（``Σ(w − b) = 0`` なので）。
``w`` はポートフォリオ、``b`` は BM のウェイト（判断月 ``t``）、``r`` は翌月のリターン。

- 寄与を開発期間で足し、大きい順に並べて、上位 N 銘柄が合計の何割か、上位 N 銘柄（とつり合いのため下位 N 銘柄）を
  除くと超過がどれだけ残るかを見る。
- 除くのは寄与の足し算から外すだけ（組み直しはしない）。上位を除いた値は、当たりを外した場合の下限の目安。

実行: ``uv run python -m auto_research.analysis.a10_concentration.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data

OUT = Path(__file__).resolve().parent / "output"
TRIALS = ("t014", "t022", "t031", "t032", "t055", "t057", "t059", "t062")
TOPS = (1, 2, 5, 10, 20)


def contributions(weights: pd.DataFrame) -> pd.Series:
    """開発期間の銘柄ごとの税前の超過への寄与（%、13 年の合計）。

    Args:
        weights (pd.DataFrame): 判断月 × 銘柄のウェイト。

    Returns:
        pd.Series: 銘柄 → 寄与（大きい順）。合計は開発期間の税前の超過の月次の合計 × 100。

    Examples:
        >>> contributions(w).sum()  # doctest: +SKIP
    """
    months = weights.index[
        (weights.index >= config.EVAL_START) & (weights.index <= config.DEV_END)
    ]
    rtn = data.returns("rtn")
    nxt = months + pd.offsets.MonthEnd(1)
    bm = data.benchmark().reindex(index=months).fillna(0.0)
    cols = weights.columns.union(bm.columns)
    w = weights.reindex(index=months, columns=cols).fillna(0.0).to_numpy()
    b = bm.reindex(columns=cols).fillna(0.0).to_numpy()
    r = rtn.reindex(index=nxt, columns=cols).fillna(0.0).to_numpy()
    r_bm = (b * r).sum(axis=1, keepdims=True)
    c = ((w - b) * (r - r_bm)).sum(axis=0) * 100
    return pd.Series(c, index=cols).sort_values(ascending=False)


def main() -> None:
    """候補ごとに、寄与の集中の表を作る。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    years = 13.0
    rows, tops = {}, {}
    for k in TRIALS:
        w = pd.read_pickle(min(config.AR_DIR.glob(f"{k}_*/output/weights.pkl")))
        c = contributions(w)
        total = float(c.sum())
        row = {"pretax_per_year": total / years, "names_positive": float((c > 0).sum())}
        for n in TOPS:
            row[f"top{n}_share"] = float(c.iloc[:n].sum() / total)
            row[f"ex_top{n}_per_year"] = float((total - c.iloc[:n].sum()) / years)
            row[f"ex_top_bottom{n}_per_year"] = float(
                (total - c.iloc[:n].sum() - c.iloc[-n:].sum()) / years
            )
        rows[k] = row
        tops[k] = c.iloc[:10].round(2)
    table = pd.DataFrame(rows).T
    table.to_csv(OUT / "concentration.csv", float_format="%.4f")
    print(table.round(3).T.to_string())
    top = pd.concat({k: v.reset_index() for k, v in tops.items()}, axis=1)
    top.to_csv(OUT / "top10_names.csv")
    print(top.to_string())


if __name__ == "__main__":
    main()
