"""最適化した ``two_axis_s_r3``（最終の設定）の、保有銘柄数の推移を GICS セクター × サイズで数える。

- 銘柄数は、月末のウェイトが :data:`MIN_HOLD`（0.01%）を超える銘柄を数える（``eval_bax`` などの ``n_hold`` と同じ定義）。
  ``n_over_10bp`` は 0.1% を超える銘柄だけの数。
- 区分は、保有と同じ月末の ``attributes/gics``（上 2 桁）と ``attributes/size``（1 = 大型、2 = 中型、3 = 小型）。
- 日付は保有の月末（2012-12-31 〜 2026-07-31）で、リターンの月ではない。

出力（``output/``）: ``hold_counts.csv``（月末 × セクター × サイズ。``n_names``・``n_over_10bp``・``weight``（小数））

実行: ``uv run python -m auto_research_india.bax_export.holdings``（10 秒ほど）
"""

from __future__ import annotations

import warnings

import pandas as pd

from alphaeval import InputStore
from alphaeval.bax import BaxOutput
from auto_research_india.bax_export.brinson import SECTORS, SIZES
from auto_research_india.bax_export.eval_bax import NEW, OUT, ROOT
from auto_research_india.bax_export.eval_elements import SUFFIX

#: 保有とみなすウェイトの下限（これを超える銘柄を数える）
MIN_HOLD: float = 1e-4
#: 小さすぎない保有とみなすウェイトの下限
MIN_VISIBLE: float = 1e-3


def count_holdings(
    held: pd.DataFrame, gics: pd.DataFrame, size: pd.DataFrame
) -> pd.DataFrame:
    """月末ごとに、セクター × サイズの保有銘柄数とウェイトを数える。

    Args:
        held (pd.DataFrame): 月末 × 銘柄のウェイト（小数、非保有は NaN か 0）。
        gics (pd.DataFrame): 月末 × 銘柄の GICS セクター（2 桁）。
        size (pd.DataFrame): 月末 × 銘柄のサイズ（1・2・3）。

    Returns:
        pd.DataFrame: ``date``・``sector``・``size``・``n_names``・``n_over_10bp``・``weight``（小数）。保有の無い組み合わせも
        0 として全部並べる。

    Raises:
        ValueError: 保有しているのに、セクターかサイズの無い銘柄があるとき。

    Examples:
        >>> d = [pd.Timestamp("2021-12-31")]
        >>> h = pd.DataFrame([[0.5, 0.4995, 0.0005, 0.0]], d, list("ABCD"))
        >>> c = count_holdings(h, pd.DataFrame([[40, 40, 40, 45]], d, list("ABCD")), pd.DataFrame([[1, 3, 3, 1]], d, list("ABCD")))
        >>> c[c["n_names"] > 0][["sector", "size", "n_names", "n_over_10bp"]].values.tolist()
        [['Financials', 'Large', 1, 1], ['Financials', 'Small', 2, 1]]
    """
    x = held.rename_axis(index="date", columns="code").stack().rename("weight")
    x = x[x > MIN_HOLD].to_frame()
    for name, panel, labels in (("sector", gics, SECTORS), ("size", size, SIZES)):
        code = panel.rename_axis(index="date", columns="code").stack().reindex(x.index)
        x[name] = code.map(labels)
    if x[["sector", "size"]].isna().any(axis=None):
        raise ValueError("区分の無い保有銘柄があります")
    x["n_over_10bp"] = (x["weight"] > MIN_VISIBLE).astype(int)
    every = pd.MultiIndex.from_product(
        [held.index, SECTORS.values(), SIZES.values()], names=["date", "sector", "size"]
    )
    out = x.groupby(["date", "sector", "size"]).agg(
        n_names=("weight", "size"),
        n_over_10bp=("n_over_10bp", "sum"),
        weight=("weight", "sum"),
    )
    out = out.reindex(every, fill_value=0)
    return out.astype({"n_names": int, "n_over_10bp": int}).reset_index()


def main() -> None:
    """集計して ``output/hold_counts.csv`` に書き出す。"""
    warnings.simplefilter("ignore")
    held = BaxOutput(ROOT / "bax" / "output" / f"{NEW}{SUFFIX}").holdings_panel("wgt_o")
    store = InputStore(ROOT / "input" / "msci_india_imi")
    gics, size = (
        store.alpha(f"attributes/{k}").reindex(index=held.index, columns=held.columns)
        for k in ("gics", "size")
    )
    out = count_holdings(held, gics // 1_000_000, size)
    out.to_csv(OUT / "hold_counts.csv", index=False, float_format="%.6f")
    total = out.groupby("date")[["n_names", "n_over_10bp", "weight"]].sum()
    print(total.describe().round(2).to_string())


if __name__ == "__main__":
    main()
