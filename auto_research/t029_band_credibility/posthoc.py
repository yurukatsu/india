"""t029 の事後の確認（採否には使わない。本命の計算の後に、結果の説明のために足した）。

walk-forward の経路と t014 の差を、暦年ごとに 2 つに分ける（切り捨てた台帳の税後超過、年内の月の合計、%）。

- **選んだ帯の差** = 同じ帯を 2008-01 から続けた t014 の格子のポートフォリオ − t014（本来の帯）。
  12 月の選択が、翌年に良い帯を選べたか。
- **切り替えの差** = 経路 − 同じ帯の格子のポートフォリオ。帯を切り替えると、前の帯の保有を引き継ぐので、
  同じ帯でも保有が違う（経路への依存）。その分の差。

2 つの和は、経路 − t014。新しい計算はしない（保存済みの ``grid_evals.pkl``・``monthly.csv``・
``band_path.csv`` と t014 の ``monthly.csv`` を読むだけ）。結果は ``output/posthoc_yearly.csv``。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t029_band_credibility.posthoc``
"""

from __future__ import annotations

import pickle

import pandas as pd

from auto_research.common.evaluate import trial_monthly
from auto_research.t029_band_credibility.run import OUT, PARENT, point_name


def decompose_years(
    path: pd.Series,
    same_band: dict[int, pd.Series],
    base: pd.Series,
    bands: pd.DataFrame,
) -> pd.DataFrame:
    """経路と t014 の差を、暦年ごとに「選んだ帯の差」と「切り替えの差」に分ける。

    Args:
        path (pd.Series): 経路の月次の ``at_excess_rs``（スコア月 → 小数）。
        same_band (dict[int, pd.Series]): 暦年 → その年に経路が使った帯の、格子のポートフォリオの月次の
            ``at_excess_rs``。
        base (pd.Series): t014（本来の帯）の月次の ``at_excess_rs``。
        bands (pd.DataFrame): 12 月の選択（index = 選んだ年、列 ``enter``・``exit``）。

    Returns:
        pd.DataFrame: 行 = 暦年（と平均の行 ``mean``）、列 ``enter``・``exit``・``path``・``same_band``・
        ``t014``（年内の月の合計、%）・``selection``（same_band − t014）・``switching``（path − same_band）。

    Examples:
        >>> decompose_years(path, {2011: g}, base, bands)  # doctest: +SKIP
    """
    rows = {}
    for year, g in same_band.items():
        sl = slice(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"))
        p = float(path.loc[sl].sum() * 100)
        s = float(g.loc[sl].sum() * 100)
        b = float(base.loc[sl].sum() * 100)
        rows[year] = {
            "enter": float(bands.loc[year - 1, "enter"]),
            "exit": float(bands.loc[year - 1, "exit"]),
            "path": p,
            "same_band": s,
            "t014": b,
            "selection": s - b,
            "switching": p - s,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    mean = table[["path", "same_band", "t014", "selection", "switching"]].mean()
    table.loc["mean"] = mean
    return table


def main() -> None:
    """保存済みの結果から、暦年ごとの分解を ``output/posthoc_yearly.csv`` に書く。

    Returns:
        None
    """
    with open(OUT / "grid_evals.pkl", "rb") as fh:
        evals = pickle.load(fh)
    path = pd.read_csv(OUT / "monthly.csv", index_col=0, parse_dates=True)
    base = trial_monthly(PARENT)
    bands = pd.read_csv(OUT / "band_path.csv", index_col=0)
    same = {
        int(y) + 1: evals[
            point_name(PARENT, float(r["enter"]), float(r["exit"]))
        ].monthly["at_excess_rs"]
        for y, r in bands.iterrows()
    }
    table = decompose_years(path["at_excess_rs"], same, base["at_excess_rs"], bands)
    table.round(4).to_csv(OUT / "posthoc_yearly.csv")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
