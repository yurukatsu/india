"""1 年分の超過を、銘柄ごとの寄与に分けて「なぜ勝ったか（負けたか）」を調べる（資料 7 の 2023 年の節）。

銘柄の寄与は、毎月の「アクティブウェイト ×（銘柄のリターン − BM のリターン）」の 1 年の単純な合計。全銘柄を足すと、その年の
コスト前の超過になる（現金と端数の分だけ、bax の超過と 0.2% ほどずれる）。ウェイトとリターンは Brinson 型の分解
（:func:`..bax_export.brinson.load_inputs`）と同じものを使う。

グループの寄与（:func:`group_table`）は互いに重なる。どの銘柄が効いたかを見た後に選んだグループなので、検証ではなく説明に使う。

出力（``docs/share/data/``）: ``year_<年>_stocks.csv``（銘柄ごと）、``year_<年>_groups.csv``（グループごと）、``year_<年>_monthly.csv``（月ごと）

実行: ``uv run python -m auto_research_india.share.year_review --year 2023``（30 秒ほど。``bax/output``・``data/map_code``・
``data/shareholdings`` が必要）
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from alphaeval.io import InputStore
from auto_research_india.bax_export.brinson import SECTORS, SIZES, load_inputs
from auto_research_india.bax_export.eval_bax import ROOT, group_flags
from auto_research_india.bax_export.eval_elements import SUFFIX
from auto_research_india.share.build import OUT_DIR

VERSIONS: dict[str, str] = {"india": "two_axis_s_r3", "india-old": "comp_ew"}
#: 銘柄名に含まれる語 → グループ名（Ambuja Cements と ACC は 2022 年に Adani の傘下に入った）
ADANI: str = r"ADANI|^AMBUJA CEMENTS$|^ACC$"
#: 前年末のスコアの順位を付けるもの（資料の名前 → ファイル）
SCORES: dict[str, str] = {
    "india": "two_axis_s_r3",
    "fundamentals": "sleeve_d",
    "revisions": "sleeve_a_fill",
    "market": "sleeve_b",
    "10 signals": "axis_s_r3",
}


def contributions(wp: pd.DataFrame, wb: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """銘柄 × 月の、BM に対する寄与（%）。

    Args:
        wp (pd.DataFrame): 月 × 銘柄のポートフォリオのウェイト（小数、月初）。
        wb (pd.DataFrame): 同じ形の BM のウェイト。
        r (pd.DataFrame): 同じ形の当月のリターン（欠けは 0 とみなす）。

    Returns:
        pd.DataFrame: 月 × 銘柄。横に足すと、その月のコスト前の超過（%）になる。

    Examples:
        >>> one = lambda *v: pd.DataFrame([v], columns=list("AB"))
        >>> contributions(one(1.0, 0.0), one(0.5, 0.5), one(0.10, 0.02)).round(2).iloc[0].tolist()
        [2.0, 2.0]
    """
    x = r.fillna(0.0)
    return (wp - wb) * x.sub((wb * x).sum(axis=1), axis=0) * 100


def stock_names(year: int) -> pd.Series:
    """銘柄 → 会社名（その年の各月の対応表から。SEDOL の先頭 6 桁でつなぐ）。

    Args:
        year (int): 年。

    Returns:
        pd.Series: ``bid`` → 名前。後の月の名前を優先する。

    Examples:
        >>> stock_names(2023)["INDEHO1"]  # doctest: +SKIP
        'REC'
    """
    names: dict[str, str] = {}
    for month in range(1, 13):
        codes = pd.read_pickle(
            ROOT / "data" / "map_code" / f"{year}{month:02d}.pkl"
        ).apply(lambda c: c.astype(str).str.strip())
        held = pd.read_csv(ROOT / "data" / "shareholdings" / f"{year}{month:02d}.csv")
        held = held.dropna(subset=["sedol"])
        by_sedol = held.set_index(held["sedol"].astype(str).str[:6])["name"]
        by_sedol = by_sedol[~by_sedol.index.duplicated()]
        found = codes.set_index("bid")["sedol"].str[:6].map(by_sedol).dropna()
        names.update(found.to_dict())
    return pd.Series(names, name="name")


def group_table(c: pd.DataFrame, masks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """グループごとの寄与の合計（%）。グループは重なってよい。

    Args:
        c (pd.DataFrame): :func:`contributions` の表。
        masks (dict[str, pd.DataFrame]): グループ名 → 月 × 銘柄の真偽。

    Returns:
        pd.DataFrame: ``group``・``contribution``。先頭の行は全銘柄の合計。

    Examples:
        >>> c = pd.DataFrame({"A": [1.0, 2.0], "B": [0.5, 0.5]})
        >>> group_table(c, {"only A": pd.DataFrame({"A": [True, False], "B": [False, False]})}).values.tolist()
        [['total', 4.0], ['only A', 1.0]]
    """
    rows = [("total", c.sum().sum())]
    rows += [(k, c.where(m).sum().sum()) for k, m in masks.items()]
    return pd.DataFrame(rows, columns=["group", "contribution"])


def review(name: str, year: int) -> dict[str, pd.DataFrame]:
    """1 本の最適化の、1 年分の表を作る。

    Args:
        name (str): :data:`VERSIONS` の名前。
        year (int): 年。

    Returns:
        dict[str, pd.DataFrame]: ``stocks``・``groups``・``monthly``（どれも ``name`` 列付き）。

    Examples:
        >>> review("india", 2023)["groups"]  # doctest: +SKIP
    """
    d = load_inputs(f"{VERSIONS[name]}{SUFFIX}")
    wp, wb, r, gics, size = (
        d[k].loc[str(year)] for k in ("wp", "wb", "r", "gics", "size")
    )
    c = contributions(wp, wb, r)
    before = c.index - pd.offsets.MonthEnd(1)
    store = InputStore(ROOT / "input" / "msci_india_imi")
    psu = group_flags(store, before)["psu"].set_axis(c.index)
    psu = psu.reindex(columns=c.columns).fillna(False).astype(bool)
    label = stock_names(year).reindex(c.columns)
    adani = c.columns.isin(label.index[label.str.contains(ADANI).fillna(False)])
    financials = gics == 40
    masks = {
        "Small and mid financials": financials & (size >= 2),
        "Large financials": financials & (size == 1),
        "Adani group": pd.DataFrame([adani] * len(c), index=c.index, columns=c.columns),
        "Government-owned (>= 50%)": psu,
        "Not in the benchmark": wb == 0,
    }
    stocks = pd.DataFrame(
        {
            "stock": label,
            "contribution": c.sum(),
            "weight": wp.mean() * 100,
            "bm_weight": wb.mean() * 100,
            "stock_return": ((1 + r.fillna(0.0)).prod() - 1) * 100,
            "sector": gics.ffill().iloc[-1].map(SECTORS),
            "size": size.ffill().iloc[-1].map(SIZES),
            "adani": adani,
        }
    )
    for k, folder in SCORES.items():
        s = store.alpha(f"composite/{folder}").loc[before[0]]
        stocks[f"pct_{k}"] = s.rank(pct=True).reindex(stocks.index)
    stocks = stocks[(stocks["weight"] > 0) | (stocks["bm_weight"] > 0)]
    monthly = pd.DataFrame(
        {"excess": c.sum(axis=1), "adani": c.where(masks["Adani group"]).sum(axis=1)}
    )
    tables = {
        "stocks": stocks.sort_values("contribution", ascending=False)
        .rename_axis("bid")
        .reset_index(),
        "groups": group_table(c, masks),
        "monthly": monthly.rename_axis("month").reset_index(),
    }
    return {k: t.assign(name=name) for k, t in tables.items()}


def main() -> None:
    """:data:`VERSIONS` の 2 本を並列に計算して書き出す。"""
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2023)
    year = parser.parse_args().year
    with ThreadPoolExecutor(2) as pool:
        parts = list(pool.map(lambda n: review(n, year), VERSIONS))
    for k in ("stocks", "groups", "monthly"):
        t = pd.concat([p[k] for p in parts], ignore_index=True)
        t.to_csv(OUT_DIR / f"year_{year}_{k}.csv", index=False)
        print("==", k, t.shape)


if __name__ == "__main__":
    main()
