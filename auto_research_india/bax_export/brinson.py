"""最適化した 2 本（``two_axis_s_r3``・``comp_ew``、最終の設定）の、GICS とサイズによる Brinson 型の要因分解。

超過リターン（コスト前、ドル建て、対 MSCI India）を、毎月、前月末のウェイトと区分で次の 2 つに分ける。

- 配分効果 = Σ_g (w_p,g − w_b,g) × (R_g − R_b)
- 銘柄選択効果 = Σ_g w_p,g × (R_p,g − R_g)（交差項を含む）

``R_g`` は区分 g の基準リターンで、BM の中の区分 g のリターン。**BM に区分 g の銘柄が無いとき（小型株など）は、
ユニバース（MSCI India IMI 相当）の区分 g の時価総額加重リターンを使う**（:func:`reference_weights`）。

区分は 3 通り。

- ``gics``: GICS セクター（2 桁、11 区分）
- ``size``: サイズ（大型・中型・小型。``attributes/size`` の 1・2・3）
- ``size_gics``: サイズの配分 → サイズの中のセクター配分 → その中の銘柄選択、の入れ子（:func:`nested_effects`）

銘柄のリターンは bax の ``me`` ファイル（ルピー建て）に、BM のリターンが ``st_prfm.dat`` と一致する月ごとの為替を掛けたもの。
ウェイトの合計が 1 に満たない分（現金）と端数は ``residual`` に出す。

出力（``output/``）: ``brinson_groups.csv``（スコア × 区分け × 期間 × 区分）、``brinson_totals.csv``（効果の合計と t）、
``brinson_monthly.csv``（効果の月次）、``brinson_vs_barra.csv``（各効果の振れが、Barra の分解のどこに入っているか）

実行: ``uv run python -m auto_research_india.bax_export.brinson``（20 秒ほど）
"""

from __future__ import annotations

import warnings

import pandas as pd

from alphaeval import InputStore
from alphaeval.bax import BaxOutput, factor_attribution
from alphaeval.event import newey_west_t
from auto_research_india.bax_export.eval_bax import (
    BASE,
    NEW,
    NW_LAG,
    OUT,
    PERIODS,
    RISK_MODEL,
    ROOT,
    ann,
)
from auto_research_india.bax_export.eval_elements import SUFFIX

#: BM での比率がこれ以下の区分は「BM に無い」とみなす
MIN_WEIGHT: float = 1e-6
SIZES: dict[int, str] = {1: "Large", 2: "Mid", 3: "Small"}
SECTORS: dict[int, str] = {
    10: "Energy",
    15: "Materials",
    20: "Industrials",
    25: "Consumer Discretionary",
    30: "Consumer Staples",
    35: "Health Care",
    40: "Financials",
    45: "Information Technology",
    50: "Communication Services",
    55: "Utilities",
    60: "Real Estate",
}


def reference_weights(wb: pd.Series, univ: pd.Series, label: pd.Series) -> pd.Series:
    """区分ごとの基準リターンを測るときの、区分の中のウェイト（区分ごとに合計 1）。

    BM にその区分の銘柄があれば BM のウェイト、無ければユニバースの時価総額ウェイトを使う。

    Args:
        wb (pd.Series): 銘柄 → BM のウェイト。
        univ (pd.Series): 銘柄 → ユニバースの時価総額ウェイト。
        label (pd.Series): 銘柄 → 区分。

    Returns:
        pd.Series: 銘柄 → 区分の中のウェイト。

    Examples:
        >>> i = list("ABC")
        >>> reference_weights(pd.Series([0.5, 0.5, 0.0], i), pd.Series([0.4, 0.4, 0.2], i), pd.Series([1, 1, 3], i)).tolist()
        [0.5, 0.5, 1.0]
    """
    in_bm = wb.groupby(label).transform("sum") > MIN_WEIGHT
    w = wb.where(in_bm, univ)
    return w / w.groupby(label).transform("sum")


def brinson_effects(
    wp: pd.Series, wb: pd.Series, r: pd.Series, univ: pd.Series, label: pd.Series
) -> pd.DataFrame:
    """1 か月分の配分効果と銘柄選択効果を、区分ごとに出す。

    Args:
        wp (pd.Series): 銘柄 → ポートフォリオのウェイト（前月末）。
        wb (pd.Series): 銘柄 → BM のウェイト（前月末）。
        r (pd.Series): 銘柄 → 当月のリターン（小数）。
        univ (pd.Series): 銘柄 → ユニバースの時価総額ウェイト（前月末）。
        label (pd.Series): 銘柄 → 区分（前月末）。

    Returns:
        pd.DataFrame: 区分 × ``wp``・``wb``（比率）、``rp``・``rb``（保有銘柄と基準のリターン）、``allocation``・``selection``（小数）。

    Examples:
        >>> i = list("ABC")
        >>> e = brinson_effects(pd.Series([0.2, 0.5, 0.3], i), pd.Series([0.5, 0.5, 0.0], i), pd.Series([0.0, 0.1, 0.2], i),
        ...                     pd.Series([0.4, 0.4, 0.2], i), pd.Series([1, 1, 3], i))
        >>> e[["allocation", "selection"]].round(3).add(0.0).to_dict("list")
        {'allocation': [0.0, 0.045], 'selection': [0.015, 0.0]}
    """
    ref = reference_weights(wb, univ, label)
    g = pd.DataFrame(
        {"wp": wp, "wb": wb, "cp": wp * r, "rb": ref * r},
    )
    g = g.groupby(label).sum()
    total = float((wb * r).sum())
    out = g[["wp", "wb"]].copy()
    out["rp"] = g["cp"] / g["wp"].where(g["wp"] > MIN_WEIGHT)
    out["rb"] = g["rb"]
    out["allocation"] = (g["wp"] - g["wb"]) * (g["rb"] - total)
    out["selection"] = g["cp"] - g["wp"] * g["rb"]
    return out


def nested_effects(
    wp: pd.Series,
    wb: pd.Series,
    r: pd.Series,
    univ: pd.Series,
    outer: pd.Series,
    inner: pd.Series,
) -> pd.DataFrame:
    """サイズの配分 → その中のセクター配分 → その中の銘柄選択、の順に分ける（1 か月分）。

    Args:
        wp (pd.Series): 銘柄 → ポートフォリオのウェイト。
        wb (pd.Series): 銘柄 → BM のウェイト。
        r (pd.Series): 銘柄 → 当月のリターン。
        univ (pd.Series): 銘柄 → ユニバースの時価総額ウェイト。
        outer (pd.Series): 銘柄 → 外側の区分（サイズ）。
        inner (pd.Series): 銘柄 → 内側の区分（セクター）。

    Returns:
        pd.DataFrame: 外側の区分 × ``wp``・``wb``・``allocation``（外側の配分）・``inner_allocation``（内側の配分）・
        ``selection``（銘柄選択）。

    Examples:
        >>> i = list("ABCD")
        >>> e = nested_effects(pd.Series([0.1, 0.4, 0.5, 0.0], i), pd.Series([0.5, 0.5, 0.0, 0.0], i),
        ...                    pd.Series([0.0, 0.1, 0.2, 0.0], i), pd.Series([0.3, 0.3, 0.2, 0.2], i),
        ...                    pd.Series([1, 1, 3, 3], i), pd.Series([10, 20, 10, 20], i))
        >>> e[["allocation", "inner_allocation", "selection"]].sum().round(3).tolist()
        [0.025, 0.065, 0.0]
    """
    base = brinson_effects(wp, wb, r, univ, outer)
    cell = outer * 100 + inner
    ref = reference_weights(wb, univ, cell)
    c = pd.DataFrame({"wp": wp, "cp": wp * r, "rb": ref * r}).groupby(cell).sum()
    out = base[["wp", "wb", "allocation"]].copy()
    picked = (c["cp"] - c["wp"] * c["rb"]).groupby(c.index // 100).sum()
    # 区分の中の超過（外側だけの「選択」）から、セルの中の銘柄選択を引いた残りが内側の配分
    out["inner_allocation"] = base["selection"] - picked
    out["selection"] = picked
    return out


def load_inputs(folder: str) -> dict[str, pd.DataFrame | pd.Series]:
    """分解に使う、リターン月ごとのウェイト・リターン・区分をそろえる。

    Args:
        folder (str): ``bax/output`` の下のフォルダ名。

    Returns:
        dict[str, pd.DataFrame | pd.Series]: ``wp``・``wb``・``univ``・``r``・``gics``・``size``（リターン月 × 銘柄。ウェイトと区分は
        前月末の値）と、``excess``（コスト前の超過）。

    Examples:
        >>> load_inputs("comp_ew")["wp"].sum(axis=1).round(2).unique()  # doctest: +SKIP
    """
    o = BaxOutput(ROOT / "bax" / "output" / folder)
    store = InputStore(ROOT / "input" / "msci_india_imi")
    aw, me = o.monthly_panels()
    perf = o.performance()
    months = aw.index[aw.index.isin(perf.index[perf["bm_rtn"].notna()])]
    before = months - pd.offsets.MonthEnd(1)
    univ = store.universe().reindex(before).set_axis(months)
    names = univ.columns.union(aw.columns)
    univ = univ.reindex(columns=names)
    aw = aw.reindex(index=months, columns=names)
    held = o.holdings_panel("wgt_o").reindex(before).set_axis(months)
    held_bm = o.holdings_panel("wgt_b").reindex(before).set_axis(months)
    held, held_bm = (x.reindex(columns=names) for x in (held, held_bm))
    wb = held_bm.where(held.notna(), -aw).fillna(0.0)
    wp = held.fillna(0.0)
    local = (
        store.returns(RISK_MODEL, "rtn", before[0])
        .reindex(months)
        .reindex(columns=names)
    )
    r = me.reindex(index=months, columns=names).fillna(local)
    perf = perf.loc[months]
    fx = (1 + perf["bm_rtn"]) / (1 + (wb * r.fillna(0.0)).sum(axis=1))
    out = {
        "wp": wp,
        "wb": wb,
        "univ": univ,
        "r": (1 + r).mul(fx, axis=0) - 1,
        "excess": perf["fund_ex_rtn"] + perf["tr_cost"].fillna(0.0),
    }
    for k in ("gics", "size"):
        x = store.alpha(f"attributes/{k}").reindex(before).set_axis(months)
        out[k] = x.reindex(columns=names)
    out["gics"] = out["gics"] // 1_000_000
    return out


def decompose(folder: str) -> pd.DataFrame:
    """1 本の最適化を、全期間・3 通りの区分けで分解する。

    Args:
        folder (str): ``bax/output`` の下のフォルダ名。

    Returns:
        pd.DataFrame: ``scheme``・``month``・``group`` と、比率・リターン・効果（小数）。``group == "residual"`` は
        bax の超過との差（現金と端数）で、``allocation`` 列に入れる。

    Raises:
        ValueError: 持っている銘柄か BM の銘柄に、区分が付いていない場合。

    Examples:
        >>> decompose("comp_ew").groupby("scheme")["selection"].sum()  # doctest: +SKIP
    """
    d = load_inputs(folder)
    rows = []
    for t in d["wp"].index:
        used = d["univ"].loc[t].notna() | (d["wp"].loc[t] > 0) | (d["wb"].loc[t] > 0)
        x = {k: d[k].loc[t][used] for k in ("wp", "wb", "univ", "r", "gics", "size")}
        weight = (x["wp"] > 0) | (x["wb"] > 0)
        if (x["gics"].isna() | x["size"].isna())[weight].any():
            raise ValueError(f"{folder} {t:%Y-%m}: 区分の無い銘柄がある")
        # リターンの無い銘柄は、ユニバースの平均から外す（保有と BM では 0 として扱う）
        x["univ"] = x["univ"].where(x["r"].notna()).fillna(0.0)
        r = x["r"].fillna(0.0)
        gics, size = x["gics"].astype(int), x["size"].astype(int)
        args = (x["wp"], x["wb"], r, x["univ"])
        effects = {
            "gics": brinson_effects(*args, gics).rename(index=SECTORS),
            "size": brinson_effects(*args, size).rename(index=SIZES),
            "size_gics": nested_effects(*args, size, gics).rename(index=SIZES),
        }
        for scheme, e in effects.items():
            cols = [c for c in e.columns if c.endswith(("allocation", "selection"))]
            rest = d["excess"][t] - float(e[cols].to_numpy().sum())
            e.loc["residual", "allocation"] = rest
            rows.append(
                e.rename_axis("group").reset_index().assign(scheme=scheme, month=t)
            )
    return pd.concat(rows, ignore_index=True)


def barra_overlap(effects: pd.DataFrame, barra: pd.DataFrame) -> pd.DataFrame:
    """Brinson の各効果の振れが、Barra の分解のどの要因に入っているかを測る。

    効果 e と要因 b の月次の寄与について、cov(b, e) ÷ var(e) を出す。Barra の要因の合計と Brinson の効果の合計は、
    どちらも同じ超過リターンなので、要因について足すと cov(超過, e) ÷ var(e) になる（1 とは限らない）。

    Args:
        effects (pd.DataFrame): 月 × Brinson の効果。
        barra (pd.DataFrame): 月 × Barra の要因の寄与。

    Returns:
        pd.DataFrame: 効果 × 要因。

    Examples:
        >>> e = pd.DataFrame({"allocation": [1.0, -1.0, 2.0, -2.0]})
        >>> barra_overlap(e, pd.DataFrame({"Style": e["allocation"] * 0.25, "specific": e["allocation"] * 0.75})).round(2).to_dict("index")
        {'allocation': {'Style': 0.25, 'specific': 0.75}}
    """
    barra = barra.reindex(effects.index)
    return pd.DataFrame(
        {b: {e: barra[b].cov(v) / v.var() for e, v in effects.items()} for b in barra}
    )


def main() -> None:
    """2 本を分解し、``output/brinson_*.csv`` に書く。"""
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    groups, totals, monthly, overlap = [], [], {}, {}
    store = InputStore(ROOT / "input" / "msci_india_imi")
    factors = store.factor_return(RISK_MODEL), store.factor_list(RISK_MODEL)
    effects = ["allocation", "inner_allocation", "selection"]
    for score in (NEW, BASE):
        d = decompose(f"{score}{SUFFIX}")
        for scheme, x in d.groupby("scheme", sort=False):
            rest = x["group"] == "residual"
            m = x[~rest].groupby("month")[effects].sum(min_count=1).dropna(axis=1)
            m["residual"] = x[rest].set_index("month")["allocation"]
            m["excess_gross"] = m.sum(axis=1)
            for c in m:
                monthly[score, scheme, c] = m[c]
            for p, (a, b) in PERIODS.items():
                for c in m:
                    v = m[c].loc[a:b]
                    totals.append(
                        {
                            "score": score,
                            "scheme": scheme,
                            "period": p,
                            "effect": c,
                            "ann": ann(v),
                            "t": newey_west_t(v, NW_LAG),
                        }
                    )
                y = x[~rest].set_index("month").sort_index().loc[a:b].reset_index()
                n_months = y["month"].nunique()
                g = y.groupby("group", sort=False)
                # 区分が存在しない月は、比率も効果も 0 として平均する
                t = g[["wp", "wb"]].sum() / n_months * 100
                if scheme != "size_gics":
                    t[["rp", "rb"]] = g[["rp", "rb"]].mean() * 1200
                t[effects] = g[effects].sum(min_count=1) / n_months * 1200
                groups.append(
                    t.reset_index().assign(score=score, scheme=scheme, period=p)
                )
        nested = {e: monthly[score, "size_gics", e] for e in effects}
        barra, _ = factor_attribution(
            BaxOutput(ROOT / "bax" / "output" / f"{score}{SUFFIX}"), *factors
        )
        parts = barra[["Style", "Industry", "Country", "specific"]]
        overlap[score] = barra_overlap(pd.DataFrame(nested), parts)
    v = pd.concat(overlap, names=["score", "effect"])
    v.reset_index().to_csv(OUT / "brinson_vs_barra.csv", index=False)
    print(v.round(2).to_string())
    head = ["score", "scheme", "period"]
    g = pd.concat(groups, ignore_index=True)
    g = g[head + [c for c in g.columns if c not in head]]
    g.to_csv(OUT / "brinson_groups.csv", index=False)
    t = pd.DataFrame(totals)
    t.to_csv(OUT / "brinson_totals.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "brinson_monthly.csv")
    print(t[t["period"] == "all"].round(2).to_string())
    print(g[g["period"] == "all"].round(2).to_string())


if __name__ == "__main__":
    main()
