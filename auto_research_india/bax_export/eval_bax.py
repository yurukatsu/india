"""bax の最適化結果（``bax/output/two_axis_s_r3``）を、同じ条件の ``comp_ew`` の結果と比べる。

2 つの最適化は、アルファのファイルと出力先のほかは同じ条件（推定 TE ≤ 5%、個別 0〜10%・対 BM ±3%、業種 ±3%、
リスクインデックス ±2、回転率 ≤ 15%/月、線形コスト 0.5%、期間 201212〜202607、USD 建て）。このスクリプトは条件の一致も確かめる。

- 期間はリターン月で分ける。開発期間 = 2013-01〜2022-01（スコア月 2021-12 まで）、封印期間 = 2022-02〜2026-07
- 差は同じ月どうしの ``two_axis_s_r3 − comp_ew``。t は Newey–West（ラグ 6）
- 税後は ``trust`` の税率、INR 建てリターンの FIFO 台帳で、先頭 12 か月を除く（``alphaeval.bax.after_tax``）

出力（``output/``）: ``bax_summary.csv``（期間 × 版の指標）、``bax_diff.csv``（対の差）、``bax_yearly.csv``（年別）、
``bax_constraints.csv``（制約の張り付き）、``bax_attribution.csv``（リスクモデルでの分解）、``bax_groups.csv``
（国営企業・戦略保有 75% 超のアクティブウェイトと寄与）、``bax_monthly.csv``（月次の系列）、``bax_diff_factors.csv``
（差のファクター別の内訳）、``bax_diff_names.csv``（差の銘柄別の内訳）、``bax_overlap.csv``（2 つの保有の重なり）、
``bax_attribution_stats.csv``（Style / Industry / Country / Specific の寄与・t・リスク）、``bax_attribution_yearly.csv``（年別の寄与）

実行: ``uv run python -m auto_research_india.bax_export.eval_bax``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval import InputStore, india_tax_schedule
from alphaeval.bax import (
    BaxEvaluation,
    BaxOutput,
    evaluate_bax,
    factor_attribution,
    risk_decomposition,
)
from alphaeval.event import newey_west_t

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "output"
NEW: str = "two_axis_s_r3"
BASE: str = "comp_ew"
RISK_MODEL: str = "GEMLT"
NW_LAG: int = 6
#: リターン月での期間（スコア月 2021-12 のリターンは 2022-01）
PERIODS: dict[str, tuple[str, str]] = {
    "all": ("2013-01", "2026-07"),
    "dev": ("2013-01", "2022-01"),
    "holdout": ("2022-02", "2026-07"),
}
#: 条件の比較から除く、出力先・入力の置き場所だけが違う項目
PATH_KEYS: frozenset[str] = frozenset(
    {"dir_out", "fn_bm", "fn_unv", "fn_act_tr_cost", "fn_est_tr_cost", "fn_alpha"}
)


def differing_params(a: dict[str, str], b: dict[str, str]) -> dict[str, tuple]:
    """パスの項目を除いて、値の違う最適化の条件を返す。

    Args:
        a (dict[str, str]): 1 つめの ``bc.txt``。
        b (dict[str, str]): 2 つめの ``bc.txt``。

    Returns:
        dict[str, tuple]: 項目 → （a の値, b の値）。一致していれば空。

    Examples:
        >>> differing_params({"x": "1", "dir_out": "p"}, {"x": "2", "dir_out": "q"})
        {'x': ('1', '2')}
    """
    keys = (set(a) | set(b)) - PATH_KEYS
    return {k: (a.get(k), b.get(k)) for k in sorted(keys) if a.get(k) != b.get(k)}


def ann(x: pd.Series) -> float:
    """月次の系列の年率の平均（%、単純に 12 倍）。

    Args:
        x (pd.Series): 月次（小数）。

    Returns:
        float: %/年。

    Examples:
        >>> round(ann(pd.Series([0.01, 0.0])), 6)
        6.0
    """
    return float(x.mean() * 1200)


def paired_diff(new: pd.Series, base: pd.Series) -> dict[str, float]:
    """同じ月どうしの差の年率の平均と NW t、勝った月の割合。

    Args:
        new (pd.Series): 月次の系列（小数）。
        base (pd.Series): 比較の相手。

    Returns:
        dict[str, float]: ``diff``（%/年）、``t``、``win``、``n``。

    Examples:
        >>> i = pd.date_range("2020-01-31", periods=4, freq="M")
        >>> r = paired_diff(pd.Series([0.02, 0.0, 0.01, 0.01], i), pd.Series([0.01, 0.0, 0.0, 0.02], i))
        >>> round(r["diff"], 6), r["n"]
        (3.0, 4)
    """
    d = (new - base).dropna()
    return {
        "diff": ann(d),
        "t": newey_west_t(d, NW_LAG),
        "win": float((d > 0).mean()),
        "n": len(d),
    }


def summary_row(r: BaxEvaluation, a: str, b: str) -> dict[str, float]:
    """1 本の最適化の、期間 ``a``〜``b``（リターン月）の指標。

    Args:
        r (BaxEvaluation): :func:`alphaeval.bax.evaluate_bax` の結果（税の評価つき）。
        a (str): 最初の月（``YYYY-MM``）。
        b (str): 最後の月。

    Returns:
        dict[str, float]: 超過（コスト前・後・税後）と t、TE（実現・推定）、IR、コスト・税・回転率、超過の最大
        ドローダウン、保有数、アクティブシェア。リターンとリスクは %/年。

    Examples:
        >>> summary_row(res, "2013-01", "2026-07")["net"]  # doctest: +SKIP
    """
    t = r.table.dropna(subset=["fund"]).loc[a:b]
    x, at = t["excess"], r.tax_table["excess_after_tax"].loc[a:b]
    cum = x.cumsum()
    return {
        "months": len(t),
        "gross": ann(t["excess_gross"]),
        "net": ann(x),
        "net_t": newey_west_t(x, NW_LAG),
        "after_tax": ann(at),
        "after_tax_t": newey_west_t(at, NW_LAG),
        "te": x.std() * np.sqrt(12) * 100,
        "ir_net": x.mean() / x.std() * np.sqrt(12),
        "ir_after_tax": at.mean() / at.std() * np.sqrt(12),
        "omega": t["omega"].mean() * 100,
        "cost": ann(t["tr_cost"]),
        "tax": ann(r.tax_table["tax"].loc[a:b]),
        "turnover_1y": t["turnover"].mean() * 12,
        "maxdd_excess": float((cum - cum.cummax()).min() * 100),
        "n_hold": t["n_hold"].mean(),
        "active_share": t["active_share"].mean() * 100,
    }


def group_flags(store: InputStore, dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """リバランス日ごとの、国営企業（政府 ≥ 50%）と戦略保有 75% 超のフラグ。

    Args:
        store (InputStore): 入力。
        dates (pd.DatetimeIndex): リバランス日。

    Returns:
        dict[str, pd.DataFrame]: 名前 → 日付 × 銘柄の真偽。

    Examples:
        >>> group_flags(InputStore("input/msci_india_imi"), out.rebalance_dates)["psu"]  # doctest: +SKIP
    """
    govt = store.alpha("shareholdings/govt_pct").reindex(dates)
    ff = store.alpha("shareholdings/ff_pct").reindex(dates)
    return {"psu": govt >= 50, "mps": ff < 25}


#: 要因分解のグループ（Currency・Market は BM と同じで 0）
GROUPS: tuple[str, ...] = ("Style", "Industry", "Country", "specific")


def attribution_stats(
    groups: pd.DataFrame, omega_share: pd.DataFrame, omega: pd.Series
) -> pd.DataFrame:
    """要因ごとの寄与・t・リスクをまとめる。

    ``realized_share`` は、超過の分散のうちその要因の分（Cov(要因, 超過) / Var(超過)、合計 1）。``predicted_share`` は、
    最適化時点の推定 TE の分散シェアの平均。``predicted_vol`` は √シェア × 推定 TE の平均で、``vol`` と比べる
    （ファクターの間の相関があるので、``specific`` と合計のほかは目安）。

    Args:
        groups (pd.DataFrame): リターン月 × :data:`GROUPS` と ``excess_gross``（小数、コスト前）。
        omega_share (pd.DataFrame): リターン月 × :data:`GROUPS` の、前月末の推定リスクの分散シェア。
        omega (pd.Series): リターン月 → 前月末の推定 TE（小数）。

    Returns:
        pd.DataFrame: 要因 × ``ann``（%/年）・``t``（NW）・``vol``（%/年）・``ir``・``realized_share``・``predicted_share``・
            ``predicted_vol``（%/年）。

    Examples:
        >>> attribution_stats(groups, share, omega).loc["specific", "ann"]  # doctest: +SKIP
    """
    y = groups["excess_gross"]
    rows = {}
    for g in [*GROUPS, "excess_gross"]:
        x = groups[g]
        share = omega_share[g] if g in omega_share else omega * 0 + 1.0
        rows[g] = {
            "ann": ann(x),
            "t": newey_west_t(x, NW_LAG),
            "vol": x.std() * np.sqrt(12) * 100,
            "ir": x.mean() / x.std() * np.sqrt(12),
            "realized_share": x.cov(y) / y.var(),
            "predicted_share": share.mean(),
            "predicted_vol": (np.sqrt(share.clip(lower=0)) * omega).mean() * 100,
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """評価して ``output/bax_*.csv`` に書く。"""
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    outs = {n: BaxOutput(ROOT / "bax" / "output" / n) for n in (NEW, BASE)}
    bad = differing_params(outs[NEW].params, outs[BASE].params)
    if bad:
        raise ValueError(f"最適化の条件が違う: {bad}")
    store = InputStore(ROOT / "input" / "msci_india_imi")
    rtn = store.returns(RISK_MODEL, "rtn")
    res = {
        n: evaluate_bax(
            o, tax_schedule=india_tax_schedule("trust"), tax_returns=rtn, burn_in=12
        )
        for n, o in outs.items()
    }
    fl, fr = store.factor_list(RISK_MODEL), store.factor_return(RISK_MODEL)
    both = {n: factor_attribution(o, fr, fl) for n, o in outs.items()}
    attr = {n: b[0] for n, b in both.items()}

    series: dict[tuple[str, str], pd.Series] = {}
    for n, r in res.items():
        t = r.table.dropna(subset=["fund"])
        series[n, "gross"] = t["excess_gross"]
        series[n, "net"] = t["excess"]
        series[n, "after_tax"] = r.tax_table["excess_after_tax"]
    pd.DataFrame(series).to_csv(OUT / "bax_monthly.csv")

    rows, diffs = [], []
    for p, (a, b) in PERIODS.items():
        for n, r in res.items():
            rows.append({"period": p, "name": n, **summary_row(r, a, b)})
        for k in ("gross", "net", "after_tax"):
            d = paired_diff(
                series[NEW, k].loc[a:b],
                series[BASE, k].loc[a:b],
            )
            diffs.append({"period": p, "kind": k, **d})
        # 税後は先頭 12 か月を除くので、税の分を切り分けられるよう、コスト後も同じ窓で出す
        i = series[NEW, "after_tax"].loc[a:b].dropna().index
        d = paired_diff(series[NEW, "net"].reindex(i), series[BASE, "net"].reindex(i))
        diffs.append({"period": p, "kind": "net_tax_window", **d})
    pd.DataFrame(rows).to_csv(OUT / "bax_summary.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "bax_diff.csv", index=False)

    yr = pd.DataFrame(series).groupby(lambda d: d.year).sum(min_count=1) * 100
    for k in ("gross", "net", "after_tax"):
        yr["diff", k] = yr[NEW, k] - yr[BASE, k]
    yr.to_csv(OUT / "bax_yearly.csv")

    cons, grp, att = [], [], []
    flags = group_flags(store, outs[NEW].rebalance_dates)
    for n, o in outs.items():
        obj, perf, h = o.objective(), o.performance(), res[n].holdings
        ind = res[n].exposures["industry"]
        rsk = res[n].exposures["risk_index"]
        cons.append(
            {
                "name": n,
                "omega_mean": obj["omega"].iloc[1:].mean() * 100,
                "omega_at_cap": (obj["omega"].iloc[1:] >= 0.0499).mean(),
                "rot_mean": perf["rot"].iloc[1:].mean() * 100,
                "rot_at_cap": (perf["rot"].iloc[1:] >= 0.1499).mean(),
                "industry_at_lower": ind["at_lower"].sum(),
                "industry_at_upper": ind["at_upper"].sum(),
                "style_at_bound": (rsk["at_lower"] + rsk["at_upper"]).sum(),
                "names_at_upper": h["n_at_upper"].mean(),
            }
        )
        awgt, r = o.monthly_panels()
        for g, f in flags.items():
            # me_{t} の prev_awgt は前月末のウェイト → フラグも前月末のもの
            lag = f.shift(1).reindex(index=awgt.index, columns=awgt.columns)
            m = lag.fillna(False).astype(bool)
            aw = awgt.where(m).sum(axis=1)
            con = (awgt * r).where(m).sum(axis=1)
            for p, (a, b) in PERIODS.items():
                grp.append(
                    {
                        "name": n,
                        "group": g,
                        "period": p,
                        "active_weight": aw.loc[a:b].mean() * 100,
                        "min_active_weight": aw.loc[a:b].min() * 100,
                        "contribution": ann(con.loc[a:b]),
                    }
                )
        for p, (a, b) in PERIODS.items():
            x = attr[n].loc[a:b]
            att.append({"name": n, "period": p, **{c: ann(x[c]) for c in x.columns}})
    pd.DataFrame(cons).to_csv(OUT / "bax_constraints.csv", index=False)
    pd.DataFrame(grp).to_csv(OUT / "bax_groups.csv", index=False)
    pd.DataFrame(att).to_csv(OUT / "bax_attribution.csv", index=False)

    stats, years = {}, {}
    for n, o in outs.items():
        rd = risk_decomposition(o, lambda d: store.factor_covariance(RISK_MODEL, d), fl)
        rd.index = rd.index + pd.offsets.MonthEnd(1)  # 前月末の推定をリターン月に
        om, rd = rd["omega"], rd.filter(like="share_")
        rd.columns = [c.removeprefix("share_") for c in rd.columns]
        g = attr[n].dropna(subset=["excess_gross"])
        for p, (a, b) in PERIODS.items():
            stats[n, p] = attribution_stats(g.loc[a:b], rd.loc[a:b], om.loc[a:b])
        years[n] = g.groupby(g.index.year)[[*GROUPS, "excess_gross"]].sum() * 100
    pd.concat(stats, names=["name", "period", "group"]).to_csv(
        OUT / "bax_attribution_stats.csv"
    )
    pd.concat(years, names=["name", "year"]).to_csv(OUT / "bax_attribution_yearly.csv")

    fac = both[NEW][1] - both[BASE][1]
    fd = pd.DataFrame({p: fac.loc[a:b].mean() * 1200 for p, (a, b) in PERIODS.items()})
    names = fl.drop_duplicates(fl.columns[0]).set_index(fl.columns[0])
    fd.join(names, how="left").sort_values("all").to_csv(OUT / "bax_diff_factors.csv")

    panels = {n: o.monthly_panels() for n, o in outs.items()}
    con = {n: (w * r).fillna(0.0) for n, (w, r) in panels.items()}
    x, y = con[NEW].align(con[BASE], fill_value=0.0)
    nd = pd.DataFrame(
        {p: (x - y).loc[a:b].mean() * 1200 for p, (a, b) in PERIODS.items()}
    )
    nd.sort_values("all", ascending=False).to_csv(OUT / "bax_diff_names.csv")

    hx, hy = (outs[n].holdings_panel("wgt_o").fillna(0.0) for n in (NEW, BASE))
    hx, hy = hx.align(hy, fill_value=0.0)
    ov = pd.DataFrame({"overlap": np.minimum(hx, hy).sum(axis=1)})
    ov.to_csv(OUT / "bax_overlap.csv")


if __name__ == "__main__":
    main()
