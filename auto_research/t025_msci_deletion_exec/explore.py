"""t025 の下調べ: 日次データと MSCI 見直しのイベントの中身を確かめる（成績は一切計算しない）。

確かめること:

1. ``data.daily("ret")`` の範囲と、営業日の暦（日次リターンのある銘柄が 50 以上の日）から外れる日。
2. ``data.daily("index")`` に ``cw_msci`` があり、日次リターン（小数）を持つこと。月ごとに複利で積んだ値が、
   GEMLT の月次リターンで作った MSCI India プロキシ（評価の ``bm``）と合うこと。
3. イベントの表（封印つきで読んだもの）の種類・月・効力発生日の対応。
4. 見直し月ごとの日付（``T``・``S``・``d_t``・``d_prev``）。
5. ``small_del`` の各行が、ユニバースの構成（``data.members``）・月次リターン・日次リターンと合うか
   （除外の条件の件数だけ。売りの日以降のリターンや、避けた超過は出さない）。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t025_msci_deletion_exec.explore``
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from alphaeval.quantile import portfolio_returns
from auto_research.common import config, data
from auto_research.t025_msci_deletion_exec import events as ev_mod


def compound_between(
    daily: pd.Series, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[float, int]:
    """``(start, end]`` の日次リターンを複利で積む（欠損は 0）。

    Args:
        daily (pd.Series): 日 → 日次リターン。
        start (pd.Timestamp): 区間の始まり（含まない）。
        end (pd.Timestamp): 区間の終わり（含む）。

    Returns:
        tuple[float, int]: 積んだリターンと、区間の欠損の数。

    Examples:
        >>> s = pd.Series([0.1, np.nan, 0.1], index=pd.bdate_range("2020-01-01", periods=3))
        >>> r, n = compound_between(s, pd.Timestamp("2019-12-31"), pd.Timestamp("2020-01-03"))
        >>> round(r, 4), n
        (0.21, 1)
    """
    seg = daily.loc[(daily.index > start) & (daily.index <= end)]
    return float(np.prod(1.0 + seg.fillna(0.0).to_numpy()) - 1.0), int(seg.isna().sum())


def main() -> None:
    """下調べの結果を標準出力に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    pd.set_option("display.width", 200)
    ret = data.daily("ret")
    print("daily ret:", ret.shape, ret.index.min().date(), ret.index.max().date())
    days = ev_mod.trading_days(ret)
    window = ret.loc["2008-01-01":"2021-12-31"]
    thin = window.index.difference(days)
    print("rows 2008-2021 that are not trading days (<50 names):", list(thin.date))
    print("trading days 2008-2021:", int((days >= "2008-01-01").sum()))
    vals = ret.stack()
    print(
        "daily ret abs max:",
        float(vals.abs().max()),
        "share |r|>=0.5:",
        float((vals.abs() >= 0.5).mean()),
    )

    idx = data.daily("index")
    print("daily index columns:", list(idx.columns))
    print("daily index range:", idx.index.min().date(), idx.index.max().date())
    cw = idx["cw_msci"]
    cw_dev = cw.loc["2008-01-01":"2021-12-31"]
    print(cw_dev.describe().to_string())
    print(
        "cw_msci NaN on trading days 2008-2021:",
        int(cw.reindex(days).loc["2008":].isna().sum()),
    )
    print("cw_msci first values:", cw_dev.head(3).round(5).to_dict())
    extra = idx.index.difference(ret.index)
    print("index rows not in ret rows:", len(extra))

    # 月次で積んだ cw_msci と、評価の bm（GEMLT の月次リターン × MSCI India プロキシのウェイト）
    rtn = data.returns("rtn")
    bm_w = data.benchmark().fillna(0.0)
    bm = portfolio_returns(bm_w, rtn)
    last = data.month_end_last_day(days)
    rows = {}
    for m in bm.index:
        if m < pd.Timestamp("2008-02-29") or m > config.DEV_END:
            continue
        prev = last.get(m - pd.offsets.MonthEnd(1))
        cur = last.get(m)
        if prev is None or cur is None:
            continue
        r, n_miss = compound_between(cw, prev, cur)
        rows[m] = {"cw_msci": r, "bm": bm.loc[m], "n_miss": n_miss}
    comp = pd.DataFrame(rows).T
    print(
        "monthly cw_msci vs bm: corr",
        round(float(comp["cw_msci"].corr(comp["bm"])), 4),
        "mean abs diff",
        round(float((comp["cw_msci"] - comp["bm"]).abs().mean()), 5),
        "max abs diff",
        round(float((comp["cw_msci"] - comp["bm"]).abs().max()), 5),
        "months",
        len(comp),
    )

    rev, eff = ev_mod.load_events()
    raw_rev = pd.read_csv(ev_mod.REVIEW_CSV, usecols=["known"], parse_dates=["known"])
    raw_eff = pd.read_csv(
        ev_mod.EFFECTIVE_CSV, usecols=["known"], parse_dates=["known"]
    )
    print(
        "review rows kept/total:",
        len(rev),
        len(raw_rev),
        "effective rows kept/total:",
        len(eff),
        len(raw_eff),
    )
    print("review max dates:", rev["known"].max().date(), rev["date"].max().date())
    print(
        "effective max dates:",
        eff["known"].max().date(),
        eff["effective"].max().date(),
        eff["last_day"].max().date(),
    )
    print(
        "known is month end:",
        bool((rev["known"] == rev["known"] + pd.offsets.MonthEnd(0)).all()),
    )
    print(rev.groupby("kind").size().to_string())
    print(
        "small_del per year:",
        rev[rev["kind"] == "small_del"].groupby(rev["known"].dt.year).size().to_dict(),
    )
    m = rev.merge(eff[["known", "effective"]], on="known", how="left")
    print(
        "review date == effective:",
        bool((m["date"] == m["effective"]).all()),
        "missing effective:",
        int(m["effective"].isna().sum()),
    )
    print("effective detected:", eff["detected"].value_counts().to_dict())

    cal = ev_mod.review_calendar(ev_mod.effective_series(eff), days)
    cal5 = ev_mod.review_calendar(
        ev_mod.effective_series(eff), days, ev_mod.DIAG_SELL_LAG
    )
    show = cal.copy()
    show["T_le_dt"] = show["T"] <= show["d_t"]
    show["S5"] = cal5["S"]
    show["apply5"] = cal5["apply"]
    print(show.to_string())

    mem = data.members()
    sd = rev[rev["kind"] == "small_del"].copy()
    rows = []
    for _, r in sd.iterrows():
        t, b = r["known"], r["bid"]
        prev = t - pd.offsets.MonthEnd(1)
        c = cal.loc[t]
        in_t = bool(mem.at[t, b]) if (t in mem.index and b in mem.columns) else False
        in_prev = (
            bool(mem.at[prev, b]) if (prev in mem.index and b in mem.columns) else False
        )
        R = rtn.at[t, b] if (t in rtn.index and b in rtn.columns) else np.nan
        if b in ret.columns:
            _, n_sd = compound_between(ret[b], c["S"], c["d_t"])
            month, n_m = compound_between(ret[b], c["d_prev"], c["d_t"])
        else:
            n_sd, month, n_m = 99, np.nan, 99
        rows.append(
            {
                "t": t,
                "bid": b,
                "member_t": in_t,
                "member_prev": in_prev,
                "R_nan": not np.isfinite(R),
                "n_miss_SD": n_sd,
                "n_miss_month": n_m,
                "gap_gt5": bool(abs(month - R) > 0.05) if np.isfinite(R) else True,
                "in_daily": b in ret.columns,
            }
        )
    chk = pd.DataFrame(rows)
    print("small_del rows:", len(chk))
    for col in ("member_t", "member_prev", "R_nan", "gap_gt5", "in_daily"):
        print(f"  {col}:", chk[col].value_counts().to_dict())
    print(
        "  n_miss_SD distribution:",
        chk["n_miss_SD"].value_counts().sort_index().to_dict(),
    )
    print(
        "  excluded (>2 missing or gap>5pp):",
        int(((chk["n_miss_SD"] > 2) | chk["gap_gt5"]).sum()),
    )

    # t014 の保有に当たる件数（成績は見ない）
    w = pd.read_pickle(
        config.AR_DIR / "t014_linear_tree_blend" / "output" / "weights.pkl"
    )
    w.index = data.to_month_end(w.index)
    w = w.fillna(0.0)
    held = []
    for _, r in chk.iterrows():
        prev = r["t"] - pd.offsets.MonthEnd(1)
        wp = (
            float(w.at[prev, r["bid"]])
            if (prev in w.index and r["bid"] in w.columns)
            else 0.0
        )
        if wp > 0:
            held.append({**r.to_dict(), "w_prev": wp})
    held = pd.DataFrame(held)
    print("t014 held small_del rows:", len(held))
    if len(held):
        print(held.groupby(held["t"].dt.year).size().to_dict())
        print(
            "  mean weight:",
            round(float(held["w_prev"].mean()), 4),
            "excluded:",
            int(((held["n_miss_SD"] > 2) | held["gap_gt5"]).sum()),
        )
        print(
            held[["t", "bid", "w_prev", "n_miss_SD", "gap_gt5", "member_t"]].to_string()
        )


if __name__ == "__main__":
    main()
