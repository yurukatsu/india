"""共有資料（``docs/share/``）に載せる数字を作る: ファクターの IC・分位と、10 シグナルの単独の検証。

資料での名前とスコアの対応は :data:`FACTORS`。期間は bax のシミュレーションと同じで、スコア月 2012-12〜2026-06
（リターン月 2013-01〜2026-07、163 か月）。**2022 年以降を含むので、封印を解いて動く**（2026-12-25 にユーザーが期間を指定した。
封印期間の 11 回目の参照で、この結果でシグナル・重み・設定を選び直さない）。
期間の設定は :func:`use_bax_window` がこのプロセスの中だけで書き換え、``auto_research`` の設定ファイルは変えない。
評価の物差しは第 2 ラウンドと同じ（:mod:`auto_research_india.common.standalone`）で、対 BM・IC の持続・内訳だけをここで足す。

- 順位 IC: 月末のスコアと翌月のリターンの、横断面の順位相関。t は Newey–West（ラグ 6）
- 分位: 各月の構成銘柄をスコアで 5 等分し、等ウェイトで翌月 1 か月持つ。超過の相手は構成銘柄全体の等ウェイト（EW）と、
  MSCI India（BM、時価総額加重）。INR 建て、税・コスト控除前。年率は月平均 × 12
- 税後: 上位 20% で買い、上位 40% から落ちたら売る等ウェイト。コストと現行税率を引いたあとの、同じ扱いの EW との差と、
  BM（税・コストなし）との差。ポートフォリオは 2008-01 から組み続けているので、期間の初めも税の負担は平常の状態

出力（``docs/share/data/``）: ``factor_summary.csv``（要約）、``factor_quantiles.csv``（分位、対 EW と対 BM）、
``factor_base.csv``（EW と BM の水準）、``factor_subperiods.csv``（期間別）、``factor_ic_decay.csv``（k か月先のリターンとの IC）、
``factor_ic_monthly.csv``（月次の IC）、
``factor_quantiles_monthly.csv``・``factor_base_monthly.csv``（分位と、EW・BM の月次リターン）、``factor_corr.csv``（スコアの順位相関）、
``factor_corr_q5.csv``（上位 20% の対 EW の超過の、月次の相関）、
``factor_pairs.csv``（10 シグナルを足す前後の、同じ月どうしの差）、
``signal_summary.csv``（10 シグナル）、``signal_quantiles.csv``（連続値の 2 本の分位）、``signal_checks.csv``（注意書きに使う内訳）、
``signal_misc.csv``（重なり・割合・2 本だけの版との差）、``signal_counts.csv``（点灯した銘柄数の推移）、
``signal_gics.csv``・``signal_gics_diff.csv``（⑩の同業を FactSet Hierarchy の売上構成で決めた版と、GICS 産業で決めた版の比較）、
``signal_gics_monthly.csv``・``signal_gics_quantiles.csv``（同じ比較の、月次の超過と分位）、
``market_parts.csv``・``market_pairs.csv``・``market_groups.csv``・``market_misc.csv``・``market_quantiles_monthly.csv``
（market を作る 2 つの素材の成績、足す効果、含み益・含み損の別、重なりと作り直しの確認、分位の月次リターン）、
``cgo_sides.csv``・``cgo_sides_diff.csv``・``cgo_designs.csv``・``cgo_designs_diff.csv``（CGO を含み益・含み損に分けた成績と、
market に入れる形の比較）、``cgo_points.csv``（CGO の大きさごとの、全銘柄に付ける版と含み益だけの版の点）、
``growth_*.csv``（NOA などが減っている銘柄の成績）、``fundamentals_*.csv``・``revisions_*.csv``（材料ごとの成績、1 つ外したときの差、重なり、IC の持続、分位の月次リターン）

実行: ``uv run python -m auto_research_india.share.build``（10 分ほど。``--part factors`` / ``signals`` / ``counts`` / ``gics`` /
``market`` / ``cgo`` / ``growth`` / ``fundamentals`` / ``revisions`` で一部だけ）
"""

from __future__ import annotations

import argparse
import os
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research_india.bax_export.peer_rev_core import peer_rev3r_spec, s_specs
from auto_research_india.common import axis, record
from auto_research_india.common import standalone as sa

OUT_DIR: Path = config.ROOT / "docs" / "share" / "data"
#: 資料での名前 → スコア（``input/msci_india_imi/alpha/`` の下）
FACTORS: dict[str, str] = {
    "fundamentals": "composite/sleeve_d",
    "revisions": "composite/sleeve_a",
    "market": "composite/sleeve_b",
    "market-v2": "composite/axis_bs_r3",
    "10 signals": "composite/axis_s_r3",
    "india-old": "composite/comp_ew",
    "india": "composite/two_axis_s_r3",
}
#: 評価する期間（スコア月、両端を含む）。リターン月は 1 か月後 = bax のシミュレーションの 2013-01〜2026-07
START: pd.Timestamp = pd.Timestamp("2012-12-31")
END: pd.Timestamp = pd.Timestamp("2026-06-30")
#: 期間別の表の区切り（スコア月）。最後の期間は、シグナルを選ぶときに使っていない
SUB_PERIODS: dict[str, tuple[str, str]] = {
    "2013_16": ("2012-12-31", "2016-12-31"),
    "2017_21": ("2017-01-31", "2021-12-31"),
    "2022_26": ("2022-01-31", "2026-06-30"),
}
#: IC を測る先の月（1 = 翌月）
HORIZONS: tuple[int, ...] = (1, 2, 3, 6, 9, 12)
Q_COLS: list[str] = [f"q{k}" for k in range(1, sa.N_Q + 1)]
#: 10 シグナルを足した効果を見る組（足した後, 足す前）
PAIRS: tuple[tuple[str, str], ...] = (("market-v2", "market"), ("india", "india-old"))

#: スリーブの材料（``input/msci_india_imi/alpha/core/``）と向き（+1 = 高いほど良い）。
#: 仕様は ``india_archive/docs/analyze_memo/06_composite_strategy.md`` の 6.3 節
SLEEVES: dict[str, dict[str, int]] = {
    "fundamentals": {
        "doe": 1,
        "npop": 1,
        "dp_act": 1,
        "xfin_sp": -1,
        "xfin_cf": -1,
        "ta_grw": -1,
    },
    "revisions": {"rev1p": 1, "rev1r": 1, "rev3p": 1, "rev3r": 1},
}
#: 材料のまとまり（説明用。スコアには使っていない）
SLEEVE_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "fundamentals": {
        "payout": ("doe", "npop", "dp_act"),
        "restraint": ("xfin_sp", "xfin_cf", "ta_grw"),
    },
    "revisions": {"1m": ("rev1p", "rev1r"), "3m": ("rev3p", "rev3r")},
}


def use_bax_window() -> None:
    """封印を解き、評価の期間を :data:`START`〜:data:`END` に書き換える（このプロセスの中だけ）。

    ``config`` の期間を変えると、ユニバース等ウェイトのキャッシュの一部の列も変わるので、置き場所を分ける。
    データを読む前に呼ぶこと。

    Examples:
        >>> use_bax_window()  # doctest: +SKIP
    """
    os.environ[config.UNSEAL_ENV] = "1"
    config.EVAL_START, config.DEV_END = START, END
    config.SUB_PERIODS = SUB_PERIODS
    sa.CACHE_DIR = record.CACHE_DIR / "share"


def window(x: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """評価する期間（:data:`START`〜:data:`END`）に絞る。

    Args:
        x (pd.DataFrame | pd.Series): 行がスコア月のパネルまたは系列。

    Returns:
        pd.DataFrame | pd.Series: 同じ形で行だけ絞ったもの。

    Examples:
        >>> i = pd.to_datetime(["2012-11-30", "2012-12-31", "2026-06-30", "2026-07-31"])
        >>> window(pd.Series([1, 2, 3, 4], index=i)).tolist()
        [2, 3]
    """
    return x.loc[START:END]


def ic_stats(ic: pd.Series) -> dict[str, float]:
    """月次の IC を要約する。

    Args:
        ic (pd.Series): 月次の順位 IC。

    Returns:
        dict[str, float]: ``ic``（平均）・``ic_t``（NW t）・``ic_sd``・``icir``（年率、平均 ÷ 標準偏差 × √12）・
            ``ic_hit``（正の月の割合）。

    Examples:
        >>> r = ic_stats(pd.Series([0.1, 0.0, 0.2, 0.1]))
        >>> round(r["ic"], 3), r["ic_hit"]
        (0.1, 0.75)
    """
    x = ic.dropna()
    return {
        "ic": float(x.mean()),
        "ic_t": float(newey_west_t(x, config.NW_LAGS)),
        "ic_sd": float(x.std()),
        "icir": float(x.mean() / x.std() * np.sqrt(12)),
        "ic_hit": float((x > 0).mean()),
    }


def row_rank_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """月ごとの横断面の順位相関（両方に値のある銘柄だけ）。

    Args:
        a (pd.DataFrame): 月 × 銘柄。
        b (pd.DataFrame): 同上。

    Returns:
        pd.Series: 月 → 順位相関。

    Examples:
        >>> x = pd.DataFrame([[1.0, 2.0, 3.0, np.nan]])
        >>> row_rank_corr(x, -x).round(6).tolist()
        [-1.0]
    """
    b = b.reindex_like(a)
    ok = a.notna() & b.notna()
    return a.where(ok).rank(axis=1).corrwith(b.where(ok).rank(axis=1), axis=1)


def quantile_excess(frame: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
    """分位ごとの、``base`` に対する超過（%/年）と NW t。

    Args:
        frame (pd.DataFrame): :func:`standalone.rank_frame` の評価期間の行。
        base (pd.Series): 比べる相手の月次リターン（EW または BM、小数）。

    Returns:
        pd.DataFrame: 行 = ``q1``〜``q5``、列 = ``excess``・``t``。

    Examples:
        >>> quantile_excess(sa.rank_frame(score), frame["ew"])  # doctest: +SKIP
    """
    ex = frame[Q_COLS].sub(base, axis=0).dropna()
    return pd.DataFrame(
        {
            "excess": ex.mean() * 1200,
            "t": [float(newey_west_t(ex[c], config.NW_LAGS)) for c in Q_COLS],
        }
    )


def base_levels(ew: pd.Series, bm: pd.Series) -> pd.DataFrame:
    """EW・BM の水準と、その差（%/年、月平均 × 12）。

    Args:
        ew (pd.Series): 構成銘柄全体の等ウェイトの月次リターン。
        bm (pd.Series): BM の月次リターン。

    Returns:
        pd.DataFrame: 行 = ``ew``・``bm``・``ew_bm``、列 = ``ann``・``t``。

    Examples:
        >>> x = pd.Series([0.02, 0.01, 0.03, 0.02])
        >>> base_levels(x, x - 0.01)["ann"].round(1).tolist()
        [24.0, 12.0, 12.0]
    """
    rows = {"ew": ew, "bm": bm, "ew_bm": ew - bm}
    return pd.DataFrame(
        {
            k: {
                "ann": float(x.mean() * 1200),
                "t": float(newey_west_t(x.dropna(), config.NW_LAGS)),
            }
            for k, x in rows.items()
        }
    ).T.rename_axis("base")


def pair_tests(monthly: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """同じ月どうしの差（足した後 − 足す前）の平均と NW t。

    Args:
        monthly (dict[str, pd.DataFrame]): 名前 → 月次系列（``ic`` は相関、ほかの列は小数のリターン）。

    Returns:
        pd.DataFrame: 組 × 指標の ``diff``（IC はそのまま、リターンは %/年）と ``t``。

    Examples:
        >>> i = pd.date_range("2015-01-31", periods=4, freq="M")
        >>> a = pd.DataFrame({"ic": [0.1, 0.2, 0.1, 0.3]}, index=i)
        >>> b = pd.DataFrame({"ic": [0.0, 0.1, 0.1, 0.1]}, index=i)
        >>> pair_tests({"market-v2": a, "market": b, "india": a, "india-old": b})["diff"].round(3).tolist()
        [0.1, 0.1]
    """
    rows = []
    for new, old in PAIRS:
        for col in monthly[new].columns:
            d = (monthly[new][col] - monthly[old][col]).dropna()
            rows.append(
                {
                    "new": new,
                    "old": old,
                    "metric": col,
                    "diff": float(d.mean() * (1 if col == "ic" else 1200)),
                    "t": float(newey_west_t(d, config.NW_LAGS)),
                    "win": float((d > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def factor_tables() -> dict[str, pd.DataFrame]:
    """ファクターの表をまとめて作る。

    Returns:
        dict[str, pd.DataFrame]: 出力ファイル名（拡張子なし）→ 表。

    Examples:
        >>> factor_tables()["factor_summary"]  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    panels = {n: data.alpha(p).reindex_like(mem).where(mem) for n, p in FACTORS.items()}
    table, series = sa.scan(
        [sa.Spec(n, "factor", p, sign=1) for n, p in panels.items()], n_jobs=4
    )
    bm = window(sa.ew_monthly()["bm"])
    summary, quant, sub, decay, monthly, q_monthly = {}, [], [], {}, {}, {}
    paired = {}
    for n, p in panels.items():
        f = window(sa.rank_frame(p))
        monthly[n] = f["ic"]
        q_monthly[n] = f[Q_COLS]
        paired[n] = window(series[n])[["q5_ew", "ls", "hy_vs_ew"]].assign(ic=f["ic"])
        t = table.loc[n]
        summary[n] = {
            "coverage": float(window(p.notna().sum(axis=1) / mem.sum(axis=1)).mean()),
            **ic_stats(f["ic"]),
            **{
                k: t[f"dev_{k}"]
                for k in (
                    "q5_ew",
                    "q5_ew_t",
                    "q5_ew_sec",
                    "q5_ew_sec_t",
                    "q5_ew_size",
                    "q5_ew_size_t",
                    "q1_ew",
                    "q1_ew_t",
                    "ls",
                    "ls_t",
                    "mono",
                    "lo_turnover",
                    "hy_turnover",
                    "hy_vs_ew",
                    "hy_vs_ew_t",
                    "hy_at_excess",
                    "hy_at_excess_t",
                )
            },
            "rank_autocorr": float(window(row_rank_corr(p, p.shift(1))).mean()),
        }
        for lab, base in (("ew", f["ew"]), ("bm", bm)):
            q = quantile_excess(f, base).add_suffix(f"_{lab}")
            quant.append(
                q.rename_axis("quantile")
                .reset_index()
                .melt("quantile", var_name="stat")
                .assign(factor=n)
            )
        for lab, (a, b) in config.SUB_PERIODS.items():
            g = f.loc[a:b]
            sub.append(
                {
                    "factor": n,
                    "period": lab,
                    "ic": g["ic"].mean(),
                    "ic_t": newey_west_t(g["ic"].dropna(), config.NW_LAGS),
                    "q5_ew": g["q5_ew"].mean() * 1200,
                    "q5_ew_t": newey_west_t(g["q5_ew"].dropna(), config.NW_LAGS),
                }
            )
        decay[n] = {
            k: float(window(row_rank_corr(p, nxt.shift(-(k - 1)))).mean())
            for k in HORIZONS
        }
    corr = pd.DataFrame(
        {
            a: {
                b: float(window(row_rank_corr(pa, pb)).mean())
                for b, pb in panels.items()
            }
            for a, pa in panels.items()
        }
    )
    return {
        "factor_summary": pd.DataFrame(summary).T.rename_axis("factor"),
        "factor_quantiles": pd.concat(quant).pivot(
            index="factor", columns=["stat", "quantile"], values="value"
        ),
        "factor_base": base_levels(f["ew"], bm),
        "factor_subperiods": pd.DataFrame(sub),
        "factor_ic_decay": pd.DataFrame(decay).T.rename_axis("factor"),
        "factor_ic_monthly": pd.DataFrame(monthly).rename_axis("month"),
        "factor_quantiles_monthly": pd.concat(q_monthly, axis=1).rename_axis("month"),
        "factor_base_monthly": pd.DataFrame({"ew": f["ew"], "bm": bm}).rename_axis(
            "month"
        ),
        "factor_corr": corr.rename_axis("factor"),
        "factor_corr_q5": pd.DataFrame({n: x["q5_ew"] for n, x in paired.items()})
        .corr()
        .rename_axis("factor"),
        "factor_pairs": pair_tests(paired).set_index(["new", "old", "metric"]),
    }


def sub_t(x: pd.Series) -> dict[str, float]:
    """期間別の NW t。

    Args:
        x (pd.Series): 月次の系列。

    Returns:
        dict[str, float]: ``t_{期間}`` → t。値が 12 か月に満たない期間は NaN。

    Examples:
        >>> i = pd.date_range("2022-01-31", periods=24, freq="M")
        >>> r = sub_t(pd.Series([0.1, 0.2] * 12, index=i))
        >>> r["t_2022_26"] > 2, np.isnan(r["t_2013_16"])
        (True, True)
    """
    out = {}
    for lab, (a, b) in SUB_PERIODS.items():
        y = x.loc[a:b].dropna()
        out[f"t_{lab}"] = (
            float(newey_west_t(y, config.NW_LAGS)) if len(y) >= 12 else np.nan
        )
    return out


def signal_checks(p: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """注意書きに使う内訳（どの銘柄から効果が来ているか）。値はどれも「その銘柄の等ウェイト − EW」。

    Args:
        p (dict[str, pd.DataFrame]): シグナル名 → 向きをそろえたパネル（フラグは真偽）。

    Returns:
        pd.DataFrame: 内訳 × ``n``（月平均の銘柄数、該当のある月だけ）・``mean_m``（%/月）・``t``・``n_months`` と、
            中央値どうしの差 ``median_m``・``median_t``。

    Examples:
        >>> signal_checks(panels)  # doctest: +SKIP
    """
    from auto_research_india.analysis.s07_retail_standalone.limit_check import (
        limit_days,
        monthly_hits,
    )
    from auto_research_india.common.sig_ownership import panels as own_panels

    mem, nxt = sa._base()
    hits = {
        k: monthly_hits(limit_days(side), mem.index, mem.columns)
        for k, side in (("lc", -1), ("uc", 1))
    }
    xpsu = own_panels()["own:mps_xpsu"].reindex_like(mem).fillna(False).astype(bool)
    covered = p["hier:peer_rev3r"].notna()
    masks: dict[str, pd.DataFrame] = {}
    for k in ("lc", "uc"):
        month, last = hits[k]
        masks[f"{k}_hit_locked"] = p[f"ev:{k}_hit"] & last
        masks[f"{k}_hit_released"] = p[f"ev:{k}_hit"] & ~last
        masks[f"{k}_12m_this_month"] = p[f"ret:{k}_12m"] & month
        masks[f"{k}_12m_earlier_only"] = p[f"ret:{k}_12m"] & ~month
    masks["prom_cut"] = p["ev:prom_cut"]
    masks["mps_xpsu"] = xpsu & mem
    masks["mps_psu"] = p["own:mps"] & ~xpsu
    masks["peer_covered"] = covered.where(
        covered.sum(axis=1) >= sa.MIN_VALID, False
    ).astype(bool)
    r0 = nxt.fillna(0.0).where(mem)
    ew, med = r0.mean(axis=1), r0.median(axis=1)
    rows = {}
    for k, m in masks.items():
        g = r0.where(m & mem)
        x = window(g.mean(axis=1) - ew).dropna() * 100
        y = window(g.median(axis=1) - med).dropna() * 100
        rows[k] = {
            "n": float(m.sum(axis=1).loc[x.index].mean()),
            "mean_m": float(x.mean()),
            "t": float(newey_west_t(x, config.NW_LAGS)),
            "median_m": float(y.mean()),
            "median_t": float(newey_west_t(y, config.NW_LAGS)),
            "n_months": float(len(x)),
        }
    return pd.DataFrame(rows).T.rename_axis("check")


def signal_misc(p: dict[str, pd.DataFrame], specs: list[sa.Spec]) -> pd.DataFrame:
    """重なり・割合・BM のウェイトと、連続値の 2 本だけの版との差。

    Args:
        p (dict[str, pd.DataFrame]): シグナル名 → 向きをそろえたパネル（フラグは真偽）。
        specs (list[sa.Spec]): 10 本の Spec。

    Returns:
        pd.DataFrame: 項目 × ``value``・``t``（t の無い項目は NaN）。割合は %。

    Examples:
        >>> signal_misc(panels, specs)  # doctest: +SKIP
    """
    mem, _ = sa._base()
    bm = data.benchmark().reindex_like(mem).fillna(0.0)
    avoid = [sp.name for sp in specs if sp.kind == "flag" and sp.sign < 0]
    any_avoid = pd.concat([p[k].stack() for k in avoid], axis=1).any(axis=1).unstack()
    full = axis.composite_specs(specs)
    ranks = axis.composite_specs([sp for sp in specs if sp.kind == "rank"])
    saved = data.alpha(FACTORS["10 signals"]).reindex_like(mem).where(mem)
    _, series = sa.scan(
        [sa.Spec("full", "share", full), sa.Spec("rank_only", "share", ranks)], n_jobs=2
    )
    rows: dict[str, tuple[float, float]] = {
        "any_avoid_share": (
            float(window(any_avoid.sum(axis=1) / mem.sum(axis=1)).mean() * 100),
            np.nan,
        ),
        "cut_also_sell3": (
            float(
                window((p["ev:prom_cut"] & p["own:prom_sell3"]).sum(axis=1)).sum()
                / window(p["ev:prom_cut"].sum(axis=1)).sum()
                * 100
            ),
            np.nan,
        ),
        "rebuilt_vs_file_corr": (
            float(window(row_rank_corr(full, saved)).min()),
            np.nan,
        ),
    }
    for k in avoid:
        w = window(bm.where(p[k], 0.0).sum(axis=1))
        rows[f"bm_weight {k}"] = (float(w.mean() * 100), np.nan)
    for c in ("q5_ew", "hy_vs_ew"):
        d = window(series["full"][c] - series["rank_only"][c]).dropna()
        rows[f"full_minus_rank_only {c}"] = (
            float(d.mean() * 1200),
            float(newey_west_t(d, config.NW_LAGS)),
        )
    return pd.DataFrame(rows, index=["value", "t"]).T.rename_axis("item")


def monthly_counts(p: dict[str, pd.DataFrame], mem: pd.DataFrame) -> pd.DataFrame:
    """シグナルごとの、当てはまる銘柄数の月次の推移（該当の無い月は 0）。

    Args:
        p (dict[str, pd.DataFrame]): シグナル名 → パネル。真偽のパネルは点灯した銘柄を、それ以外は値のある銘柄を数える。
        mem (pd.DataFrame): 月 × 銘柄の構成銘柄フラグ（bool）。

    Returns:
        pd.DataFrame: 行 = スコア月、列 = シグナル名と ``universe``（構成銘柄数）。

    Examples:
        >>> i = pd.to_datetime(["2013-01-31"])
        >>> m = pd.DataFrame([[True, True, False]], index=i)
        >>> flag = pd.DataFrame([[True, False, True]], index=i)
        >>> score = pd.DataFrame([[0.1, 0.2, 0.3]], index=i)
        >>> monthly_counts({"flag": flag, "score": score}, m).iloc[0].tolist()
        [1, 2, 2]
    """
    out = {}
    for k, x in p.items():
        x = x.reindex_like(mem)
        is_flag = all(t == bool for t in p[k].dtypes)
        hit = x.fillna(False).astype(bool) if is_flag else x.notna()
        out[k] = (hit & mem).sum(axis=1)
    return pd.DataFrame(out).assign(universe=mem.sum(axis=1)).rename_axis("month")


def count_tables() -> dict[str, pd.DataFrame]:
    """10 シグナルの点灯数の推移の表を作る。

    Returns:
        dict[str, pd.DataFrame]: ``signal_counts`` → 月 × シグナルの銘柄数。``any_avoid`` は避けるフラグのどれかが
            点灯した銘柄数、``universe`` は構成銘柄数。

    Examples:
        >>> count_tables()["signal_counts"]  # doctest: +SKIP
    """
    mem, _ = sa._base()
    specs = s_specs(axis.load_scans(), peer_rev3r_spec())
    p = {sp.name: sa._signed_panel(sp) for sp in specs}
    avoid = [sp.name for sp in specs if sp.kind == "flag" and sp.sign < 0]
    p["any_avoid"] = np.logical_or.reduce([p[k] for k in avoid])
    p["any_avoid"] = pd.DataFrame(p["any_avoid"], index=mem.index, columns=mem.columns)
    return {"signal_counts": window(monthly_counts(p, mem))}


def industry_mean(x: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    """同じ産業の全社（自社を含む）の平均。

    Args:
        x (pd.DataFrame): 月 × 銘柄の値（構成銘柄に絞ったもの）。
        industry (pd.DataFrame): 月 × 銘柄の産業コード（``x`` と同じ形）。

    Returns:
        pd.DataFrame: ``x`` と同じ形。産業の無い銘柄は NaN。

    Examples:
        >>> x = pd.DataFrame([[1.0, 3.0, 5.0]])
        >>> industry_mean(x, pd.DataFrame([[10, 10, 20]])).iloc[0].tolist()
        [2.0, 2.0, 5.0]
    """
    rows = {t: x.loc[t].groupby(industry.loc[t]).transform("mean") for t in x.index}
    return pd.DataFrame(rows).T.reindex(index=x.index, columns=x.columns)


def rank_residual(y: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    """月ごとに、``y`` の順位から ``z`` の順位で説明できる分を引いた残り（両方に値のある銘柄だけ）。

    Args:
        y (pd.DataFrame): 月 × 銘柄。
        z (pd.DataFrame): 同上。

    Returns:
        pd.DataFrame: ``y`` と同じ形の残差。

    Examples:
        >>> y = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
        >>> bool(np.allclose(rank_residual(y, y * 2), 0))
        True
    """
    z = z.reindex_like(y)
    ok = y.notna() & z.notna()
    a, b = (v.where(ok).rank(axis=1, pct=True) for v in (y, z))
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    return a - b.mul((a * b).sum(axis=1) / (b**2).sum(axis=1), axis=0)


def between_share(score: pd.DataFrame, group: pd.DataFrame) -> pd.Series:
    """順位のばらつき（分散）のうち、グループの間の差で決まる割合（1 なら、同じグループの銘柄は全部同じ順位）。

    Args:
        score (pd.DataFrame): 月 × 銘柄。
        group (pd.DataFrame): 同じ形のグループ番号（産業など）。

    Returns:
        pd.Series: 月 → 割合（0〜1）。

    Examples:
        >>> g = pd.DataFrame([[1, 1, 2, 2]])
        >>> between_share(pd.DataFrame([[1.0, 1.0, 5.0, 5.0]]), g).tolist()
        [1.0]
        >>> between_share(pd.DataFrame([[1.0, 5.0, 1.0, 5.0]]), g).tolist()
        [0.0]
    """
    rank = score.where(group.notna()).rank(axis=1)
    within = rank - industry_mean(rank, group)
    return 1 - within.var(axis=1) / rank.var(axis=1)


def sector_quintiles(score: pd.DataFrame) -> pd.DataFrame:
    """同じセクターの中で 5 等分したときの、分位ごとの超過（セクターの平均との差）。

    ``q5`` は :func:`auto_research_india.common.standalone.rank_frame` の ``q5_ew_sec`` と同じ値になる。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄（高いほど良い）。

    Returns:
        pd.DataFrame: スコア月 × ``q1``〜``q5``（翌月の超過、小数）。

    Examples:
        >>> sector_quintiles(score)["q5"].mean() * 1200  # doctest: +SKIP
    """
    mem, _ = sa._base()
    s = score.reindex_like(mem).where(mem)
    pct = sa._pct_within(s, sa.sector_groups()).to_numpy()
    q = np.floor(pct * sa.N_Q).clip(max=sa.N_Q - 1) + 1
    r = sa._nz(sa._demeaned_cached("sec"))
    return pd.DataFrame(
        {f"q{k}": sa._group_mean(r, q == k) for k in range(1, sa.N_Q + 1)},
        index=mem.index,
    )


def gics_tables() -> dict[str, pd.DataFrame]:
    """⑩の同業の決め方を、FactSet Hierarchy の売上構成と GICS 産業（6 桁）で比べる。

    元の値（``rev3r``）と月は同じで、同業の決め方だけを変える。GICS の版は自社を除く平均なので、同じ産業の中では
    自社の改訂の悪い銘柄ほど高く出る。その影響を見るため、自社を含む平均（``gics_incl``）と、自社の改訂の順位で
    説明できる分を除いた版（``*_ex_own``）も並べる。``*_common`` は両方に値のある銘柄だけの版。

    Returns:
        dict[str, pd.DataFrame]: ``signal_gics`` → 版 × 指標、``signal_gics_diff`` → Hierarchy − GICS の同じ月どうしの差、
        ``signal_gics_monthly`` → 主な 2 版の上位 20% の月次の超過（小数。``ew`` = 対 EW、``sector`` = 同じセクター内）、
        ``signal_gics_quantiles`` → 主な 2 版の分位ごとの超過の平均（%/年）。

    Examples:
        >>> gics_tables()["signal_gics"]  # doctest: +SKIP
    """
    from auto_research_india.bax_export.peer_rev_core import peer_signal
    from auto_research_india.common import sig_calendar

    mem, _ = sa._base()
    x = data.core("rev3r")
    own = x.reindex_like(mem).where(mem)
    rb = peer_signal(x).reindex_like(mem).where(mem)
    gi = sig_calendar.gics_peer_mean(x, mem)
    code = sig_calendar.gics().reindex(index=mem.index, columns=mem.columns)
    industry = (code // 100).where(mem)
    both = rb.notna() & gi.notna()
    versions = {
        "hierarchy": rb,
        "gics": gi,
        "gics_incl": industry_mean(own, industry),
        "hierarchy_common": rb.where(both),
        "gics_common": gi.where(both),
        "hierarchy_ex_own": rank_residual(rb, own),
        "gics_ex_own": rank_residual(gi, own),
    }
    valid = window(rb.notna().sum(axis=1) >= sa.MIN_VALID)
    months = valid[valid].index
    keep = pd.Series(mem.index.isin(months), index=mem.index)
    versions = {k: v.where(keep, axis=0) for k, v in versions.items()}
    _, series = sa.scan(
        [sa.Spec(k, "share", v, sign=1) for k, v in versions.items()], n_jobs=4
    )
    cols = ("q5_ew", "q5_ew_sec", "q5_ew_size", "q1_ew", "ls", "ic")
    frames = {
        k: sa.rank_frame(v)
        .loc[months, list(cols)]
        .assign(hy_vs_ew=series[k]["hy_vs_ew"].reindex(months))
        for k, v in versions.items()
    }

    def stats(f: pd.DataFrame) -> dict[str, float]:
        """月次の系列の平均（IC 以外は %/年）と NW t を 1 行にする。"""
        out = {}
        for c in f.columns:
            y = f[c].dropna()
            out[c] = float(y.mean() * (1 if c == "ic" else 1200))
            out[f"{c}_t"] = float(newey_west_t(y, config.NW_LAGS))
        return out

    rows = {
        k: {
            "n_months": float(len(months)),
            "n_names": float(versions[k].loc[months].notna().sum(axis=1).mean()),
            "corr_own": float(row_rank_corr(versions[k], own).loc[months].mean()),
            "industry_share": float(
                between_share(versions[k].loc[months], industry.loc[months]).mean()
            ),
            **stats(f),
            **{
                f"{c}_{lab}": float(f.loc[a:b, c].mean() * 1200)
                for c in ("q5_ew", "q5_ew_sec")
                for lab, (a, b) in SUB_PERIODS.items()
            },
            **{f"q5_ew_sec_{k}": v for k, v in sub_t(f["q5_ew_sec"]).items()},
        }
        for k, f in frames.items()
    }
    pairs = (
        ("hierarchy", "gics"),
        ("hierarchy", "gics_incl"),
        ("hierarchy_common", "gics_common"),
        ("hierarchy_ex_own", "gics_ex_own"),
    )
    diff = {f"{a} - {b}": stats(frames[a] - frames[b]) for a, b in pairs}
    monthly, quantiles = {}, {}
    for k in ("hierarchy", "gics"):
        f = sa.rank_frame(versions[k]).loc[months]
        qs = {f"q{i}": f[f"q{i}"] - f["ew"] for i in range(1, sa.N_Q + 1)}
        sec = sector_quintiles(versions[k]).loc[months]
        monthly |= {f"{k}|ew": f["q5_ew"], f"{k}|sector": f["q5_ew_sec"]}
        quantiles[f"{k}|ew"] = pd.DataFrame(qs).mean() * 1200
        quantiles[f"{k}|sector"] = sec.mean() * 1200
    return {
        "signal_gics": pd.DataFrame(rows).T.rename_axis("version"),
        "signal_gics_diff": pd.DataFrame(diff).T.rename_axis("pair"),
        "signal_gics_monthly": pd.DataFrame(monthly),
        "signal_gics_quantiles": pd.DataFrame(quantiles).T.rename_axis("version"),
    }


def blom_rows(x: pd.DataFrame) -> pd.DataFrame:
    """月ごとに、順位を標準正規分布の値に直す（Blom）。同順位は平均順位。

    Args:
        x (pd.DataFrame): 月 × 銘柄の値。

    Returns:
        pd.DataFrame: ``x`` と同じ形。

    Examples:
        >>> blom_rows(pd.DataFrame([[1.0, 5.0, 9.0]])).round(3).iloc[0].tolist()
        [-0.869, 0.0, 0.869]
    """
    u = x.rank(axis=1).sub(0.375).div(x.notna().sum(axis=1) + 0.25, axis=0)
    return pd.DataFrame(norm.ppf(u), index=x.index, columns=x.columns)


def neutral_score(
    x: pd.DataFrame,
    sector: pd.DataFrame,
    log_cap: pd.DataFrame,
    control: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """素材を Blom スコアにし、セクターと規模で説明できる分を引いて、標準偏差 1 にそろえる。

    既存のスリーブと同じ処理（仕様は ``india_archive/docs/analyze_memo/06_composite_strategy.md`` の 6.4 節）。

    Args:
        x (pd.DataFrame): 月 × 銘柄の値（構成銘柄に絞ったもの）。
        sector (pd.DataFrame): GICS セクター（2 桁）。構成外は NaN か負の値。
        log_cap (pd.DataFrame): 時価総額の対数（月ごとの定数の差は結果に影響しない）。
        control (pd.DataFrame | None): 一緒に引く別のスコア（例: モメンタムの Blom スコア）。値の無い銘柄は NaN になる。

    Returns:
        pd.DataFrame: ``x`` と同じ形。銘柄数が説明変数の数以下の月は全部 NaN。

    Examples:
        >>> x = pd.DataFrame([[1.0, 2.0, 3.0, 5.0, 4.0, 6.0]])
        >>> sec = pd.DataFrame([[10, 10, 10, 20, 20, 20]])
        >>> cap = pd.DataFrame([[1.0, 3.0, 2.0, 1.0, 2.0, 4.0]])
        >>> z = neutral_score(x, sec, cap).iloc[0]
        >>> bool(abs(z[:3].sum()) < 1e-9), round(float(z.std()), 6)
        (True, 1.0)
    """
    z = blom_rows(x)
    rows = {}
    for t in z.index:
        y, c = z.loc[t], log_cap.loc[t]
        ok = (y.notna() & np.isfinite(c) & (sector.loc[t] > 0)).to_numpy()
        extra = [] if control is None else [control.loc[t].to_numpy(dtype=float)]
        for e in extra:
            ok = ok & np.isfinite(e)
        out = np.full(len(y), np.nan)
        dummies = pd.get_dummies(sector.loc[t].to_numpy()[ok]).to_numpy(dtype=float)
        # 必要な銘柄数の判定は元の実装に合わせる（値の無いセクターのダミー・規模・定数項も数える）
        n_sector = sector.loc[t][sector.loc[t] > 0].nunique()
        if ok.sum() > n_sector + 2 + len(extra):
            design = np.column_stack(
                [dummies, c.to_numpy()[ok], *(e[ok] for e in extra)]
            )
            target = y.to_numpy()[ok]
            beta, *_ = np.linalg.lstsq(design, target, rcond=None)
            resid = target - design @ beta
            out[ok] = resid / resid.std(ddof=1)
        rows[t] = out
    return pd.DataFrame.from_dict(rows, orient="index", columns=x.columns)


def market_tables() -> dict[str, pd.DataFrame]:
    """market（``sleeve_b``）を作る 2 つの素材の成績と、足す効果。

    market = モメンタム（12-1 か月）と、含み益率（60 か月の CGO、含み益の銘柄だけ）の、中立化したスコアの平均。
    ``momentum``・``gain`` は実際に使っている形（セクターと規模を中立化）、``*_raw`` は中立化する前、
    ``cgo_all`` は含み損の銘柄も含めた CGO（中立化あり）。

    Returns:
        dict[str, pd.DataFrame]: 出力ファイル名（拡張子なし）→ 表。

    Examples:
        >>> market_tables()["market_parts"]  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    mom = data.core("mom12_1").reindex_like(mem).where(mem)
    cgo = data.alpha("cgo/cgo_60m").reindex_like(mem).where(mem)
    log_cap = np.log(data.universe().reindex_like(mem).where(mem))
    sector = (gics_codes(mem) // 1_000_000).where(mem)
    gain = cgo.where(cgo > 0)
    z_mom, z_gain = (neutral_score(x, sector, log_cap) for x in (mom, gain))
    both = pd.concat([z_mom.stack(), z_gain.stack()], axis=1).mean(axis=1).unstack()
    rebuilt = blom_rows(both.reindex_like(mem))
    saved = data.alpha(FACTORS["market"]).reindex_like(mem).where(mem)
    versions = {
        "momentum": z_mom,
        "gain": z_gain,
        "market": saved,
        "momentum_raw": mom,
        "gain_raw": gain,
        "cgo_all": neutral_score(cgo, sector, log_cap),
    }
    table, series = sa.scan(
        [sa.Spec(k, "share", v, sign=1) for k, v in versions.items()], n_jobs=4
    )
    bm = window(sa.ew_monthly()["bm"])
    parts, monthly, q_monthly = {}, {}, {}
    for k, v in versions.items():
        f = window(sa.rank_frame(v))
        q_monthly[k] = f[Q_COLS]
        monthly[k] = window(series[k])[["q5_ew", "ls", "hy_vs_ew"]].assign(ic=f["ic"])
        ew, vs_bm = quantile_excess(f, f["ew"]), quantile_excess(f, bm)
        parts[k] = {
            "coverage": float(window(v.notna().sum(axis=1) / mem.sum(axis=1)).mean()),
            "n_months": float(f["ic"].notna().sum()),
            **ic_stats(f["ic"]),
            **{f"{c}_ew": float(ew.loc[c, "excess"]) for c in Q_COLS},
            "q1_ew_t": float(ew.loc["q1", "t"]),
            "q5_ew_t": float(ew.loc["q5", "t"]),
            "q5_bm": float(vs_bm.loc["q5", "excess"]),
            "q5_bm_t": float(vs_bm.loc["q5", "t"]),
            **{
                c: float(table.loc[k, f"dev_{c}"])
                for c in ("ls", "ls_t", "hy_vs_ew", "hy_vs_ew_t", "hy_turnover")
            },
            **{
                f"{c}_{lab}": float(f.loc[a:b, c].mean() * (1 if c == "ic" else 1200))
                for c in ("ic", "q5_ew")
                for lab, (a, b) in SUB_PERIODS.items()
            },
            **{f"q5_ew_{n}": x for n, x in sub_t(f["q5_ew"]).items()},
        }
    pairs = []
    for a, b in (("market", "momentum"), ("market", "gain"), ("gain", "cgo_all")):
        for c in monthly[a].columns:
            d = (monthly[a][c] - monthly[b][c]).dropna()
            scale = 1 if c == "ic" else 1200
            t = float(newey_west_t(d, config.NW_LAGS))
            pairs.append(
                {"new": a, "old": b, "metric": c, "diff": d.mean() * scale, "t": t}
            )
    half = gain.rank(axis=1, pct=True)
    groups = {
        "gain_high": half > 0.5,
        "gain_low": half <= 0.5,
        "loss": cgo <= 0,
        "missing": cgo.isna() & mem,
    }
    r0 = nxt.fillna(0.0).where(mem)
    pct = saved.rank(axis=1, pct=True)
    mom_pct = z_mom.rank(axis=1, pct=True)
    rows = {}
    for k, g in groups.items():
        x = window(r0.where(g).mean(axis=1) - r0.mean(axis=1)).dropna()
        rows[k] = {
            "share": float(window(g.sum(axis=1) / mem.sum(axis=1)).mean()),
            "share_min": float(window(g.sum(axis=1) / mem.sum(axis=1)).min()),
            "share_max": float(window(g.sum(axis=1) / mem.sum(axis=1)).max()),
            "excess": float(x.mean() * 1200),
            "t": float(newey_west_t(x, config.NW_LAGS)),
            "market_pct": float(window(pct.where(g).mean(axis=1)).mean()),
            "momentum_pct": float(window(mom_pct.where(g).mean(axis=1)).mean()),
            **{
                f"excess_{n}": float(x.loc[a:b].mean() * 1200)
                for n, (a, b) in SUB_PERIODS.items()
            },
            **sub_t(x),
        }
    gap = (rebuilt - saved).abs()
    q5 = pd.DataFrame({k: m["q5_ew"] for k, m in monthly.items()}).corr()
    misc = {
        "rebuilt_max_gap": float(gap.max().max()),
        "rebuilt_na_mismatch": float((rebuilt.isna() != saved.isna()).sum().sum()),
        "corr_momentum_gain": float(window(row_rank_corr(z_mom, z_gain)).mean()),
        "corr_market_momentum": float(window(row_rank_corr(saved, z_mom)).mean()),
        "corr_market_gain": float(window(row_rank_corr(saved, z_gain)).mean()),
        "corr_raw_mom_cgo": float(window(row_rank_corr(mom, cgo)).mean()),
        "corr_q5_momentum_gain": float(q5.loc["momentum", "gain"]),
    }
    return {
        "market_parts": pd.DataFrame(parts).T.rename_axis("version"),
        "market_pairs": pd.DataFrame(pairs).set_index(["new", "old", "metric"]),
        "market_groups": pd.DataFrame(rows).T.rename_axis("group"),
        "market_misc": pd.Series(misc, name="value").rename_axis("item").to_frame(),
        "market_quantiles_monthly": pd.concat(q_monthly, axis=1).rename_axis("month"),
    }


def mean_t(x: pd.Series, scale: float = 1200.0) -> tuple[float, float]:
    """月次系列の平均（``scale`` 倍）と、Newey–West の t。

    Args:
        x (pd.Series): 月次の値（欠けた月は除く）。
        scale (float): 平均にかける倍率（既定は %/年）。

    Returns:
        tuple[float, float]: 平均と t。

    Examples:
        >>> round(mean_t(pd.Series([0.01, 0.02, 0.0, 0.01, None]))[0], 1)
        12.0
    """
    y = x.dropna()
    return float(y.mean() * scale), float(newey_west_t(y, config.NW_LAGS))


#: CGO の値の区切り（小数）と名前。0 で、含み益と含み損を分ける
CGO_EDGES: list[float] = [-np.inf, -0.2, 0.0, 0.1, 0.2, 0.4, np.inf]
CGO_BINS: list[str] = [
    "< -20%",
    "-20% to 0%",
    "0% to 10%",
    "10% to 20%",
    "20% to 40%",
    "> 40%",
]


def bin_means(level: pd.DataFrame, values: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """CGO の大きさで銘柄を分け、区分ごとに値を平均する（月ごとに平均してから、月の平均）。

    Args:
        level (pd.DataFrame): 月 × 銘柄の CGO（小数）。区間は「下限より大きく、上限以下」。
        values (dict[str, pd.DataFrame]): 列名 → 同じ形の値。

    Returns:
        pd.DataFrame: :data:`CGO_BINS` × ``n_names``（銘柄数の月平均）と ``values`` の列。

    Examples:
        >>> lv = pd.DataFrame([[-0.5, 0.05, 0.08, 0.9]])
        >>> t = bin_means(lv, {"x": pd.DataFrame([[1.0, 2.0, 4.0, 8.0]])})
        >>> t.loc["0% to 10%"].tolist(), int(t["n_names"].sum())
        ([2.0, 3.0], 4)
    """
    rows = {}
    for name, lo, hi in zip(CGO_BINS, CGO_EDGES[:-1], CGO_EDGES[1:], strict=True):
        m = (level > lo) & (level <= hi)
        rows[name] = {"n_names": float(m.sum(axis=1).mean())} | {
            k: float(v.where(m).mean(axis=1).mean()) for k, v in values.items()
        }
    return pd.DataFrame(rows).T.rename_axis("bin")


def cgo_side_tables() -> dict[str, pd.DataFrame]:
    """CGO を全銘柄・含み益だけ・含み損だけに分けた成績と、market に入れる形を変えたときの成績。

    含み益だけを使う設計の説明に使う。採用したときの検証は ``india_archive/notebooks/10_cgo_sign.ipynb``
    （2008-01〜2026-07、中立化なし）で、ここでは資料と同じ期間・同じ中立化でやり直す。
    ``*_mn`` は、セクターと規模に加えてモメンタムの分も引いた版。``loss_min30`` は銘柄数の下限を 60 から 30 に下げた版、
    ``*_common`` は含み益だけ・含み損だけの両方で分位を作れる月だけの版。

    Returns:
        dict[str, pd.DataFrame]: ``cgo_sides``（片側ごと）、``cgo_sides_diff``（含み益 − 含み損）、
        ``cgo_designs``（market の作り方ごと）、``cgo_designs_diff``（作り方どうしの差）、``cgo_points``（CGO の大きさごとの、
        全銘柄に付ける版と含み益だけの版の点。点は標準偏差 1 のスコア、``market_*`` は market の順位（0〜1））。

    Examples:
        >>> cgo_side_tables()["cgo_sides"]  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    mom = data.core("mom12_1").reindex_like(mem).where(mem)
    cgo = data.alpha("cgo/cgo_60m").reindex_like(mem).where(mem)
    log_cap = np.log(data.universe().reindex_like(mem).where(mem))
    sector = (gics_codes(mem) // 1_000_000).where(mem)
    sides = {"all": cgo, "gain": cgo.where(cgo > 0), "loss": cgo.where(cgo < 0)}
    score = {k: neutral_score(x, sector, log_cap) for k, x in sides.items()}
    for k, x in sides.items():
        z = blom_rows(mom.where(x.notna()))
        score[f"{k}_mn"] = neutral_score(x, sector, log_cap, control=z)
    frames = {k: window(sa.rank_frame(v)) for k, v in score.items()}
    frames["loss_min30"] = window(sa.rank_frame(score["loss"], min_valid=30))
    for tail in ("", "_mn"):
        g, x = frames[f"gain{tail}"], frames[f"loss{tail}"]
        both = g["ic"].notna() & x["ic"].notna()
        frames[f"gain{tail}_common"] = g[both]
        frames[f"loss{tail}_common"] = x[both]
    rows = {}
    for k, f in frames.items():
        ls, ls_t = mean_t(f["ls"])
        ic, ic_t = mean_t(f["ic"], 1)
        rows[k] = {
            "n_months": float(f["ic"].notna().sum()),
            "n_names": float(f.loc[f["ic"].notna(), "n_valid"].mean()),
            **{f"{c}_ew": mean_t(f[c] - f["ew"])[0] for c in Q_COLS},
            "q1_ew_t": mean_t(f["q1_ew"])[1],
            "q5_ew_t": mean_t(f["q5_ew"])[1],
            "ls": ls,
            "ls_t": ls_t,
            "ic": ic,
            "ic_t": ic_t,
            **{
                f"ls_{n}": mean_t(f["ls"].loc[a:b])[0]
                for n, (a, b) in SUB_PERIODS.items()
            },
        }
    diff = {}
    for tail in ("", "_mn"):
        g, x = frames[f"gain{tail}_common"], frames[f"loss{tail}_common"]
        for c, scale in (("ls", 1200.0), ("ic", 1.0)):
            d, t = mean_t(g[c] - x[c], scale)
            diff[f"gain - loss{tail}", c] = {"diff": d, "t": t}
    r0 = nxt.fillna(0.0).where(mem)
    d, t = mean_t(
        window(r0.where(cgo > 0).mean(axis=1) - r0.where(cgo < 0).mean(axis=1))
    )
    diff["group mean: gain - loss", "return"] = {"diff": d, "t": t}

    z_mom = neutral_score(mom, sector, log_cap)
    designs = {"momentum": z_mom}
    for k in sides:
        pair = pd.concat([z_mom.stack(), score[k].stack()], axis=1)
        both = pair.mean(axis=1).unstack().reindex_like(mem)
        designs[f"momentum + {k}"] = blom_rows(both)
    points = bin_means(
        window(cgo),
        {
            "point_all": window(score["all"]),
            "point_gain": window(score["gain"]),
            "momentum": window(z_mom),
            **{
                f"market_{k}": window(designs[f"momentum + {k}"].rank(axis=1, pct=True))
                for k in ("all", "gain")
            },
        },
    )
    table, series = sa.scan(
        [sa.Spec(k, "share", v, sign=1) for k, v in designs.items()], n_jobs=4
    )
    monthly, drows = {}, {}
    for k, v in designs.items():
        ic = window(sa.rank_frame(v))["ic"]
        monthly[k] = window(series[k])[["q5_ew", "ls", "hy_vs_ew"]].assign(ic=ic)
        drows[k] = {"hy_turnover": float(table.loc[k, "dev_hy_turnover"])}
        for c in monthly[k]:
            scale = 1.0 if c == "ic" else 1200.0
            drows[k][c], drows[k][f"{c}_t"] = mean_t(monthly[k][c], scale)
        for n, (a, b) in SUB_PERIODS.items():
            drows[k][f"q5_ew_{n}"] = mean_t(monthly[k]["q5_ew"].loc[a:b])[0]
    ddiff = {}
    pairs = [(f"momentum + {k}", "momentum") for k in sides]
    for a, b in [*pairs, ("momentum + gain", "momentum + all")]:
        for c in monthly[a]:
            scale = 1.0 if c == "ic" else 1200.0
            d, t = mean_t(monthly[a][c] - monthly[b][c], scale)
            ddiff[a, b, c] = {"diff": d, "t": t}
    return {
        "cgo_sides": pd.DataFrame(rows).T.rename_axis("version"),
        "cgo_sides_diff": pd.DataFrame(diff).T.rename_axis(["pair", "metric"]),
        "cgo_designs": pd.DataFrame(drows).T.rename_axis("design"),
        "cgo_designs_diff": pd.DataFrame(ddiff).T.rename_axis(["new", "old", "metric"]),
        "cgo_points": points,
    }


def rebuild_sleeve(scores: dict[str, pd.DataFrame], like: pd.DataFrame) -> pd.DataFrame:
    """向きをそろえた材料のスコアを、値のあるものだけで単純平均し、Blom スコアに直す。

    Args:
        scores (dict[str, pd.DataFrame]): 材料 → 月 × 銘柄のスコア（高いほど良い）。
        like (pd.DataFrame): 返す表の形（構成フラグ）。

    Returns:
        pd.DataFrame: ``like`` と同じ形。どの材料も無い銘柄は NaN。

    Examples:
        >>> a = pd.DataFrame([[1.0, 2.0, 3.0]])
        >>> b = pd.DataFrame([[np.nan, 2.0, 5.0]])
        >>> rebuild_sleeve({"a": a, "b": b}, a).round(2).iloc[0].tolist()
        [-0.87, 0.0, 0.87]
    """
    total = sum(x.reindex_like(like).fillna(0.0) for x in scores.values())
    count = sum(x.reindex_like(like).notna().astype(int) for x in scores.values())
    return blom_rows((total / count.where(count > 0)).reindex_like(like))


def sleeve_tables(name: str) -> dict[str, pd.DataFrame]:
    """fundamentals・revisions を作る材料ごとの成績と、組み合わせの効果。

    材料は :data:`SLEEVES`、材料のまとまりは :data:`SLEEVE_GROUPS`。どの材料も、実際に使っている形
    （Blom スコア → セクターと規模を中立化 → 向きをそろえる）で評価し、保存されているスリーブを作り直せることも確かめる。

    Args:
        name (str): ``"fundamentals"`` または ``"revisions"``。

    Returns:
        dict[str, pd.DataFrame]: 出力ファイル名（拡張子なし）→ 表。``{name}_parts``（成績）、``{name}_drop``
        （材料を 1 つ外したときの差 = スリーブ − 外した版）、``{name}_pairs``（スリーブ − 材料のまとまり）、``{name}_corr``（スコアの順位相関）、``{name}_corr_q5``
        （上位 20% の月次の超過の相関）、``{name}_decay``（k か月先のリターンとの IC）、``{name}_misc``
        （作り直しの確認、値の無い銘柄の成績など）、``{name}_quantiles_monthly``（分位の月次リターン）。

    Examples:
        >>> sleeve_tables("revisions")["revisions_parts"]  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    log_cap = np.log(data.universe().reindex_like(mem).where(mem))
    sector = (gics_codes(mem) // 1_000_000).where(mem)
    raw = {k: data.core(k).reindex_like(mem).where(mem) for k in SLEEVES[name]}
    z = {
        k: s * neutral_score(raw[k], sector, log_cap) for k, s in SLEEVES[name].items()
    }
    saved = data.alpha(FACTORS[name]).reindex_like(mem).where(mem)
    groups = {
        g: rebuild_sleeve({k: z[k] for k in ks}, mem)
        for g, ks in SLEEVE_GROUPS[name].items()
    }
    versions = {**z, **groups, name: saved}
    table, series = sa.scan(
        [sa.Spec(k, "share", v, sign=1) for k, v in versions.items()], n_jobs=4
    )
    bm = window(sa.ew_monthly()["bm"])
    frames = {k: window(sa.rank_frame(v)) for k, v in versions.items()}
    parts, decay = {}, {}
    for k, v in versions.items():
        f, hy = frames[k], window(series[k])["hy_vs_ew"]
        parts[k] = {
            "coverage": float(window(v.notna().sum(axis=1) / mem.sum(axis=1)).mean()),
            "n_months": float(f["ic"].notna().sum()),
            **ic_stats(f["ic"]),
            **{f"{c}_ew": mean_t(f[c] - f["ew"])[0] for c in Q_COLS},
            "q1_ew_t": mean_t(f["q1_ew"])[1],
            "q5_ew_t": mean_t(f["q5_ew"])[1],
            "q5_bm": mean_t(f["q5"] - bm)[0],
            "q5_bm_t": mean_t(f["q5"] - bm)[1],
            "ls": mean_t(f["ls"])[0],
            "ls_t": mean_t(f["ls"])[1],
            "hy_vs_ew": mean_t(hy)[0],
            "hy_vs_ew_t": mean_t(hy)[1],
            "hy_turnover": float(table.loc[k, "dev_hy_turnover"]),
            "rank_autocorr": float(window(row_rank_corr(v, v.shift(1))).mean()),
            **{
                f"{c}_{lab}": mean_t(f[c].loc[a:b], 1 if c == "ic" else 1200)[0]
                for c in ("ic", "q5_ew")
                for lab, (a, b) in SUB_PERIODS.items()
            },
            **{f"q5_ew_{n}": x for n, x in sub_t(f["q5_ew"]).items()},
        }
        decay[k] = {
            h: float(window(row_rank_corr(v, nxt.shift(-(h - 1)))).mean())
            for h in HORIZONS
        }
    pairs, drop = {}, {}
    for g in groups:
        a, b = (
            window(series[k])[["q5_ew", "hy_vs_ew"]].assign(ic=frames[k]["ic"])
            for k in (name, g)
        )
        for c in a:
            d, t = mean_t(a[c] - b[c], 1.0 if c == "ic" else 1200.0)
            pairs[g, c] = {"diff": d, "t": t}
    for k in z:
        without = rebuild_sleeve({j: x for j, x in z.items() if j != k}, mem)
        g = window(sa.rank_frame(without))
        for c, scale in (("q5_ew", 1200.0), ("ls", 1200.0), ("ic", 1.0)):
            d, t = mean_t(frames[name][c] - g[c], scale)
            drop[k, c] = {"diff": d, "t": t}
    corr = pd.DataFrame(
        {
            a: {
                b: float(window(row_rank_corr(x, y)).mean())
                for b, y in versions.items()
            }
            for a, x in versions.items()
        }
    )
    rebuilt = rebuild_sleeve(z, mem)
    r0 = nxt.fillna(0.0).where(mem)
    missing = saved.isna() & mem
    share = window(missing.sum(axis=1) / mem.sum(axis=1))
    lost = window(r0.where(missing).mean(axis=1) - r0.mean(axis=1))
    misc = {
        "rebuilt_max_gap": float((rebuilt - saved).abs().max().max()),
        "rebuilt_na_mismatch": float((rebuilt.isna() != saved.isna()).sum().sum()),
        "missing_share": float(share.mean()),
        "missing_share_max": float(share.max()),
        "missing_excess": mean_t(lost)[0],
        "missing_excess_t": mean_t(lost)[1],
        **{
            f"missing_excess_{lab}": mean_t(lost.loc[a:b])[0]
            for lab, (a, b) in SUB_PERIODS.items()
        },
        **{
            f"missing_share_{lab}": float(share.loc[a:b].mean())
            for lab, (a, b) in SUB_PERIODS.items()
        },
        **{
            f"zero_share_{k}": float(
                window((x == 0).sum(axis=1) / x.notna().sum(axis=1)).mean()
            )
            for k, x in raw.items()
        },
    }
    q5 = pd.DataFrame({k: f["q5_ew"] for k, f in frames.items()}).corr()
    return {
        f"{name}_parts": pd.DataFrame(parts).T.rename_axis("version"),
        f"{name}_drop": pd.DataFrame(drop).T.rename_axis(["dropped", "metric"]),
        f"{name}_pairs": pd.DataFrame(pairs).T.rename_axis(["group", "metric"]),
        f"{name}_corr": corr.rename_axis("version"),
        f"{name}_corr_q5": q5.rename_axis("version"),
        f"{name}_decay": pd.DataFrame(decay).T.rename_axis("version"),
        f"{name}_misc": pd.Series(misc, name="value").rename_axis("item").to_frame(),
        f"{name}_quantiles_monthly": pd.concat(
            {k: f[Q_COLS] for k, f in frames.items()}, axis=1
        ).rename_axis("month"),
    }


#: 「拡大の抑制」の 3 つの材料 → 生の値の区切り（小さいほど良い指標。``ta_grw`` は %、ほかは比率）
GROWTH_EDGES: dict[str, list[float]] = {
    "xfin_sp": [-np.inf, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, np.inf],
    "xfin_cf": [-np.inf, -0.10, -0.05, 0.0, 0.05, 0.10, np.inf],
    "ta_grw": [-np.inf, -10.0, 0.0, 10.0, 20.0, 40.0, np.inf],
}


def bucket_label(lo: float, hi: float, percent: bool) -> str:
    """値の区切りの見出し。

    Args:
        lo (float): 下限（含まない）。
        hi (float): 上限（含む）。
        percent (bool): 値がすでに % か（比率なら 100 倍する）。

    Returns:
        str: 見出し。マイナスは ``−``（U+2212）。

    Examples:
        >>> bucket_label(-np.inf, -0.1, False), bucket_label(0.0, 10.0, True), bucket_label(0.2, np.inf, False)
        ('< −10%', '0 to 10%', '> 20%')
    """
    a, b = (x if percent else x * 100 for x in (lo, hi))
    a, b = (
        f"{x:.0f}".replace("-0", "0").replace("-", "−") if np.isfinite(x) else ""
        for x in (a, b)
    )
    if not a:
        return f"< {b}%"
    return f"> {a}%" if not b else f"{a} to {b}%"


def growth_tables() -> dict[str, pd.DataFrame]:
    """NOA・外部資金調達・総資産が減っている銘柄の扱いを確かめる（生の値の大きさ別の成績と、分位の中身）。

    Returns:
        dict[str, pd.DataFrame]: ``growth_buckets``（生の値の区切り × 対 EW の超過、%/年）、``growth_splits``
        （上位 20% を、値がマイナスの銘柄とそれ以外に分けた成績など）、``growth_quintiles``（分位ごとの中央値と、
        マイナスの銘柄の割合、NOA の分位では会社の特徴の中央値も）。

    Examples:
        >>> growth_tables()["growth_buckets"]  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    log_cap = np.log(data.universe().reindex_like(mem).where(mem))
    sector = (gics_codes(mem) // 1_000_000).where(mem)
    # 分位の成績（rank_frame）とそろえ、リターンの欠けた銘柄は 0 とする
    ret = window(nxt.where(mem).fillna(0.0).where(mem))
    ew = ret.mean(axis=1)

    def core(k: str) -> pd.DataFrame:
        return window(data.core(k).reindex_like(mem).where(mem))

    def stats(mask: pd.DataFrame) -> dict[str, float]:
        hit = mask & ret.notna()
        x = ret.where(hit).mean(axis=1) - ew
        mean, t = mean_t(x.dropna())
        sub = {
            f"excess_{lab}": mean_t(x.loc[a:b].dropna())[0]
            for lab, (a, b) in SUB_PERIODS.items()
        }
        n = hit.sum(axis=1)
        return {"excess": mean, "t": t, "n_names": n.mean(), **sub}

    buckets, splits, quintiles = [], [], []
    traits = ("ta_grw", "xfin_cf", "ocf_ta", "roe_act")
    fund = data.alpha(FACTORS["fundamentals"]).reindex_like(mem).where(mem)
    top = window(sa._pct(fund)) >= 1.0 - sa.TOP_SHARE
    for k, edges in GROWTH_EDGES.items():
        x = core(k)
        z = window(
            neutral_score(data.core(k).reindex_like(mem).where(mem), sector, log_cap)
        )
        q = np.floor(sa._pct(-z) * sa.N_Q).clip(upper=sa.N_Q - 1) + 1
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (x > lo) & (x <= hi)
            share = float((m.sum(axis=1) / x.notna().sum(axis=1)).mean())
            label = bucket_label(lo, hi, k == "ta_grw")
            buckets.append({"factor": k, "bucket": label, "share": share, **stats(m)})
        for name, m in {
            "q5": q == 5,
            "q5_negative": (q == 5) & (x < 0),
            "q5_other": (q == 5) & (x >= 0),
            "negative": x < 0,
            "other": x >= 0,
        }.items():
            splits.append({"factor": k, "split": name, **stats(m)})
        for i in range(1, 6):
            v = x.where(q == i)
            row = {
                "factor": k,
                "quintile": f"q{i}",
                "median": float(v.median(axis=1).mean()),
                "share_negative": float(
                    ((v < 0).sum(axis=1) / v.notna().sum(axis=1)).mean()
                ),
            }
            if k == "xfin_sp":
                for c in traits:
                    row[c] = float(core(c).where(q == i).median(axis=1).mean())
                roe = core("roe_act").where(q == i)
                row["share_loss"] = float(
                    ((roe < 0).sum(axis=1) / roe.notna().sum(axis=1)).mean()
                )
                down, ta = v < 0, core("ta_grw")
                known = (down & ta.notna()).sum(axis=1)
                row["negative_but_assets_up"] = float(
                    ((down & (ta > 0)).sum(axis=1) / known.where(known > 0)).mean()
                )
                # この分位の赤字・黒字の会社が、fundamentals の上位 20% に入る割合
                for lab, m in {"loss": roe < 0, "profit": roe >= 0}.items():
                    n = m.sum(axis=1)
                    row[f"{lab}_in_fundamentals_top"] = float(
                        ((m & top).sum(axis=1) / n.where(n > 0)).mean()
                    )
            quintiles.append(row)
    return {
        "growth_buckets": pd.DataFrame(buckets).set_index("factor"),
        "growth_splits": pd.DataFrame(splits).set_index("factor"),
        "growth_quintiles": pd.DataFrame(quintiles).set_index("factor"),
    }


def gics_codes(mem: pd.DataFrame) -> pd.DataFrame:
    """構成銘柄の GICS コード（8 桁）。

    Args:
        mem (pd.DataFrame): 月 × 銘柄の構成フラグ。

    Returns:
        pd.DataFrame: ``mem`` と同じ形。

    Examples:
        >>> gics_codes(mem)  # doctest: +SKIP
    """
    from auto_research_india.common import sig_calendar

    return sig_calendar.gics().reindex(index=mem.index, columns=mem.columns)


def signal_tables() -> dict[str, pd.DataFrame]:
    """10 シグナルの単独の検証の表を作る。

    ``raw_*`` は仮説の向きをかけない「フラグ銘柄（連続値は上位 20%）− EW」の月平均（%/月）で、避けるフラグではマイナスが仮説どおり。

    Returns:
        dict[str, pd.DataFrame]: 出力ファイル名（拡張子なし）→ 表。

    Examples:
        >>> signal_tables()["signal_summary"]  # doctest: +SKIP
    """
    mem, _ = sa._base()
    specs = s_specs(axis.load_scans(), peer_rev3r_spec())
    table, _ = sa.scan(specs, n_jobs=4)
    n_mem = mem.sum(axis=1)
    rows, quant, paneled = {}, [], {}
    for sp in specs:
        p = paneled[sp.name] = sa._signed_panel(sp)
        t = table.loc[sp.name]
        side = sp.sign if sp.kind == "flag" else 1
        if sp.kind == "flag":
            f = window(sa.flag_frame(p, sp.sign))
            n_hit = f["n_flag"]
        else:
            f = window(sa.rank_frame(p))
            n_hit = f["n_valid"]
            quant.append(
                quantile_excess(f, f["ew"])
                .rename_axis("quantile")
                .reset_index()
                .assign(signal=sp.name)
            )
        x = f["q5_ew"].dropna() * side * 100
        n_hit = n_hit.loc[x.index]  # シグナルが有効な月だけで数える
        rows[sp.name] = {
            "kind": sp.kind,
            "sign": sp.sign,
            "n_months": float(len(x)),
            "first": x.index[0].strftime("%Y-%m"),
            "n_names": float(n_hit.mean()),
            "share": float((n_hit / n_mem.loc[x.index]).mean()),
            "raw_m": float(x.mean()),
            "raw_m_se": float(abs(x.mean() / newey_west_t(x, config.NW_LAGS))),
            "t": t["dev_q5_ew_t"] * side,
            "raw_m_sec": t["dev_q5_ew_sec"] * side / 12,
            "sec_t": t["dev_q5_ew_sec_t"] * side,
            "raw_m_size": t["dev_q5_ew_size"] * side / 12,
            "size_t": t["dev_q5_ew_size_t"] * side,
            **{
                f"raw_m_{lab}": t[f"dev_q5_ew_{lab}"] * side / 12
                for lab in config.SUB_PERIODS
            },
            "lo_vs_ew": t.get("dev_lo_vs_ew", np.nan),
            "hy_vs_ew": t.get("dev_hy_vs_ew", np.nan),
            "hy_vs_ew_t": t.get("dev_hy_vs_ew_t", np.nan),
            "ic": t.get("dev_ic1", np.nan),
            "ic_t": t.get("dev_ic1_t", np.nan),
            "alpha_ref": t["dev_alpha_ref"],
            "alpha_ref_t": t["dev_alpha_ref_t"],
            "corr_market": t["dev_corr_b"],
            **sub_t(x),
        }
    return {
        "signal_summary": pd.DataFrame(rows).T.rename_axis("signal"),
        "signal_quantiles": pd.concat(quant).pivot(
            index="signal", columns="quantile", values=["excess", "t"]
        ),
        "signal_checks": signal_checks(paneled),
        "signal_misc": signal_misc(paneled, specs),
    }


def main(argv: list[str] | None = None) -> None:
    """表を作って :data:`OUT_DIR` に書き出す。

    Args:
        argv (list[str] | None): コマンドラインの引数。

    Examples:
        >>> main(["--part", "factors"])  # doctest: +SKIP
    """
    parts = {
        "factors": factor_tables,
        "signals": signal_tables,
        "counts": count_tables,
        "gics": gics_tables,
        "market": market_tables,
        "cgo": cgo_side_tables,
        "growth": growth_tables,
        **{k: partial(sleeve_tables, k) for k in SLEEVES},
    }
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=sorted(parts))
    args = ap.parse_args(argv)
    use_bax_window()
    warnings.simplefilter("ignore", category=RuntimeWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for part in [args.part] if args.part else list(parts):
        for name, t in parts[part]().items():
            t.to_csv(OUT_DIR / f"{name}.csv")
            print(f"== {name} {t.shape}")


if __name__ == "__main__":
    main()
