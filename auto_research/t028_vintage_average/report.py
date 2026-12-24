"""t028 の判定と報告の部品（データを読まない関数だけ。単体テストで確かめる）。

- :func:`pooled_decision`: 6 つの学習スコアの差を平均した月次系列 D による採否（族 (b)）。
- :func:`early_stop`: 差の平均が負のスコアが 2 つになったら打ち切る。
- :func:`turnover_by_month`・:func:`mechanism_check`: 暦月ごとの回転率と、仕組みの確認（判定に使わない）。
- :func:`rank_autocorr`・:func:`top_overlap`・:func:`by_group`: スコアの月から月への入れ替わり。

Examples:
    >>> from auto_research.t028_vintage_average.report import early_stop
    >>> early_stop({"a": -0.1, "b": 0.2})
    False
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config

#: 月のまとまり（1 月 = 12 月からの入れ替え、4・7・10 月 = 四半期の境目、そのほか）
MONTH_GROUPS: dict[str, tuple[int, ...]] = {
    "jan": (1,),
    "apr_jul_oct": (4, 7, 10),
    "other": (2, 3, 5, 6, 8, 9, 11, 12),
}
#: 四半期の学び直しで世代が入れ替わる月
SWITCH_MONTHS: tuple[int, ...] = (1, 4, 7, 10)
#: 仕組みの確認: 1 月の回転率の下がり方の下限
JAN_DROP_MIN: float = 0.30
#: 採用の条件（族 (b)）
N_SPECS: int = 6
MIN_POSITIVE: int = 5
MIN_T: float = 1.0
MIN_WINS: int = 2
MAX_NEGATIVE: int = 2


def dev_slice(
    x: pd.Series | pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
) -> pd.Series | pd.DataFrame:
    """開発期間（スコア月 ``start``〜``end``）を切り出す。

    Args:
        x (pd.Series | pd.DataFrame): 月末インデックスの系列。
        start (pd.Timestamp): 最初の月。
        end (pd.Timestamp): 最後の月。

    Returns:
        pd.Series | pd.DataFrame: 切り出した系列。

    Examples:
        >>> s = pd.Series([1, 2], index=pd.to_datetime(["2008-12-31", "2009-01-31"]))
        >>> dev_slice(s).tolist()
        [2]
    """
    return x.loc[(x.index >= start) & (x.index <= end)]


def early_stop(mean_diffs: dict[str, float], max_negative: int = MAX_NEGATIVE) -> bool:
    """差の平均が負のスコアが ``max_negative`` 個以上あるか（あれば 6 つのうち 5 つ以上の正は無理）。

    Args:
        mean_diffs (dict[str, float]): スコア → 差の平均（%/年）。
        max_negative (int): 打ち切る負の数。

    Returns:
        bool: 打ち切るなら True。

    Examples:
        >>> early_stop({"t014": -0.2, "t021": -0.1})
        True
    """
    return sum(v < 0 for v in mean_diffs.values()) >= max_negative


def sub_means(d: pd.Series) -> dict[str, float]:
    """月次の差のサブ期間ごとの平均（%/年）。

    Args:
        d (pd.Series): 月末 → 差（小数）。

    Returns:
        dict[str, float]: サブ期間の名前（``2009_13`` など）→ 平均 × 1200。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2021-12-31", freq="M")
        >>> sub_means(pd.Series(0.001, index=idx))["2014_17"]
        1.2
    """
    return {
        label: float(d.loc[pd.Timestamp(a) : pd.Timestamp(b)].mean() * 1200)
        for label, (a, b) in config.SUB_PERIODS.items()
    }


def pooled_decision(
    diffs: dict[str, pd.Series],
    liq_diffs: dict[str, float],
    n_specs: int = N_SPECS,
) -> dict[str, object]:
    """6 つのスコアの差を平均した D で採否を決める（族 (b) の 5 条件）。

    条件: (1) D の平均 > 0、(2) D の Newey–West t（ラグ 6）≥ 1、(3) 3 つのサブ期間のうち 2 つ以上で D > 0、
    (4) 6 つのうち 5 つ以上で差の平均 > 0、(5) 期末に全部売った場合の税を引いた差の平均 ≥ 0。
    スコアがそろっていない（早期の打ち切り）ときは (4)・(5) を満たさず、不採用。

    Args:
        diffs (dict[str, pd.Series]): スコア → 開発期間の月次の差（t028 − 保存済みの本命、小数）。
        liq_diffs (dict[str, float]): スコア → 清算後の税後超過の差（%/年）。
        n_specs (int): そろうべきスコアの数。

    Returns:
        dict[str, object]: ``mean``・``t``・``sub``（サブ期間ごとの D）・``wins``・``per_spec``・
        ``n_positive``・``n_negative``・``liq``・``complete``・条件ごとの ``c1``〜``c5`` と ``adopted``。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2021-12-31", freq="M")
        >>> rng = np.random.default_rng(0)
        >>> d = {k: pd.Series(0.002 + rng.normal(0, 0.001, len(idx)), index=idx) for k in "abcdef"}
        >>> pooled_decision(d, {k: 0.1 for k in d})["adopted"]
        True
    """
    D = pd.DataFrame(diffs).mean(axis=1).dropna()
    mean = float(D.mean() * 1200) if len(D) else np.nan
    t = float(newey_west_t(D, config.NW_LAGS)) if len(D) else np.nan
    sub = sub_means(D)
    wins = int(sum(v > 0 for v in sub.values()))
    per_spec = {k: float(d.mean() * 1200) for k, d in diffs.items()}
    n_pos = int(sum(v > 0 for v in per_spec.values()))
    n_neg = int(sum(v < 0 for v in per_spec.values()))
    complete = len(diffs) == n_specs and len(liq_diffs) == n_specs
    liq = float(np.mean(list(liq_diffs.values()))) if liq_diffs else np.nan
    crit = {
        "c1": bool(mean > 0),
        "c2": bool(t >= MIN_T),
        "c3": bool(wins >= MIN_WINS),
        "c4": bool(complete and n_pos >= MIN_POSITIVE),
        "c5": bool(complete and liq >= 0),
    }
    return {
        "mean": mean,
        "t": t,
        "sub": sub,
        "wins": wins,
        "per_spec": per_spec,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "liq": liq,
        "complete": complete,
        **crit,
        "adopted": bool(complete and all(crit.values())),
    }


def turnover_by_month(
    monthly: pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
) -> pd.Series:
    """暦月ごとの平均回転率（片道、1 か月あたり）と、月のまとまりの平均・年率。

    Args:
        monthly (pd.DataFrame): 評価の月次系列（``turnover`` 列）。
        start (pd.Timestamp): 最初のスコア月。
        end (pd.Timestamp): 最後のスコア月。

    Returns:
        pd.Series: ``m01``〜``m12``、``jan``・``apr_jul_oct``・``other``（月あたり）、``annual``（年率）。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2009-12-31", freq="M")
        >>> s = turnover_by_month(pd.DataFrame({"turnover": [0.2] + [0.05] * 11}, index=idx))
        >>> round(s["jan"], 2), round(s["annual"], 2)
        (0.2, 0.75)
    """
    t = monthly["turnover"]
    t = t.loc[(t.index >= start) & (t.index <= end)].dropna()
    out = {f"m{k:02d}": float(t[t.index.month == k].mean()) for k in range(1, 13)}
    for g, ms in MONTH_GROUPS.items():
        out[g] = float(t[t.index.month.isin(ms)].mean())
    out["annual"] = float(t.mean() * 12)
    return pd.Series(out)


def mechanism_check(base: pd.Series, new: pd.Series) -> dict[str, float | bool]:
    """仕組みの確認（判定には使わない）: 1 月の回転率が 30% 以上下がり、4・7・10 月が減少を吸収しない。

    「吸収しない」は、1・4・7・10 月（世代が入れ替わる月）の月ごとの平均回転率の合計が下がること。

    Args:
        base (pd.Series): 比べる相手の :func:`turnover_by_month`。
        new (pd.Series): t028 の :func:`turnover_by_month`。

    Returns:
        dict[str, float | bool]: 1 月の回転率（前・後）、下がった割合、4・7・10 月の増加の合計、
        4 か月の合計の変化、各条件と ``ok``。

    Examples:
        >>> b = pd.Series({f"m{k:02d}": 0.05 for k in range(1, 13)})
        >>> b["m01"] = 0.2
        >>> n = b.copy()
        >>> n["m01"], n["m04"] = 0.1, 0.07
        >>> mechanism_check(b, n)["ok"]
        True
    """
    jan_drop = 1.0 - float(new["m01"]) / float(base["m01"])
    d_ajo = float(sum(new[f"m{k:02d}"] - base[f"m{k:02d}"] for k in (4, 7, 10)))
    d_switch = float(sum(new[f"m{k:02d}"] - base[f"m{k:02d}"] for k in SWITCH_MONTHS))
    jan_ok = jan_drop >= JAN_DROP_MIN
    not_absorbed = d_switch < 0
    return {
        "jan_base": float(base["m01"]),
        "jan_new": float(new["m01"]),
        "jan_drop": jan_drop,
        "jan_ok": bool(jan_ok),
        "delta_apr_jul_oct_sum": d_ajo,
        "delta_switch_sum": d_switch,
        "not_absorbed": bool(not_absorbed),
        "ok": bool(jan_ok and not_absorbed),
    }


def _prev_month(m: pd.Timestamp) -> pd.Timestamp:
    """前月の月末。"""
    return m - pd.offsets.MonthEnd(1)


def rank_autocorr(
    score: pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
    min_names: int = 20,
) -> pd.Series:
    """月 ``m`` ごとに、前月と当月のスコアの順位相関（スピアマン。両月にスコアのある銘柄）を返す。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（ユニバースの外は NaN）。
        start (pd.Timestamp): 最初の月 ``m``。
        end (pd.Timestamp): 最後の月 ``m``。
        min_names (int): 必要な銘柄数。

    Returns:
        pd.Series: 月 ``m`` → 順位相関。

    Examples:
        >>> idx = pd.to_datetime(["2008-12-31", "2009-01-31"])
        >>> s = pd.DataFrame(np.tile(np.arange(30.0), (2, 1)), index=idx)
        >>> rank_autocorr(s, min_names=5).round(3).tolist()
        [1.0]
    """
    out = {}
    for m in score.index[(score.index >= start) & (score.index <= end)]:
        p = _prev_month(m)
        if p not in score.index:
            continue
        a, b = score.loc[p], score.loc[m]
        ok = a.notna() & b.notna()
        if ok.sum() < min_names:
            continue
        out[m] = float(a[ok].rank().corr(b[ok].rank()))
    return pd.Series(out, dtype=float)


def top_overlap(
    score: pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
    top: float = 0.9,
) -> pd.Series:
    """月 ``m`` ごとに、前月の上位（パーセンタイル ``top`` 以上）のうち当月も上位に残る割合を返す。

    パーセンタイルは各月のスコアのある銘柄の中の ``(順位 − 0.5) / N``（``cs_pct`` と同じ形）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（ユニバースの外は NaN）。
        start (pd.Timestamp): 最初の月 ``m``。
        end (pd.Timestamp): 最後の月 ``m``。
        top (float): 上位の閾値。

    Returns:
        pd.Series: 月 ``m`` → 残る割合。

    Examples:
        >>> idx = pd.to_datetime(["2008-12-31", "2009-01-31"])
        >>> s = pd.DataFrame(np.tile(np.arange(30.0), (2, 1)), index=idx)
        >>> top_overlap(s).tolist()
        [1.0]
    """
    r = score.rank(axis=1, method="average")
    n = score.notna().sum(axis=1)
    pct = r.sub(0.5).div(n, axis=0)
    out = {}
    for m in score.index[(score.index >= start) & (score.index <= end)]:
        p = _prev_month(m)
        if p not in score.index:
            continue
        prev_top = pct.loc[p][pct.loc[p] >= top].index
        if len(prev_top) == 0:
            continue
        now_top = pct.loc[m][pct.loc[m] >= top].index
        out[m] = float(len(prev_top.intersection(now_top)) / len(prev_top))
    return pd.Series(out, dtype=float)


def by_group(x: pd.Series) -> pd.Series:
    """月次の値を、月のまとまり（1 月、4・7・10 月、そのほか）と全体で平均する。

    Args:
        x (pd.Series): 月末 → 値。

    Returns:
        pd.Series: ``jan``・``apr_jul_oct``・``other``・``all`` → 平均。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2009-12-31", freq="M")
        >>> by_group(pd.Series(range(12), index=idx, dtype=float))["jan"]
        0.0
    """
    out = {g: float(x[x.index.month.isin(ms)].mean()) for g, ms in MONTH_GROUPS.items()}
    out["all"] = float(x.mean())
    return pd.Series(out)
