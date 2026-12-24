"""s15: 歪みの大きい局面（構造のシグナルの大きさが市場の状態で変わるか。第 3 ラウンド）。

計画（[PLAN_round3.md](../PLAN_round3.md) の s15）。スコア月 ``t`` の月末に分かる市場の状態を作り、翌月の
Q5 − EW（スコア月 ``t`` の行）をその標準化した値に回帰する。

| 状態 | 定義 | 仮説（向き） |
| --- | --- | --- |
| ``froth_to`` | 構成銘柄の 63 営業日の平均売買回転率の中央値 ÷ その 36 か月平均（t を含む） | + |
| ``froth_small`` | 規模の下位 1/3 の等ウェイト − 上位 1/3 の等ウェイトの 6 か月（t−5〜t）リターン（月 t の構成で） | + |
| ``froth_circuit`` | 先月（月 t）に値幅制限に張り付いた構成銘柄の割合（``ev:uc_hit`` か ``ev:lc_hit``） | + |
| ``fpi_em`` | MSCI EM の月 t の対数リターン（:func:`sig_flow.factor_changes`） | − |

標準化は拡張窓（t までの値、最低 :data:`MIN_HISTORY` か月）の平均と標準偏差で行う（先読みなし）。

Examples:
    >>> from auto_research_india.common import state as st
    >>> z = st.standardize(st.states())  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import config, data

from . import standalone as sa

#: 標準化に要る過去の月数
MIN_HISTORY: int = 36
#: 状態 → 仮説の向き
STATES: dict[str, int] = {
    "froth_to": 1,
    "froth_small": 1,
    "froth_circuit": 1,
    "fpi_em": -1,
}


def standardize(x: pd.DataFrame, min_history: int = MIN_HISTORY) -> pd.DataFrame:
    """拡張窓の平均と標準偏差で標準化する（行 t は t までの値だけを使う）。

    Args:
        x (pd.DataFrame): 月末 × 状態。
        min_history (int): 必要な過去の月数（未満は NaN）。

    Returns:
        pd.DataFrame: 同じ形。

    Examples:
        >>> x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        >>> standardize(x, min_history=3)["a"].round(3).tolist()
        [nan, nan, 1.0, 1.162]
    """
    m = x.expanding(min_periods=min_history).mean()
    s = x.expanding(min_periods=min_history).std()
    return (x - m) / s


def _froth_to(mem: pd.DataFrame) -> pd.Series:
    """構成銘柄の 63 営業日の平均売買回転率の中央値 ÷ その 36 か月平均。"""
    to = data.daily("turnover")
    avg = to.rolling(63, min_periods=40).mean()
    me = avg.groupby(avg.index.to_period("M")).tail(1)
    me.index = me.index.to_period("M").to_timestamp(how="end").normalize()
    me = me.reindex(index=mem.index, columns=mem.columns).where(mem)
    med = me.median(axis=1)
    return med / med.rolling(36, min_periods=24).mean()


def _froth_small(mem: pd.DataFrame) -> pd.Series:
    """規模の下位 1/3 − 上位 1/3 の、月 t の構成での 6 か月リターン（等ウェイト）。"""
    size = sa.size_groups().reindex(index=mem.index, columns=mem.columns)
    r = data.returns("rtn")
    r = r.loc[r.index <= config.last_score_month()]
    cum = np.log1p(r.clip(lower=-0.99)).rolling(6, min_periods=6).sum()
    cum = cum.reindex(index=mem.index, columns=mem.columns)
    small = cum.where(size == 1).mean(axis=1)
    large = cum.where(size == 3).mean(axis=1)
    return small - large


def _froth_circuit(mem: pd.DataFrame) -> pd.Series:
    """月 t に値幅制限に張り付いた構成銘柄の割合。"""
    from .sig_events import event_panels

    p = event_panels()
    hit = p["ev:uc_hit"].reindex_like(mem).fillna(False).astype(bool) | p[
        "ev:lc_hit"
    ].reindex_like(mem).fillna(False).astype(bool)
    return (hit & mem).sum(axis=1) / mem.sum(axis=1)


@lru_cache(maxsize=1)
def states() -> pd.DataFrame:
    """スコア月 × 状態（標準化する前の値）。

    Returns:
        pd.DataFrame: 列は :data:`STATES` の順。
    """
    from .sig_flow import factor_changes

    mem = data.members().reindex(data.score_months()).fillna(False).astype(bool)
    out = pd.DataFrame(
        {
            "froth_to": _froth_to(mem),
            "froth_small": _froth_small(mem),
            "froth_circuit": _froth_circuit(mem),
            "fpi_em": factor_changes()["em1"].reindex(mem.index),
        }
    )
    return out[list(STATES)]


def state_regression(
    y: pd.Series, z: pd.Series, a: pd.Timestamp, b: pd.Timestamp
) -> dict[str, float]:
    """翌月の Q5 − EW（行 t）を、状態の標準化値（行 t）に回帰する。

    Args:
        y (pd.Series): スコア月 → Q5 − EW（月次、小数）。
        z (pd.Series): スコア月 → 状態の標準化値。
        a (pd.Timestamp): 最初のスコア月。
        b (pd.Timestamp): 最後のスコア月。

    Returns:
        dict[str, float]: ``n``、``slope``（%/年 / 1 SD）、``slope_t``（NW、ラグ 6）、``hi``・``lo``（状態が
        中央値より上・以下の月の平均、%/年）、``hi_lo_t``（差の t、Welch）。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=60, freq="M")
        >>> z = pd.Series(np.tile([1.0, -1.0], 30), index=idx)
        >>> r = state_regression(z * 0.01, z, idx[0], idx[-1])
        >>> round(r["slope"], 2)
        12.0
    """
    d = pd.DataFrame({"y": y, "z": z}).loc[a:b].dropna()
    out: dict[str, float] = {"n": float(len(d))}
    if len(d) < 24:
        return out
    zc = d["z"] - d["z"].mean()
    beta = float((zc * d["y"]).sum() / (zc**2).sum())
    # 傾きの NW t: 影響関数 (z − z̄)(y − α − βz) / Σ(z − z̄)² の和の t
    resid = d["y"] - d["y"].mean() - beta * zc
    infl = zc * resid / (zc**2).mean()
    out["slope"] = beta * 1200
    se_b = _nw_se(infl)
    out["slope_t"] = float(beta / se_b) if se_b > 0 else np.nan
    med = d["z"].median()
    hi, lo = d.loc[d["z"] > med, "y"], d.loc[d["z"] <= med, "y"]
    out["hi"] = float(hi.mean() * 1200)
    out["lo"] = float(lo.mean() * 1200)
    se = np.sqrt(hi.var() / len(hi) + lo.var() / len(lo))
    out["hi_lo_t"] = float((hi.mean() - lo.mean()) / se) if se > 0 else np.nan
    return out


def _nw_se(infl: pd.Series, lags: int = config.NW_LAGS) -> float:
    """影響関数の平均の Newey–West 標準誤差。"""
    x = infl.to_numpy(dtype=float) - infl.mean()
    n = len(x)
    s = float((x * x).sum() / n)
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1)
        s += 2.0 * w * float((x[k:] * x[:-k]).sum() / n)
    return float(np.sqrt(s / n))
