"""第 7 ラウンドの新しい観点のシグナル（月末 × 銘柄、ユニバース外は NaN）。

t014 の特徴量（core 123 本、日次データ由来 26 本、保有者構成、予想改訂、ESG、株の年齢分布、Healthy
Compounder）にも、第 3 ラウンドの追加（日中 / 夜間、CGO、異常回転、セグメント、決算説明会、口コミ、
マクロ感応度、alt）にも無い観点だけを作る。どれも月次リターン・時価総額・業種・ベンチマークの構成だけから
作れる（スコア月 ``t`` の値は月 ``t`` の末までに分かるものだけを使う）。

- :func:`seasonality`: 同じ暦月の過去リターン（Heston & Sadka 2008）と、それ以外の月の過去リターン
  （Keloharju, Linnainmaa & Nyberg 2016 の「他の月」は逆向き）。
- :func:`industry_momentum`: 業種（GICS 産業グループ）の時価総額加重リターン（Moskowitz & Grinblatt 1999）。
  1 か月と 12−1 か月。銘柄の順位とは別に「どの業種か」を測る。
- :func:`inclusion`: MSCI India（スタンダード）への採用・除外の近さ。ユニバース（IMI）のうち非採用銘柄は、
  浮動株時価総額が採用銘柄の小さい方に比べてどれだけ大きいか（受動資金の流入の先回り）。
- :func:`connected_momentum`: 過去 36 か月のリターンの相関が高い 10 銘柄（業種を問わない）の直近リターン
  （経済的なつながりを通じた情報の遅れ。Cohen & Frazzini 2008 の考え方を、取引関係のデータの代わりに
  リターンの相関で近似）。

Examples:
    >>> from auto_research.common import angles
    >>> sorted(angles.all_signals())  # doctest: +SKIP
    ['cm_1m', 'cm_12_1', 'im_12_1', 'im_1m', 'incl_gap', 'incl_nonmember', 'seas_other', 'seas_same']
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, data
from .signals import gics


def _monthly_returns() -> pd.DataFrame:
    """月次リターン（行 ``t`` は月 ``t`` のリターン）をスコア月の範囲に切ったもの。

    Returns:
        pd.DataFrame: 月末 × 銘柄。最終スコア月まで（それより先は使わない）。

    Examples:
        >>> _monthly_returns().index.max() <= data.score_months().max()  # doctest: +SKIP
        True
    """
    r = data.returns()
    return r.loc[: data.score_months().max()]


def seasonality(max_years: int = 5, min_obs: int = 3) -> dict[str, pd.DataFrame]:
    """同じ暦月の過去リターンの平均と、それ以外の月の平均を作る。

    スコア月 ``t`` は月 ``t + 1`` を当てる。同じ暦月は月 ``t + 1 − 12k``（= 行 ``t − 12k + 1``）、
    ``k = 1..max_years``。各月の横断面の平均を引いてから平均する（市場全体の季節性を除く）。

    Args:
        max_years (int): 遡る年数。
        min_obs (int): 平均に要る最小の観測数。

    Returns:
        dict[str, pd.DataFrame]: ``seas_same``（同じ暦月）、``seas_other``（行 ``t − 59``〜``t`` のうち
        同じ暦月以外の月の平均）。

    Examples:
        >>> s = seasonality()  # doctest: +SKIP
        >>> s["seas_same"].shape == s["seas_other"].shape  # doctest: +SKIP
        True
    """
    r = _monthly_returns()
    x = r.sub(r.mean(axis=1), axis=0)
    same = [x.shift(12 * k - 1) for k in range(1, max_years + 1)]
    stack = np.stack([s.to_numpy() for s in same])
    n = np.sum(~np.isnan(stack), axis=0)
    with np.errstate(invalid="ignore"):
        m_same = np.where(n >= min_obs, np.nanmean(stack, axis=0), np.nan)
    lags = [lag for lag in range(12 * max_years) if (lag + 1) % 12 != 0]
    tot = sum(x.shift(lag).fillna(0) for lag in lags)
    cnt = sum(x.shift(lag).notna().astype(int) for lag in lags)
    other = (tot / cnt).where(cnt >= 24)
    return {
        "seas_same": data.mask_universe(
            pd.DataFrame(m_same, index=r.index, columns=r.columns)
        ),
        "seas_other": data.mask_universe(other),
    }


def industry_momentum(level: int = 4, min_n: int = 3) -> dict[str, pd.DataFrame]:
    """業種（GICS の上 ``level`` 桁）の浮動株時価総額加重リターンを銘柄に割り当てる。

    重みは月初（前の月末）の時価総額。業種の銘柄が ``min_n`` 未満の月は、上 2 桁（セクター）に上げる。

    Args:
        level (int): GICS の桁数（4 = 産業グループ）。
        min_n (int): 業種の最小の銘柄数。

    Returns:
        dict[str, pd.DataFrame]: ``im_1m``（当月の業種リターン）、``im_12_1``（月 ``t − 11``〜``t − 1`` の
        業種リターンの積）。

    Examples:
        >>> im = industry_momentum()  # doctest: +SKIP
        >>> sorted(im)  # doctest: +SKIP
        ['im_12_1', 'im_1m']
    """
    r = _monthly_returns()
    mem = data.members().reindex(index=r.index, columns=r.columns).fillna(False)
    cap = data.monthly("cap").reindex(index=r.index, columns=r.columns).shift(1)
    code = gics().reindex(index=r.index, columns=r.columns).ffill(limit=3)
    grp = (code // 10 ** (8 - level)).where(mem)
    sec = (code // 1_000_000).where(mem)
    im_1m = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    series: dict[pd.Timestamp, pd.Series] = {}
    keys: dict[pd.Timestamp, pd.Series] = {}
    for t in r.index:
        ok = grp.loc[t].notna() & r.loc[t].notna() & cap.loc[t].gt(0)
        if ok.sum() < 20:
            continue
        g, s_, rr, w = grp.loc[t][ok], sec.loc[t][ok], r.loc[t][ok], cap.loc[t][ok]
        size = g.groupby(g).transform("size")
        key = g.where(size >= min_n, s_ * 10_000 + 99)
        wr = (rr * w).groupby(key).sum() / w.groupby(key).sum()
        im_1m.loc[t, key.index] = key.map(wr).to_numpy()
        series[t] = wr
        # 当月の業種の割り当て（構成銘柄すべて。リターンが無い銘柄も業種の値は付ける）
        ga = grp.loc[t].dropna()
        sa = g.groupby(g).size()
        keys[t] = ga.where(
            ga.map(sa).fillna(0) >= min_n, sec.loc[t][ga.index] * 10_000 + 99
        )
    gr = pd.DataFrame(series).T.sort_index()  # 月 × 業種コード
    g12 = np.expm1(
        np.log1p(gr.clip(lower=-0.95)).shift(1).rolling(11, min_periods=9).sum()
    )
    im_12_1 = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    for t, key in keys.items():
        im_12_1.loc[t, key.index] = key.map(g12.loc[t]).to_numpy()
    return {"im_1m": data.mask_universe(im_1m), "im_12_1": data.mask_universe(im_12_1)}


def inclusion() -> dict[str, pd.DataFrame]:
    """MSCI India（スタンダード）への採用・除外の近さ。

    各月、採用銘柄の浮動株時価総額の 5 パーセンタイル ``c`` を境目とみなし、``log(cap / c)`` を作る。

    Args:
        なし。

    Returns:
        dict[str, pd.DataFrame]: ``incl_gap``（全銘柄の ``log(cap / c)``。採用銘柄は除外の遠さ、非採用銘柄は
        採用の近さ）、``incl_nonmember``（非採用銘柄だけの ``log(cap / c)``、採用銘柄は NaN）。

    Examples:
        >>> sorted(inclusion())  # doctest: +SKIP
        ['incl_gap', 'incl_nonmember']
    """
    months = data.score_months(config.BUILD_START - pd.offsets.MonthEnd(12))
    bm = data.benchmark().reindex(index=months)
    cap = data.monthly("cap").reindex(index=months)
    mem = data.members().reindex(index=months, columns=cap.columns).fillna(False)
    is_bm = bm.reindex(columns=cap.columns).notna() & bm.reindex(
        columns=cap.columns
    ).gt(0)
    c = cap.where(is_bm).quantile(0.05, axis=1)
    gap = np.log(cap.where(cap > 0).div(c, axis=0)).where(mem)
    return {
        "incl_gap": data.mask_universe(gap),
        "incl_nonmember": data.mask_universe(gap.where(~is_bm)),
    }


def connected_momentum(
    window: int = 36, k: int = 10, min_obs: int = 24
) -> dict[str, pd.DataFrame]:
    """リターンの相関が高い ``k`` 銘柄の直近リターン（自分は含めない）。

    相関はスコア月 ``t`` までの ``window`` か月の月次リターン（横断面の平均を引く）。相手はその月の
    ユニバース構成銘柄から選ぶ。業種は問わない（同業だけなら業種モメンタムに近くなる）。

    Args:
        window (int): 相関を測る月数。
        k (int): 相手の銘柄数。
        min_obs (int): 相関に要る最小の観測数（足りない銘柄は NaN）。

    Returns:
        dict[str, pd.DataFrame]: ``cm_1m``（相手の当月リターンの平均）、``cm_12_1``（相手の 12−1 か月
        リターンの平均）。

    Examples:
        >>> sorted(connected_momentum())  # doctest: +SKIP
        ['cm_12_1', 'cm_1m']
    """
    r = _monthly_returns()
    x = r.sub(r.mean(axis=1), axis=0)
    mem = data.members().reindex(index=r.index, columns=r.columns).fillna(False)
    mom = np.expm1(
        np.log1p(r.clip(lower=-0.95)).shift(1).rolling(11, min_periods=9).sum()
    )
    out1 = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    out12 = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    months = data.score_months(config.BUILD_START - pd.offsets.MonthEnd(12))
    for t in months:
        if t not in r.index:
            continue
        pos = r.index.get_loc(t)
        if pos < window:
            continue
        names = mem.columns[mem.loc[t].to_numpy()]
        w = x.iloc[pos - window + 1 : pos + 1][names]
        ok = w.notna().sum() >= min_obs
        w = w.loc[:, ok]
        if w.shape[1] < k + 5:
            continue
        z = (w - w.mean()) / w.std(ddof=0)
        valid = z.notna().to_numpy().astype(float)
        zz = z.fillna(0).to_numpy()
        num = zz.T @ zz
        cnt = valid.T @ valid
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(cnt >= min_obs, num / cnt, np.nan)
        np.fill_diagonal(corr, np.nan)
        corr = np.nan_to_num(corr, nan=-np.inf)
        top = np.argpartition(-corr, k, axis=1)[:, :k]
        r1 = r.loc[t, w.columns].to_numpy()
        m12 = mom.loc[t, w.columns].to_numpy()
        with np.errstate(invalid="ignore"):
            out1.loc[t, w.columns] = np.nanmean(r1[top], axis=1)
            out12.loc[t, w.columns] = np.nanmean(m12[top], axis=1)
    return {"cm_1m": data.mask_universe(out1), "cm_12_1": data.mask_universe(out12)}


@lru_cache(maxsize=1)
def all_signals() -> dict[str, pd.DataFrame]:
    """このモジュールのシグナルをすべて作る。

    Returns:
        dict[str, pd.DataFrame]: 名前 → 月末 × 銘柄。

    Examples:
        >>> len(all_signals())  # doctest: +SKIP
        8
    """
    return {
        **seasonality(),
        **industry_momentum(),
        **inclusion(),
        **connected_momentum(),
    }
