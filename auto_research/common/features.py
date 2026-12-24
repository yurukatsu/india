"""日次の価格・出来高から月末の特徴量を作る（auto_research の自前の素材）。

すべて月末 ``t`` までのデータだけを使う（``t`` の最終営業日の終値まで）。値はユニバースで絞る前の全 BID。
結果は ``cache/price_features_{最終スコア月}_{コードのハッシュ}.pkl`` にキャッシュする（封印中と解除時で別ファイル、
コードを変えると作り直す）。

| 名前 | 定義 |
| --- | --- |
| ``mom_12_1`` / ``mom_6_1`` | 月末の価格指数で ``P[t−1]/P[t−12] − 1`` / ``P[t−1]/P[t−6] − 1``（直近 1 か月を除く） |
| ``rev_1m`` | 当月のリターン ``P[t]/P[t−1] − 1`` |
| ``mom_36_13`` | ``P[t−12]/P[t−36] − 1``（長期の反転） |
| ``mom_vs`` | ``mom_12_1`` / 12 か月の日次ボラ（ボラで割ったモメンタム） |
| ``pos_months`` | 直近 12 か月のうちリターンが正の月の割合 |
| ``fip`` | 情報の離散性 ``sign(mom_12_1)·(負の日の割合 − 正の日の割合)``（12−1 か月、小さいほど滑らか。Da–Gurun–Warachka 2014） |
| ``hi52`` | ``P[t]`` / 直近 252 営業日の最大値 |
| ``vol_3m`` / ``vol_12m`` | 日次リターンの標準偏差（63 / 252 営業日） |
| ``beta_1y`` | 日次の対 ``cw_imi`` ベータ（252 営業日） |
| ``ivol_3m`` | ``r − β·r_m`` の標準偏差（63 営業日） |
| ``max_1m`` | 直近 21 営業日の最大の日次リターン |
| ``skew_1y`` | 日次リターンの歪度（252 営業日） |
| ``turn_3m`` / ``turn_12m`` | 日次回転率（売買株数 / 発行済株数）の平均 |
| ``abn_turn`` | 直近 21 営業日の平均回転率 / 252 営業日の平均 |
| ``amihud_3m`` | ``log(mean(|r| / 売買代金[十億 INR]))``（63 営業日） |
| ``lvalue_3m`` | ``log(売買代金の中央値)``（63 営業日） |
| ``zero_3m`` | リターン 0 の日の割合（63 営業日） |
| ``uc_12m`` / ``lc_12m`` | 値幅制限に張り付いて上げた / 下げた日の割合（252 営業日、``data/daynight/daily_flags`` のビット 16） |
| ``id_12_1`` / ``on_12_1`` | 日中（寄り→引け）/ 夜間（引け→寄り）の対数リターンの和（12−1 か月） |
| ``resmom`` | GEMLT 固有リターン ``srtn`` の 12−1 か月の和 / 直近 36 か月の標準偏差（構成銘柄の月だけ、9 か月以上） |
| ``lcap`` | ``log(浮動株時価総額)``（USD 百万） |

Examples:
    >>> from auto_research.common.features import price_features
    >>> f = price_features()  # doctest: +SKIP
    >>> sorted(f)[:3]  # doctest: +SKIP
    ['abn_turn', 'amihud_3m', 'beta_1y']
"""

from __future__ import annotations

import hashlib
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data
from .fingerprint import PRICE_INPUTS, fingerprint


def _month_positions(index: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """各月の最終営業日の位置を返す。

    Args:
        index (pd.DatetimeIndex): 営業日。

    Returns:
        tuple[pd.DatetimeIndex, np.ndarray]: 月末の日付と、その月の最終営業日の位置。
    """
    last = data.month_end_last_day(index)
    return pd.DatetimeIndex(last.index), index.get_indexer(last.to_numpy())


def _window(arr: np.ndarray, p: int, n: int) -> np.ndarray:
    """位置 ``p`` を含む直近 ``n`` 行を返す。"""
    return arr[max(0, p - n + 1) : p + 1]


def _enough(x: np.ndarray, frac: float = 0.7) -> np.ndarray:
    """列ごとに有効な値が ``frac`` 以上あるか。"""
    return np.isfinite(x).sum(axis=0) >= frac * x.shape[0]


def _daynight_flags() -> pd.DataFrame:
    """``data/daynight/daily_flags.pkl``（封印つき）を返す。"""
    f = pd.read_pickle(config.DATA_DIR / "daynight" / "daily_flags.pkl")
    return f.loc[f.index <= config.last_score_month()]


def _compute() -> dict[str, pd.DataFrame]:
    """特徴量を計算する（キャッシュ無しの本体）。"""
    ret = data.daily("ret")
    cols = ret.columns
    days = ret.index
    r = ret.to_numpy(dtype=float)
    to = data.daily("turnover").reindex(index=days, columns=cols).to_numpy(dtype=float)
    val = data.daily("value").reindex(index=days, columns=cols).to_numpy(dtype=float)
    rid = data.daily("ret_id").reindex(index=days, columns=cols).to_numpy(dtype=float)
    ron = data.daily("ret_on").reindex(index=days, columns=cols).to_numpy(dtype=float)
    mkt = data.daily("index")["cw_imi"].reindex(days).to_numpy(dtype=float)
    flags = (
        _daynight_flags()
        .reindex(index=days, columns=cols)
        .fillna(0)
        .to_numpy()
        .astype(np.int16)
    )
    limit = (flags & 16) > 0
    valid = np.isfinite(r)
    first = np.where(valid.any(axis=0), valid.argmax(axis=0), r.shape[0])
    price = np.cumprod(1.0 + np.nan_to_num(r), axis=0)
    rows = np.arange(r.shape[0])[:, None]
    price = np.where(rows >= first[None, :], price, np.nan)
    lid = np.log1p(np.where(rid > -1, rid, np.nan))
    lon = np.log1p(np.where(ron > -1, ron, np.nan))

    months, pos = _month_positions(days)
    names = [
        "mom_12_1", "mom_6_1", "rev_1m", "mom_36_13", "mom_vs", "pos_months", "fip", "hi52",
        "vol_3m", "vol_12m", "beta_1y", "ivol_3m", "max_1m", "skew_1y", "turn_3m", "turn_12m",
        "abn_turn", "amihud_3m", "lvalue_3m", "zero_3m", "uc_12m", "lc_12m", "id_12_1", "on_12_1",
    ]  # fmt: skip
    out = {k: np.full((len(pos), r.shape[1]), np.nan) for k in names}
    pm = price[pos]  # 月末の価格指数
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, p in enumerate(pos):
            if k >= 1:
                out["rev_1m"][k] = pm[k] / pm[k - 1] - 1
            if k >= 12:
                lo, hi = pos[k - 12] + 1, pos[k - 1] + 1
                seg = r[lo:hi]
                ok = _enough(seg)
                mom = pm[k - 1] / pm[k - 12] - 1
                out["mom_12_1"][k] = np.where(ok, mom, np.nan)
                npos = (seg > 0).sum(axis=0)
                nneg = (seg < 0).sum(axis=0)
                nval = np.isfinite(seg).sum(axis=0)
                fip = np.sign(mom) * (nneg - npos) / np.maximum(nval, 1)
                out["fip"][k] = np.where(ok, fip, np.nan)
                out["id_12_1"][k] = np.where(ok, np.nansum(lid[lo:hi], axis=0), np.nan)
                out["on_12_1"][k] = np.where(ok, np.nansum(lon[lo:hi], axis=0), np.nan)
                mret = pm[k - 11 : k + 1] / pm[k - 12 : k] - 1
                out["pos_months"][k] = np.where(
                    np.isfinite(mret).sum(axis=0) >= 9,
                    (mret > 0).sum(axis=0) / np.isfinite(mret).sum(axis=0),
                    np.nan,
                )
            if k >= 6:
                out["mom_6_1"][k] = pm[k - 1] / pm[k - 6] - 1
            if k >= 36:
                out["mom_36_13"][k] = pm[k - 12] / pm[k - 36] - 1
            w252 = _window(r, p, 252)
            w63 = _window(r, p, 63)
            w21 = _window(r, p, 21)
            ok252, ok63 = _enough(w252), _enough(w63)
            out["vol_12m"][k] = np.where(ok252, np.nanstd(w252, axis=0, ddof=1), np.nan)
            out["vol_3m"][k] = np.where(ok63, np.nanstd(w63, axis=0, ddof=1), np.nan)
            out["max_1m"][k] = np.where(_enough(w21), np.nanmax(w21, axis=0), np.nan)
            pw = _window(price, p, 252)
            out["hi52"][k] = np.where(ok252, price[p] / np.nanmax(pw, axis=0), np.nan)
            m252 = _window(mkt, p, 252)[:, None]
            both = np.isfinite(w252) & np.isfinite(m252)
            xm = np.where(both, m252, np.nan)
            xr = np.where(both, w252, np.nan)
            cov = np.nanmean(
                (xr - np.nanmean(xr, axis=0)) * (xm - np.nanmean(xm, axis=0)), axis=0
            )
            var = np.nanvar(xm, axis=0)
            beta = np.where(ok252 & (var > 0), cov / var, np.nan)
            out["beta_1y"][k] = beta
            m63 = _window(mkt, p, 63)[:, None]
            resid = w63 - np.nan_to_num(beta)[None, :] * m63
            out["ivol_3m"][k] = np.where(
                ok63 & np.isfinite(beta), np.nanstd(resid, axis=0, ddof=1), np.nan
            )
            mu = np.nanmean(w252, axis=0)
            sd = np.nanstd(w252, axis=0)
            out["skew_1y"][k] = np.where(
                ok252 & (sd > 0), np.nanmean((w252 - mu) ** 3, axis=0) / sd**3, np.nan
            )
            t252, t63, t21 = _window(to, p, 252), _window(to, p, 63), _window(to, p, 21)
            out["turn_12m"][k] = np.where(
                _enough(t252), np.nanmean(t252, axis=0), np.nan
            )
            out["turn_3m"][k] = np.where(_enough(t63), np.nanmean(t63, axis=0), np.nan)
            out["abn_turn"][k] = np.where(
                _enough(t252) & _enough(t21),
                np.nanmean(t21, axis=0) / np.nanmean(t252, axis=0),
                np.nan,
            )
            v63 = _window(val, p, 63)
            illiq = np.abs(w63) / np.where(v63 > 0, v63 / 1e9, np.nan)
            out["amihud_3m"][k] = np.where(
                _enough(illiq, 0.5), np.log(np.nanmean(illiq, axis=0)), np.nan
            )
            out["lvalue_3m"][k] = np.where(
                _enough(v63),
                np.log(np.nanmedian(np.where(v63 > 0, v63, np.nan), axis=0)),
                np.nan,
            )
            out["zero_3m"][k] = np.where(
                ok63, (w63 == 0).sum(axis=0) / np.isfinite(w63).sum(axis=0), np.nan
            )
            l252 = _window(limit, p, 252)
            nv = np.isfinite(w252).sum(axis=0)
            out["uc_12m"][k] = np.where(
                ok252, (l252 & (w252 > 0)).sum(axis=0) / np.maximum(nv, 1), np.nan
            )
            out["lc_12m"][k] = np.where(
                ok252, (l252 & (w252 < 0)).sum(axis=0) / np.maximum(nv, 1), np.nan
            )
    out["mom_vs"] = out["mom_12_1"] / (out["vol_12m"] * np.sqrt(252))
    res = {k: pd.DataFrame(v, index=months, columns=cols) for k, v in out.items()}
    res["resmom"] = _resmom()
    cap = data.monthly("cap")
    res["lcap"] = np.log(cap.where(cap > 0))
    return res


def _code_hash() -> str:
    """キャッシュの名前に付ける、特徴量の計算に関わるコードと元データのハッシュ（8 桁）。

    このモジュールと ``common/data.py``（リターンの補正など）のどちらかを変えるとキャッシュを作り直す。
    以前はこれが無く、リターンの補正の前に作ったキャッシュが残って ``resmom`` が古いままになっていた。
    第 10 ラウンドから、元データの指紋（:mod:`.fingerprint`）も入れる。

    Returns:
        str: MD5 の先頭 8 桁。

    Examples:
        >>> len(_code_hash())
        8
    """
    src = Path(__file__).read_bytes() + Path(data.__file__).read_bytes()
    src += fingerprint(PRICE_INPUTS).encode()
    return hashlib.md5(src).hexdigest()[:8]


def _resmom() -> pd.DataFrame:
    """GEMLT 固有リターンの 12−1 か月の和を直近 36 か月の標準偏差で割る。"""
    s = data.returns("srtn")
    s = s.loc[s.index <= config.last_score_month()]
    cum = s.shift(1).rolling(11, min_periods=9).sum()
    sd = s.shift(1).rolling(36, min_periods=12).std()
    return cum / sd


@lru_cache(maxsize=1)
def price_features() -> dict[str, pd.DataFrame]:
    """日次データ由来の特徴量（月末 × 全 BID）を返す（ディスクにキャッシュ）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → 月末 × BID のパネル（定義はモジュールの docstring）。

    Examples:
        >>> f = price_features()  # doctest: +SKIP
        >>> f["mom_12_1"].index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    path = (
        config.CACHE_DIR
        / f"price_features_{config.last_score_month():%Y%m}_{_code_hash()}.pkl"
    )
    if path.exists():
        res = pd.read_pickle(path)
    else:
        res = _compute()
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(res, path)
    return {k: v.loc[v.index <= config.last_score_month()] for k, v in res.items()}


def sector() -> pd.DataFrame:
    """GICS セクター（2 桁）を返す。

    Returns:
        pd.DataFrame: 月末 × BID。

    Examples:
        >>> sector().stack().isin([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]).all()  # doctest: +SKIP
        True
    """
    return data.monthly("sector")


def size_bucket() -> pd.DataFrame:
    """サイズ区分（1 大型 / 2 中型 / 3 小型）を返す。

    Returns:
        pd.DataFrame: 月末 × BID。

    Examples:
        >>> size_bucket().stack().isin([1, 2, 3]).all()  # doctest: +SKIP
        True
    """
    return data.monthly("size")
