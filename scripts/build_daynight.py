r"""日中（intraday）と夜間（overnight）に分けたモメンタム / リバーサルのシグナルを ``input`` の alpha 形式で生成する。

Barardehi, Bogousslavsky & Muravyev (2026, RFS 39(10)) "What Drives Momentum and Reversal? Evidence from Day
and Night Signals" の再現用。日次リターンを日中と夜間に分け、形成期間で複利したものをシグナルにする。
インドの 12-2 では日中 1.72%/月（t 3.41）、夜間 0.32%/月（t 0.75）と報告されている。

日次の分解（銘柄 :math:`i`、営業日 :math:`d`。価格は ``data/price`` の調整済み始値・終値で、クリップしない）:

.. math::

    \ell^{r}_{d} = \log(C_d / C_{d^-}),\quad \ell^{id}_{d} = \log(C_d / O_d),\quad
    \ell^{on}_{d} = \ell^{r}_{d} - \ell^{id}_{d}\ (= \log(O_d / C_{d^-}))

:math:`C_{d^-}` は直前に値が付いた日の終値（``MAX_GAP_DAYS`` 営業日までの欠損を飛ばす）。論文と同じく夜間は
:math:`(1+r)/(1+id)-1` で定義するので、同じ日について :math:`\ell^r = \ell^{id} + \ell^{on}` が厳密に成り立つ。
始値・終値・前日終値のどれかが無い日（売買停止・始値欠損・``MAX_GAP_DAYS`` 超の空白の直後）と、始値か終値が
高値・安値の範囲の外にある日（データ誤り。ほぼ ``INDDUK1`` の 2003〜2009 年の始値・高値・安値の単位違い）は
3 つとも欠損（「有効日」でない）。調整済み価格は分割・無償増資を同じ係数で調整しているので、権利落ち日の調整は夜間に入る。
配当は含まない（``drtn`` と違い、日次は価格リターン）。

インド固有の注意（``README`` にも記載）:

- 始値は 9:00〜9:15 の板寄せ（プレオープン・コールオークション）。2010-10-18 から Nifty / Sensex 構成銘柄で試行、
  2013-04-01 から全銘柄（非流動銘柄は 2013-04-08 から定期コールオークション）。それ以前の多くの銘柄の始値は最初の約定。
- 終値は最後の 30 分（15:00〜15:30）の VWAP。夜間 = 前日 15:00〜15:30 の VWAP → 翌朝の板寄せ。
- 始値 = 前日終値（夜間 = 0）の日が 3〜10% あり、近年ほど多い。出来高 0 の行はデータに無い（売買の無い日は行ごと無い）
  ので「出来高 0 の持ち越し値」は除外の必要が無く、夜間 0 の日も有効日として残す（割合を ``zon_12_2`` で出す）。
- 値幅制限に張り付いた日は日中の情報が翌日の夜間に回る。``*_xc`` は張り付いた日（終値 = 上限 / 下限、
  ``build_events_microstructure.detect_circuit_hits``）とその銘柄の次の有効日を除いた版。

シグナル（月末 :math:`t` に確定。月 :math:`t` の最終営業日までのデータ。``{k}`` は ``r`` / ``id`` / ``on``）:

| スコア | 定義 |
| --- | --- |
| ``{k}_1`` | 月 :math:`t` の有効日の :math:`\sum \ell^k`（短期リバーサル） |
| ``{k}_7_2`` | 月 :math:`t-6..t-1` の :math:`\sum \ell^k`（直近 1 か月を飛ばす） |
| ``{k}_12_2`` | 月 :math:`t-11..t-1` の :math:`\sum \ell^k`（``mom12_1`` と同じ期間） |
| ``{k}_60_13`` | 月 :math:`t-59..t-12` の :math:`\sum \ell^k`（長期リバーサル） |
| ``lowvol_r_{7_2,12_2}`` / ``highvol_r_{7_2,12_2}`` | 各暦月の銘柄内の出来高中央値より少ない（多い）日だけの :math:`\sum \ell^r`（論文 Table 7） |
| ``lowvol_id_{7_2,12_2}`` | 同じく出来高の少ない日だけの :math:`\sum \ell^{id}` |
| ``{r,id,on}_12_2_xc`` | 12-2 から値幅制限の張り付き日と次の有効日を除いたもの |
| ``vr_12_2`` | 12-2 の日次 :math:`\ell^{id}` の標準偏差 / :math:`\ell^{on}` の標準偏差（論文 Table 3 の二重ソート用） |
| ``zon_12_2`` | 12-2 の有効日のうち夜間がちょうど 0（始値 = 前日終値）の日の割合 |

最低日数: 窓の有効日数が「窓内の市場の営業日数 × ``MIN_DAY_FRAC``」未満なら欠損。出来高で分ける版は、
有効日が ``MIN_SPLIT_DAYS`` 日以上ある月だけを分け、低（高）出来高の日数が窓の営業日数 × ``MIN_DAY_FRAC`` / 2
未満なら欠損。出来高は分割調整済みの株数（``unadj_volume × unadj_close / adj_close``）で、月の途中で分割が
あっても比べられるようにする。中央値ちょうどの日（奇数日の月）はどちらにも入れない。

出力:

- ``input/msci_india_imi/alpha/daynight/{name}/YYYYMM.dat``: 各月ユニバースの構成銘柄に絞った素の値 + ``README.md``。
- ``data/daynight/``（git 管理外）: 評価用の日次・月次パネル（:func:`save_panels` を参照）。

Examples:
    全スコアを生成（``data/events_cache/raw_price.pkl`` があれば 1 分ほど）::

        uv run python scripts/build_daynight.py

    ノートブックから中間パネルを読む::

        import sys; sys.path.insert(0, "../../scripts")
        from build_daynight import load_panels
        dn = load_panels("../../data/daynight")
        dn["signals"]["id_12_2"]        # 月末 × BID（ユニバースで絞る前）
        dn["daily"]["lid"]              # 営業日 × BID の日中対数リターン
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from build_events_microstructure import detect_circuit_hits, load_raw_price

from alphaeval.dates import to_int
from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_daynight")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_PANEL_DIR = Path("market_panel_px")
DEFAULT_OUT_DIR = Path("data") / "daynight"
GROUP = "daynight"

MAX_GAP_DAYS = 5
"""前日終値を探しにいく最大の欠損営業日数（``build_market_panel.MAX_FFILL_DAYS`` と同じ）。"""
MIN_DAY_FRAC = 0.5
"""窓内の市場の営業日数に対して必要な有効日の割合。"""
MIN_SPLIT_DAYS = 6
"""出来高の高低で分けるのに必要な、その月の有効日数（出来高あり）。"""
RANGE_TOL = 1e-4
"""始値・終値が高値・安値の範囲に入っているかの相対許容幅（外れた日はデータ誤りとして除く）。"""
ZERO_TOL = 1e-9
"""夜間リターンを 0 とみなす対数リターンの絶対値。"""

WINDOWS: dict[str, tuple[int, int]] = {
    "1": (0, 1),
    "7_2": (1, 6),
    "12_2": (1, 11),
    "60_13": (12, 48),
}
"""窓の名前 → (飛ばす直近の月数, 月数)。``12_2`` は月 t−11..t−1。"""

KINDS: tuple[str, ...] = ("r", "id", "on")

SUBSETS: tuple[str, ...] = ("all", "low", "high", "xc")
"""月次集計する日の部分集合（全有効日 / 低出来高日 / 高出来高日 / 値幅制限の張り付きとその翌日を除く）。"""

_WIN_DESC = {
    "1": "月 t",
    "7_2": "月 t−6..t−1",
    "12_2": "月 t−11..t−1",
    "60_13": "月 t−59..t−12",
}
_KIND_DESC = {
    "r": "24 時間 log(C/C_prev)",
    "id": "日中 log(C/O)",
    "on": "夜間 log(O/C_prev)",
}


def _descriptions() -> dict[str, str]:
    """スコア名 → 説明（README 用）。

    Returns:
        dict[str, str]: スコア名 → 説明。

    Examples:
        >>> _descriptions()["id_12_2"]
        '月 t−11..t−1 の日中 log(C/O) の和'
    """
    out = {}
    for w, desc in _WIN_DESC.items():
        for k in KINDS:
            out[f"{k}_{w}"] = f"{desc} の{_KIND_DESC[k]} の和"
    for w in ("7_2", "12_2"):
        out[f"lowvol_r_{w}"] = (
            f"{_WIN_DESC[w]} の低出来高日（月内中央値未満）の 24 時間の和"
        )
        out[f"highvol_r_{w}"] = (
            f"{_WIN_DESC[w]} の高出来高日（月内中央値超）の 24 時間の和"
        )
        out[f"lowvol_id_{w}"] = f"{_WIN_DESC[w]} の低出来高日の日中の和"
    for k in KINDS:
        out[f"{k}_12_2_xc"] = (
            f"{_WIN_DESC['12_2']} の{_KIND_DESC[k]} の和（値幅制限の張り付き日と次の有効日を除く）"
        )
    out["vr_12_2"] = "12-2 の日次の日中の標準偏差 / 夜間の標準偏差"
    out["zon_12_2"] = "12-2 の有効日のうち夜間がちょうど 0 の日の割合"
    return out


DESCRIPTIONS: dict[str, str] = _descriptions()


# ---------------------------------------------------------------------------
# 日次の分解
# ---------------------------------------------------------------------------


def decompose_daily(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
    max_gap: int = MAX_GAP_DAYS,
    range_tol: float = RANGE_TOL,
) -> dict[str, pd.DataFrame]:
    """調整済みの始値・終値から 24 時間・日中・夜間の対数リターンを作る（クリップしない）。

    前日終値は直前に値が付いた日の終値（``max_gap`` 営業日までの欠損を飛ばす）。始値・終値・前日終値が
    すべてそろった日だけを有効日とし、それ以外は 3 つとも NaN。夜間は ``lr - lid`` で定義するので
    ``lr == lid + lon`` が厳密に成り立つ。``high`` / ``low`` を渡すと、始値か終値が
    ``[low·(1−tol), high·(1+tol)]`` の外にある日（単位の違うデータ誤り）を値の無い日として扱う
    （その日の終値は翌日の前日終値にも使わない）。高値・安値が欠損の日は判定しない。

    Args:
        open_ (pd.DataFrame): 営業日 × 銘柄の調整済み始値（0 以下は欠損扱い）。
        close (pd.DataFrame): 同じ形の調整済み終値（``open_`` と同じ調整）。
        high (pd.DataFrame | None): 調整済み高値（値域の確認用）。
        low (pd.DataFrame | None): 調整済み安値（値域の確認用）。
        max_gap (int): 前日終値を探しにいく最大の欠損営業日数。
        range_tol (float): 値域の確認の相対許容幅。

    Returns:
        dict[str, pd.DataFrame]: ``lr``（24 時間）、``lid``（日中）、``lon``（夜間）、``valid``（bool）、
        ``zero_on``（夜間がちょうど 0 の有効日、bool）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=4)
        >>> o = pd.DataFrame({"A": [100.0, 102.0, np.nan, 100.0]}, index=idx)
        >>> c = pd.DataFrame({"A": [101.0, 101.0, np.nan, 103.0]}, index=idx)
        >>> d = decompose_daily(o, c)
        >>> d["valid"]["A"].tolist()
        [False, True, False, True]
        >>> bool(np.isclose(d["lon"]["A"].iloc[3], np.log(100 / 101)))
        True
    """
    o = open_.where(open_ > 0)
    c = close.where(close > 0)
    if high is not None and low is not None:
        lo = low.reindex_like(c) * (1.0 - range_tol)
        hi = high.reindex_like(c) * (1.0 + range_tol)
        bad = (o < lo) | (o > hi) | (c < lo) | (c > hi)
        o, c = o.where(~bad), c.where(~bad)
    prev = c.ffill(limit=max_gap).shift(1)
    valid = o.notna() & c.notna() & prev.notna()
    lr = np.log(c / prev).where(valid)
    lid = np.log(c / o).where(valid)
    lon = lr - lid
    zero_on = valid & (lon.abs() < ZERO_TOL)
    return {"lr": lr, "lid": lid, "lon": lon, "valid": valid, "zero_on": zero_on}


def adjusted_volume(
    unadj_volume: pd.DataFrame, unadj_close: pd.DataFrame, adj_close: pd.DataFrame
) -> pd.DataFrame:
    """非調整の出来高を分割調整済みの株数にする（``unadj_volume × unadj_close / adj_close``）。

    Args:
        unadj_volume (pd.DataFrame): 非調整の出来高（株数）。
        unadj_close (pd.DataFrame): 非調整の終値。
        adj_close (pd.DataFrame): 調整済みの終値。

    Returns:
        pd.DataFrame: 調整済みの出来高（0 以下・欠損は NaN）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=2)
        >>> v = pd.DataFrame({"A": [100.0, 200.0]}, index=idx)
        >>> uc = pd.DataFrame({"A": [10.0, 5.0]}, index=idx)
        >>> ac = pd.DataFrame({"A": [5.0, 5.0]}, index=idx)  # 1:2 の分割の前日は係数 0.5
        >>> adjusted_volume(v, uc, ac)["A"].tolist()
        [200.0, 200.0]
    """
    factor = (unadj_close / adj_close).where((unadj_close > 0) & (adj_close > 0))
    v = unadj_volume * factor
    return v.where(v > 0)


def volume_split(
    volume: pd.DataFrame, valid: pd.DataFrame, min_days: int = MIN_SPLIT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """各暦月・各銘柄の出来高の中央値で有効日を低出来高日と高出来高日に分ける。

    中央値は「その月の有効日のうち出来高のある日」で取る。中央値ちょうどの日はどちらにも入れない。
    有効日（出来高あり）が ``min_days`` 日未満の月は分けない（どちらも False）。

    Args:
        volume (pd.DataFrame): 営業日 × 銘柄の出来高（:func:`adjusted_volume`）。
        valid (pd.DataFrame): 有効日（:func:`decompose_daily` の ``valid``）。
        min_days (int): 分けるのに必要な月の日数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 低出来高日と高出来高日の bool。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=5)
        >>> v = pd.DataFrame({"A": [1.0, 5.0, 3.0, 2.0, 4.0]}, index=idx)
        >>> lo, hi = volume_split(v, v.notna(), min_days=3)
        >>> lo["A"].tolist(), hi["A"].tolist()
        ([True, False, False, True, False], [False, True, False, False, True])
    """
    v = volume.where(valid & (volume > 0))
    month = v.index.to_period("M")
    g = v.groupby(month)
    med = g.transform("median")
    n = g.transform("count")
    ok = n >= min_days
    low = (v < med) & ok
    high = (v > med) & ok
    return low.fillna(False).astype(bool), high.fillna(False).astype(bool)


def circuit_exclusion(hits: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """値幅制限に張り付いた日と、その銘柄の次の有効日を True にする。

    Args:
        hits (pd.DataFrame): 営業日 × 銘柄の張り付き日（bool）。
        valid (pd.DataFrame): 有効日（bool）。

    Returns:
        pd.DataFrame: 除外する日（bool）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=5)
        >>> h = pd.DataFrame({"A": [False, True, False, False, False]}, index=idx)
        >>> v = pd.DataFrame({"A": [True, True, False, True, True]}, index=idx)
        >>> circuit_exclusion(h, v)["A"].tolist()
        [False, True, False, True, False]
    """
    hits = hits.reindex_like(valid).fillna(False).astype(bool)
    x = hits.astype(float).where(valid | hits)
    prev_hit = x.ffill().shift(1).eq(1.0) & valid
    return hits | prev_hit


def circuit_hits_panel(raw: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """生の価格パネルから値幅制限の張り付き日（上限・下限、終日張り付きを含む）の bool パネルを作る。

    Args:
        raw (Mapping[str, pd.DataFrame]): :func:`build_events_microstructure.load_raw_price` の出力
            （営業日 × 銘柄にそろえたもの）。

    Returns:
        pd.DataFrame: 営業日 × 銘柄の bool。

    Examples:
        >>> hits = circuit_hits_panel(raw)  # doctest: +SKIP
    """
    ev = detect_circuit_hits(
        raw["unadj_close"],
        raw["unadj_high"],
        raw["unadj_low"],
        raw["adj_close"],
        raw["adj_high"],
        raw["adj_low"],
        raw["unadj_volume"],
        raw.get("exch_int_code"),
    )
    out = pd.DataFrame(
        False, index=raw["adj_close"].index, columns=raw["adj_close"].columns
    )
    ii = out.index.get_indexer(pd.DatetimeIndex(ev["date"]))
    jj = out.columns.get_indexer(ev["bid"])
    arr = out.to_numpy(copy=True)
    arr[ii, jj] = True
    return pd.DataFrame(arr, index=out.index, columns=out.columns)


# ---------------------------------------------------------------------------
# 月次集計と窓
# ---------------------------------------------------------------------------


def monthly_aggregates(
    daily: Mapping[str, pd.DataFrame], masks: Mapping[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """日次の対数リターンを暦月ごとに集計する（月末 × 銘柄）。

    部分集合 ``s``（``masks`` のキー）ごとに ``sum_{r,id,on}_{s}`` と日数 ``n_{s}`` を作る。``all`` には
    さらに 2 乗和 ``sq_{id,on}_all``、夜間 0 の日数 ``nzero_all`` を足す。市場の営業日数は ``mdays``
    （全銘柄共通の 1 列 ``__all__``）。値が無い月は 0。

    Args:
        daily (Mapping[str, pd.DataFrame]): :func:`decompose_daily` の出力。
        masks (Mapping[str, pd.DataFrame]): 部分集合名 → 有効日のうち集計に含める日（bool）。

    Returns:
        dict[str, pd.DataFrame]: 集計名 → 月末 × 銘柄（``mdays`` は月末 × 1 列）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-30", periods=3)
        >>> d = decompose_daily(pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=idx),
        ...                     pd.DataFrame({"A": [1.0, 2.0, 2.0]}, index=idx))
        >>> m = monthly_aggregates(d, {"all": d["valid"]})
        >>> m["n_all"]["A"].tolist(), m["mdays"]["__all__"].tolist()
        ([1.0, 1.0], [2, 1])
    """
    out: dict[str, pd.DataFrame] = {}
    for s, mask in masks.items():
        m = mask & daily["valid"]
        for k in KINDS:
            out[f"sum_{k}_{s}"] = (
                daily[f"l{k}"].where(m).fillna(0.0).resample("M").sum()
            )
        out[f"n_{s}"] = m.astype(float).resample("M").sum()
        if s == "all":
            for k in ("id", "on"):
                sq = daily[f"l{k}"].where(m).fillna(0.0) ** 2
                out[f"sq_{k}_{s}"] = sq.resample("M").sum()
            out["nzero_all"] = (daily["zero_on"] & m).astype(float).resample("M").sum()
    days = daily["valid"].index
    out["mdays"] = pd.Series(1, index=days).resample("M").sum().to_frame("__all__")
    return out


def window_sum(x: pd.DataFrame, skip: int, length: int) -> pd.DataFrame:
    """月次の値を月 :math:`t-skip-length+1..t-skip` で足す（窓がデータの外に出る月は NaN）。

    Args:
        x (pd.DataFrame): 月末 × 銘柄（連続した月末の行）。
        skip (int): 飛ばす直近の月数。
        length (int): 窓の月数。

    Returns:
        pd.DataFrame: 同じ形の窓和。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=4, freq="M")
        >>> window_sum(pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}, index=idx), 1, 2)["A"].tolist()
        [nan, nan, 3.0, 5.0]
    """
    return x.shift(skip).rolling(length, min_periods=length).sum()


def build_signals(
    monthly: Mapping[str, pd.DataFrame], min_frac: float = MIN_DAY_FRAC
) -> dict[str, pd.DataFrame]:
    """月次集計から全シグナルを作る（ユニバースで絞る前、月末 × 銘柄）。

    Args:
        monthly (Mapping[str, pd.DataFrame]): :func:`monthly_aggregates` の出力。
        min_frac (float): 窓の営業日数に対して必要な有効日の割合。

    Returns:
        dict[str, pd.DataFrame]: スコア名（:data:`DESCRIPTIONS` のキー）→ 月末 × 銘柄。

    Examples:
        >>> sig = build_signals(monthly_aggregates(daily, masks))  # doctest: +SKIP
        >>> sorted(sig) == sorted(DESCRIPTIONS)  # doctest: +SKIP
        True
    """
    mdays = monthly["mdays"]["__all__"]
    cols = monthly["n_all"].columns

    def need(skip: int, length: int, frac: float) -> pd.DataFrame:
        d = window_sum(mdays.to_frame(), skip, length)["__all__"]
        return pd.DataFrame(
            np.repeat((d * frac).to_numpy()[:, None], len(cols), axis=1),
            index=mdays.index,
            columns=cols,
        )

    out: dict[str, pd.DataFrame] = {}
    for w, (skip, length) in WINDOWS.items():
        n = window_sum(monthly["n_all"], skip, length)
        ok = n >= need(skip, length, min_frac)
        for k in KINDS:
            out[f"{k}_{w}"] = window_sum(monthly[f"sum_{k}_all"], skip, length).where(
                ok
            )
    for w in ("7_2", "12_2"):
        skip, length = WINDOWS[w]
        n_all = window_sum(monthly["n_all"], skip, length)
        ok_all = n_all >= need(skip, length, min_frac)
        for s, name in (("low", "lowvol"), ("high", "highvol")):
            n = window_sum(monthly[f"n_{s}"], skip, length)
            ok = ok_all & (n >= need(skip, length, min_frac / 2))
            out[f"{name}_r_{w}"] = window_sum(
                monthly[f"sum_r_{s}"], skip, length
            ).where(ok)
            if s == "low":
                out[f"lowvol_id_{w}"] = window_sum(
                    monthly["sum_id_low"], skip, length
                ).where(ok)
    skip, length = WINDOWS["12_2"]
    n = window_sum(monthly["n_xc"], skip, length)
    ok = n >= need(skip, length, min_frac)
    for k in KINDS:
        out[f"{k}_12_2_xc"] = window_sum(monthly[f"sum_{k}_xc"], skip, length).where(ok)

    n = window_sum(monthly["n_all"], skip, length)
    ok = (n >= need(skip, length, min_frac)) & (n >= 3)
    sd = {}
    for k in ("id", "on"):
        s1 = window_sum(monthly[f"sum_{k}_all"], skip, length)
        s2 = window_sum(monthly[f"sq_{k}_all"], skip, length)
        var = (s2 - s1**2 / n) / (n - 1)
        sd[k] = np.sqrt(var.clip(lower=0.0)).where(ok)
    out["vr_12_2"] = (sd["id"] / sd["on"].where(sd["on"] > 0)).replace(
        [np.inf, -np.inf], np.nan
    )
    nz = window_sum(monthly["nzero_all"], skip, length)
    out["zon_12_2"] = (nz / n).where(ok)
    return {k: out[k] for k in DESCRIPTIONS}


# ---------------------------------------------------------------------------
# 入出力
# ---------------------------------------------------------------------------


def load_inputs(
    data_root: Path, panel_dir: Path = DEFAULT_PANEL_DIR
) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """営業日（共有パネルと同じ）× 全 BID にそろえた生の価格パネルを読む。

    Args:
        data_root (Path): ``data`` ディレクトリ。
        panel_dir (Path): 共有パネル（``data_root`` からの相対）。営業日と BID の集合だけ使う。

    Returns:
        tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]: 営業日と、
        :data:`build_events_microstructure.RAW_FIELDS` のパネル。

    Examples:
        >>> days, raw = load_inputs(Path("data"))  # doctest: +SKIP
    """
    d = data_root / panel_dir
    days = pd.DatetimeIndex(pd.read_pickle(d / "daily_index.pkl").index)
    bids = pd.read_pickle(d / "monthly_cap.pkl").columns
    raw = load_raw_price(data_root)
    raw = {k: v.reindex(index=days, columns=bids) for k, v in raw.items()}
    return days, raw


def build_all(
    raw: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """生の価格パネルから日次パネル・月次集計・シグナルを作る。

    Args:
        raw (Mapping[str, pd.DataFrame]): :func:`load_inputs` の出力（営業日 × 銘柄）。

    Returns:
        tuple: ``daily``（:func:`decompose_daily` + ``vol``・``low``・``high``・``circ``・``xc_excl``）、
        ``monthly``（:func:`monthly_aggregates`）、``signals``（:func:`build_signals`）。

    Examples:
        >>> daily, monthly, signals = build_all(raw)  # doctest: +SKIP
    """
    daily = decompose_daily(
        raw["adj_open"], raw["adj_close"], raw["adj_high"], raw["adj_low"]
    )
    valid = daily["valid"]
    vol = adjusted_volume(raw["unadj_volume"], raw["unadj_close"], raw["adj_close"])
    low, high = volume_split(vol, valid)
    circ = circuit_hits_panel(raw)
    excl = circuit_exclusion(circ, valid)
    logger.info(
        "有効日 %d、夜間 0 の割合 %.3f、張り付き %d 日（除外 %d 日）",
        int(valid.sum().sum()),
        float(daily["zero_on"].sum().sum() / valid.sum().sum()),
        int(circ.sum().sum()),
        int((excl & valid).sum().sum()),
    )
    daily.update({"vol": vol, "low": low, "high": high, "circ": circ, "xc_excl": excl})
    masks = {"all": valid, "low": low, "high": high, "xc": valid & ~excl}
    monthly = monthly_aggregates(daily, masks)
    signals = build_signals(monthly)
    return daily, monthly, signals


def save_panels(
    daily: Mapping[str, pd.DataFrame],
    monthly: Mapping[str, pd.DataFrame],
    signals: Mapping[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """評価用のパネルを ``out_dir`` に保存する（git 管理外）。

    レイアウト:

    - ``daily_{lr,lid,lon,vol}.pkl``: 営業日 × BID の float32（対数リターンは有効日以外 NaN、``vol`` は
      分割調整済みの出来高）。
    - ``daily_flags.pkl``: 営業日 × BID の int8 ビットフラグ（1 = 有効日、2 = 夜間 0、4 = 低出来高日、
      8 = 高出来高日、16 = 値幅制限の張り付き日、32 = ``_xc`` で除外する日）。
    - ``monthly.pkl``: dict（:func:`monthly_aggregates` の出力。``sum_{r,id,on}_{all,low,high,xc}``、
      ``n_*``、``sq_{id,on}_all``、``nzero_all``、``mdays``）。
    - ``signals.pkl``: dict（スコア名 → 月末 × BID。ユニバースで絞る前）。

    Args:
        daily (Mapping[str, pd.DataFrame]): :func:`build_all` の ``daily``。
        monthly (Mapping[str, pd.DataFrame]): 月次集計。
        signals (Mapping[str, pd.DataFrame]): シグナル。
        out_dir (Path): 出力先。

    Returns:
        None

    Examples:
        >>> save_panels(daily, monthly, signals, Path("data/daynight"))  # doctest: +SKIP
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("lr", "lid", "lon", "vol"):
        daily[k].astype("float32").to_pickle(out_dir / f"daily_{k}.pkl")
    flags = (
        daily["valid"].astype(np.int8)
        + 2 * daily["zero_on"].astype(np.int8)
        + 4 * daily["low"].astype(np.int8)
        + 8 * daily["high"].astype(np.int8)
        + 16 * daily["circ"].astype(np.int8)
        + 32 * daily["xc_excl"].astype(np.int8)
    ).astype(np.int8)
    flags.to_pickle(out_dir / "daily_flags.pkl")
    pd.to_pickle(dict(monthly), out_dir / "monthly.pkl")
    pd.to_pickle(dict(signals), out_dir / "signals.pkl")
    logger.info("saved panels to %s", out_dir)


FLAG_BITS: dict[str, int] = {
    "valid": 1,
    "zero_on": 2,
    "low": 4,
    "high": 8,
    "circ": 16,
    "xc_excl": 32,
}
"""``daily_flags.pkl`` のビット。"""


def load_panels(
    out_dir: str | Path = DEFAULT_OUT_DIR, daily: Sequence[str] = ("lr", "lid", "lon")
) -> dict[str, object]:
    """:func:`save_panels` の出力を読む。

    Args:
        out_dir (str | Path): ``data/daynight``（ノートブックからは ``../../data/daynight``）。
        daily (Sequence[str]): 読む日次パネル（``lr`` / ``lid`` / ``lon`` / ``vol``）。フラグは常に読み、
            :data:`FLAG_BITS` の名前の bool パネルに展開する。

    Returns:
        dict[str, object]: ``daily``（名前 → 営業日 × BID、float64 / bool）、``monthly``、``signals``。

    Examples:
        >>> dn = load_panels("data/daynight")  # doctest: +SKIP
        >>> dn["daily"]["valid"].sum().sum()  # doctest: +SKIP
    """
    d = Path(out_dir)
    out_daily: dict[str, pd.DataFrame] = {
        k: pd.read_pickle(d / f"daily_{k}.pkl").astype("float64") for k in daily
    }
    flags = pd.read_pickle(d / "daily_flags.pkl")
    for name, bit in FLAG_BITS.items():
        out_daily[name] = (flags & bit) > 0
    return {
        "daily": out_daily,
        "monthly": pd.read_pickle(d / "monthly.pkl"),
        "signals": pd.read_pickle(d / "signals.pkl"),
    }


README_HEAD = """# 日中 / 夜間のモメンタム・リバーサル（day / night signals）

`scripts/build_daynight.py` で生成。Barardehi, Bogousslavsky & Muravyev (2026, RFS) の再現用。
`data/price` の調整済み始値・終値（分割・無償増資を調整、配当なし、**クリップしない**）から日次リターンを
24 時間 `ℓr = log(C/C_prev)`、日中 `ℓid = log(C/O)`、夜間 `ℓon = ℓr − ℓid = log(O/C_prev)` に分け、
形成期間で足した対数リターン（素の値。高いほど期間中に上がった）。同じ日について `ℓr = ℓid + ℓon` が厳密に成り立つ。
月末 t のスコアは月 t の最終営業日までのデータだけで作り、各月ユニバースの構成銘柄に絞ってある（翌月 t+1 のリターンで評価）。

- 有効日: 始値・終値・直前の終値（5 営業日までの欠損を飛ばす）がそろい、始値・終値が高値〜安値の範囲にある日。売買の無い日はデータに行が無い
  （出来高 0 の行は無い）。始値 = 前日終値（夜間 = 0）の日も有効日として残す（`zon_12_2` 参照）。
- 最低日数: 窓の有効日が窓内の市場営業日の 50% 未満なら欠損。出来高で分ける版は有効日 6 日以上の月だけを分け、
  低（高）出来高の日が窓の営業日の 25% 未満なら欠損。
- 出来高: 分割調整済み株数（`unadj_volume × unadj_close / adj_close`）。各暦月・銘柄内の中央値未満が低出来高日、
  中央値超が高出来高日（中央値ちょうどの日はどちらでもない）。
- `_xc`: 値幅制限の張り付き日（非調整の終値 = 高値 / 安値 かつ前日比が 2/5/10/20% の帯、
  `build_events_microstructure.detect_circuit_hits`）と、その銘柄の次の有効日を除く。
- 始値は 9:00〜9:15 の板寄せ（2010-10-18 から Nifty / Sensex 銘柄で試行、2013-04-01 から全銘柄、
  非流動銘柄は 2013-04-08 から定期コールオークション）。終値は最後の 30 分の VWAP。
- 注意: 2013 年 4 月より前の非 Nifty / Sensex 銘柄の始値は最初の約定で、「始値 = 安値」が続く銘柄がある
  （例 `INDDYL1` 2007〜2008 は 12-2 の夜間 −9.2、日中 +8.8）。`id` と `on` は銘柄間で強く負に相関する
  （12-2 の順位相関 −0.61）ので、線形に使うときは順位化（Blom）か winsorize すること。
- 注意: 夜間 0 の日の割合は 2003 年 1% → 2010 年代 5% → 2025 年 10.6% と増えており、規模によらない（データ源の変化の可能性）。

中間パネル `data/daynight/`（git 管理外、`build_daynight.load_panels("data/daynight")` で読む）:

| ファイル | 中身 |
| --- | --- |
| `daily_{lr,lid,lon}.pkl` | 営業日 × BID の 24 時間 / 日中 / 夜間の対数リターン（float32、有効日以外 NaN。全 BID・全期間で、ユニバースで絞っていない） |
| `daily_vol.pkl` | 分割調整済みの出来高（株数） |
| `daily_flags.pkl` | int8 ビットフラグ: 1 有効日、2 夜間 0、4 低出来高日、8 高出来高日、16 値幅制限の張り付き日、32 `_xc` で除く日（張り付き日 + 次の有効日） |
| `monthly.pkl` | dict: `sum_{r,id,on}_{all,low,high,xc}`、`n_{all,low,high,xc}`、`sq_{id,on}_all`、`nzero_all`（暦月末 × BID）、`mdays`（暦月の市場営業日数） |
| `signals.pkl` | dict: スコア名 → 月末 × BID（下表と同じ値、ユニバースで絞る前） |

| スコア | 定義 | 期間 | カバレッジ |
| --- | --- | --- | --- |
"""


def write_scores(
    scores: Mapping[str, pd.DataFrame], universe: pd.DataFrame, dest_root: Path
) -> pd.DataFrame:
    """ユニバースの構成銘柄に絞って ``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。
        dest_root (Path): ``alpha/daynight`` ディレクトリ。

    Returns:
        pd.DataFrame: スコア名 × (``first``, ``last``, ``files``, ``coverage``) の要約。

    Examples:
        >>> summary = write_scores(signals, univ, Path("input/msci_india_imi/alpha/daynight"))  # doctest: +SKIP
    """
    lines, rows = [], []
    n_univ = universe.notna().sum(axis=1)
    for name, panel in scores.items():
        p = panel.reindex(index=universe.index, columns=universe.columns).where(
            universe.notna()
        )
        p = p.replace([np.inf, -np.inf], np.nan)
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, v)
            n += 1
            first = first or to_int(date)
            last = to_int(date)
            cov.append(len(v) / n_univ.loc[date])
        logger.info(
            "%s: %d ファイル（%s〜%s）、カバレッジ平均 %.3f",
            name,
            n,
            first,
            last,
            np.mean(cov),
        )
        rows.append(
            {
                "name": name,
                "first": first,
                "last": last,
                "files": n,
                "coverage": float(np.mean(cov)),
            }
        )
        lines.append(
            f"| `{name}` | {DESCRIPTIONS[name]} | {first}〜{last} | {np.mean(cov):.3f} |"
        )
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "README.md").write_text(
        README_HEAD + "\n".join(lines) + "\n", encoding="utf-8"
    )
    return pd.DataFrame(rows).set_index("name")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``input_root``, ``data_root``, ``out_dir``, ``start``, ``end``。

    Examples:
        >>> parse_args(["--start", "200801"]).start
        200801
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--start", type=int, default=200301)
    p.add_argument("--end", type=int, default=202607)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    store = InputStore(args.input_root)
    universe = store.universe(args.start, args.end)
    _, raw = load_inputs(args.data_root)
    daily, monthly, signals = build_all(raw)
    save_panels(daily, monthly, signals, args.out_dir)
    write_scores(signals, universe, args.input_root / "alpha" / GROUP)


if __name__ == "__main__":
    main()
