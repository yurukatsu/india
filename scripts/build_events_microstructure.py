r"""インドの市場ミクロ構造イベント（値幅制限・ブロック取引の代理・決算期の出来高急増・無償増資 / 分割）を検出する。

``experiments/event_studies/03_microstructure.ipynb`` で使う。データは新しい価格データ ``data/price/YYYYMM.csv``
（Datastream、2026-11-30 取得、:mod:`convert_price` の出力）と、日次パネル ``data/market_panel_px``。

検出するイベント（すべて「0 日目の終値の時点で公開されている情報」だけで定義する）:

| イベント | 定義 | インド固有の仕組み |
| --- | --- | --- |
| 値幅制限（サーキット） | 非調整の終値 = 高値（安値）かつ前日終値比が 2/5/10/20% の帯に一致 | NSE/BSE は F&O 以外の銘柄に固定の値幅制限。終値は最後の 30 分の VWAP なので、終値 = 上限値は「張り付いたまま引けた」ことを意味する |
| 出来高急増（ブロック取引の代理） | 売買代金 ≥ 過去 60 日の中央値の 10 倍。価格変化が小さい（静かな急増）か大きい（ニュース）かで分ける | 大口取引窓（ブロック取引、2017 年以降は 9:15〜9:50 と 14:05〜14:20）でのプロモーター / PE の売却 |
| 決算期の出来高急増 | 決算期間（四半期末 + 10〜45 日、3 月期は + 60 日）で最初に売買代金 ≥ 3 倍になった日 | SEBI LODR の決算開示期限（45 日 / 年度末 60 日）。発表日のデータが無いので出来高で代理する |
| 無償増資・分割 / 株主割当 | 調整係数（``adj_close / unadj_close``）が前営業日から変わった日（= 権利落ち日） | インドは無償増資（ボーナス）が多く、低い名目株価を好む個人の需要がある。権利落ち日は基準日の 7 営業日以上前に公告 |

Examples:
    イベント一覧を ``experiments/event_studies/events/`` に書き出す::

        uv run python scripts/build_events_microstructure.py

    ノートブックから関数を使う::

        import sys; sys.path.insert(0, "../../scripts")
        from build_events_microstructure import load_raw_price, detect_circuit_hits
        raw = load_raw_price("../../data")
        ev = detect_circuit_hits(raw["unadj_close"], raw["unadj_high"], raw["unadj_low"],
                                 raw["adj_close"], raw["adj_high"], raw["adj_low"], raw["unadj_volume"])
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from build_market_panel import _resolve_sedols, load_universe_long, sedol_map

logger = logging.getLogger("build_events_microstructure")

#: 値幅制限の帯（NSE/BSE の固定バンド。F&O 銘柄には固定バンドが無い）
BANDS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20)
#: 帯との一致の許容幅（下側 / 上側）。上限値は前日終値 × (1 ± 帯) を呼値に丸めるので、わずかに内側になる
BAND_TOL_INSIDE = 0.003
BAND_TOL_OUTSIDE = 0.0005
#: 呼値（INR）。低位株では呼値への丸めが帯の ±0.05% を超える（例: 前日 9.22 → 下限 8.75 = −5.10%）ので、
#: 許容幅を「呼値 ÷ 前日の非調整終値」まで広げる。NSE の呼値は長く 0.05（2025 年から低位株は 0.01）で、0.05 は保守的に広い側
TICK_SIZE = 0.05
#: 株主割当と会社分割などを分ける株数の増加（権利落ち日 −5〜+120 暦日の ``unadj_num_shares`` の増加率）
RIGHTS_SHARE_GROWTH = 0.01
#: 呼値による許容幅の上限（超低位株で 2% 帯の誤検出を増やさないため。前日 8.3 INR まで呼値 0.05 を覆う）
MAX_TICK_TOL = 0.006
#: 終値 = 高値（安値）とみなす相対誤差
PRICE_EQ_RTOL = 1e-6
#: 出来高急増の基準（過去何営業日の中央値か、最小観測数）
VOLUME_LOOKBACK = 60
VOLUME_MIN_OBS = 40
#: 決算期間（四半期末からの日数）。3 月期（年度末）は 60 日、それ以外は 45 日（SEBI LODR Reg. 33）
RESULTS_START_LAG = 10
RESULTS_END_LAG = {3: 60, 6: 45, 9: 45, 12: 45}
#: 指数の定期見直しの月（MSCI: 2/5/8/11 月末、NSE: 3/9 月末、BSE: 6/12 月）
INDEX_REVIEW_MONTHS: tuple[int, ...] = (2, 3, 5, 6, 8, 9, 11, 12)

RAW_FIELDS: tuple[str, ...] = (
    "unadj_open",
    "unadj_high",
    "unadj_low",
    "unadj_close",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "unadj_volume",
    "exch_int_code",
)


# ---------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------


def load_raw_price(
    data_root: str | Path = "data",
    fields: Sequence[str] = RAW_FIELDS,
    cache: str | Path | None = "events_cache/raw_price.pkl",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """``data/price/*.csv`` の日次の非調整・調整価格を「営業日 × BID」のワイドパネルで読む。

    SEDOL → BID は :func:`build_market_panel.sedol_map` / ``_resolve_sedols`` で月ごとに解決する。
    1 つの BID に同じ日 2 行ある場合は出来高の多い行を採る（:func:`build_market_panel.load_daily_ohlc` と同じ）。
    ``adj_*`` は取得時点（2026-11-30）の調整係数で分割・無償増資・株主割当を調整した価格（配当は含まない）。

    Args:
        data_root (str | Path): ``data`` ディレクトリ。
        fields (Sequence[str]): 読む列（``RAW_FIELDS`` の部分集合）。
        cache (str | Path | None): ``data_root`` からの相対パスのキャッシュ（pickle）。``None`` で使わない。
        refresh (bool): キャッシュを作り直すか。

    Returns:
        dict[str, pd.DataFrame]: 列名 → 営業日 × BID のパネル（``exch_int_code`` は 132 = NSE、14 = BSE）。

    Examples:
        >>> raw = load_raw_price("data")  # doctest: +SKIP
        >>> raw["unadj_close"].shape  # doctest: +SKIP
        (5836, 1062)
    """
    root = Path(data_root)
    cpath = root / cache if cache is not None else None
    if cpath is not None and cpath.exists() and not refresh:
        out = pd.read_pickle(cpath)
        if all(f in out for f in fields):
            return {f: out[f] for f in fields}
    mapping = sedol_map(load_universe_long(root))
    sedols = set(mapping["sedol"])
    usecols = ["sedol", "market_date", *fields]
    frames = []
    for path in sorted((root / "price").glob("*.csv")):
        df = pd.read_csv(path, usecols=usecols, dtype={"sedol": str})
        df = df.loc[df["sedol"].isin(sedols)]
        if df.empty:
            continue
        df = df.merge(_resolve_sedols(mapping, int(path.stem)), on="sedol")
        frames.append(df.drop(columns="sedol"))
    long = pd.concat(frames, ignore_index=True)
    long["market_date"] = pd.to_datetime(long["market_date"])
    long = long.sort_values("unadj_volume", ascending=False, na_position="last")
    long = long.drop_duplicates(["bid", "market_date"])
    out = {
        f: long.pivot(index="market_date", columns="bid", values=f).sort_index()
        for f in fields
    }
    for f in out:
        out[f].index.name = "date"
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(out, cpath)
    return out


# ---------------------------------------------------------------------------
# 値幅制限（サーキット）
# ---------------------------------------------------------------------------


def nearest_band(
    ret: pd.DataFrame | np.ndarray,
    bands: Sequence[float] = BANDS,
    tol_inside: float | np.ndarray = BAND_TOL_INSIDE,
    tol_outside: float | np.ndarray = BAND_TOL_OUTSIDE,
) -> np.ndarray:
    """リターン（の絶対値）が一致する値幅制限の帯を返す（一致しなければ NaN）。

    上限値 = 前日終値 × (1 + 帯) を呼値（0.05 INR など）に丸めるので、実際の上限のリターンは帯よりわずかに
    小さいことが多い。``帯 − tol_inside ≤ |ret| ≤ 帯 + tol_outside`` を一致とみなす。

    Args:
        ret (pd.DataFrame | np.ndarray): リターン（符号は無視）。
        bands (Sequence[float]): 帯（小数）。
        tol_inside (float | np.ndarray): 帯の内側の許容幅（``ret`` と同じ形の配列も可。呼値の丸め用）。
        tol_outside (float | np.ndarray): 帯の外側の許容幅（同上）。

    Returns:
        np.ndarray: ``ret`` と同じ形の配列。一致した帯（小数）か NaN。

    Examples:
        >>> nearest_band(np.array([0.0499, 0.1001, 0.07, -0.198, 0.021]))
        array([0.05, 0.1 ,  nan, 0.2 ,  nan])
        >>> nearest_band(np.array([-0.051, -0.051]), tol_outside=np.array([0.0005, 0.0055]))
        array([ nan, 0.05])
    """
    a = np.abs(np.asarray(ret, dtype=float))
    tol_inside = np.broadcast_to(np.asarray(tol_inside, dtype=float), a.shape)
    tol_outside = np.broadcast_to(np.asarray(tol_outside, dtype=float), a.shape)
    out = np.full(a.shape, np.nan)
    for b in sorted(bands):
        hit = (a >= b - tol_inside) & (a <= b + tol_outside) & np.isnan(out)
        out[hit] = b
    return out


def detect_circuit_hits(
    unadj_close: pd.DataFrame,
    unadj_high: pd.DataFrame,
    unadj_low: pd.DataFrame,
    adj_close: pd.DataFrame,
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    volume: pd.DataFrame,
    exch: pd.DataFrame | None = None,
    bands: Sequence[float] = BANDS,
    rtol: float = PRICE_EQ_RTOL,
    tol_inside: float = BAND_TOL_INSIDE,
    tol_outside: float = BAND_TOL_OUTSIDE,
    tick: float | None = TICK_SIZE,
) -> pd.DataFrame:
    """上限（下限）張り付きで引けた日を検出する。

    条件（上限の場合。下限は高値 → 安値、符号を逆に読む）:

    1. 非調整の終値 = 非調整の高値（相対誤差 ``rtol`` 以内）。NSE の終値は最後の 30 分の VWAP なので、
       上限で引けるのは最後の 30 分すべて上限値で約定した（= 張り付いたまま）場合に限られる。
    2. 高値の前日終値比（調整済み価格どうし、``adj_high_t / adj_close_{t-1} - 1``）が帯に一致
       （:func:`nearest_band`）。前日に値が付いていること、取引所が同じこと（``exch`` があれば）を要求する。
       低位株では上限値・下限値の呼値への丸めが許容幅を超えるので、許容幅を
       ``max(既定, tick / 前日の非調整終値)`` に広げる（``tick=None`` で広げない）。広げないと、
       連続した張り付きが途中で切れて「初日」が水増しされる（例: Kesoram 2025-03 の下限の連続）。
    3. 出来高 > 0（気配だけの日・値の持ち越しを除く）。

    「始値 = 高値 = 安値 = 終値」（終日張り付き、``locked=True``）も記録する。

    Args:
        unadj_close (pd.DataFrame): 非調整の終値（営業日 × 銘柄）。
        unadj_high (pd.DataFrame): 非調整の高値。
        unadj_low (pd.DataFrame): 非調整の安値。
        adj_close (pd.DataFrame): 調整済みの終値（前日比の計算用）。
        adj_high (pd.DataFrame): 調整済みの高値。
        adj_low (pd.DataFrame): 調整済みの安値。
        volume (pd.DataFrame): 出来高。
        exch (pd.DataFrame | None): 取引所コード（前日と違えば除外）。
        bands (Sequence[float]): 帯。
        rtol (float): 終値 = 高値とみなす相対誤差。
        tol_inside (float): :func:`nearest_band` を参照。
        tol_outside (float): :func:`nearest_band` を参照。
        tick (float | None): 呼値（INR）。許容幅を ``tick / 前日の非調整終値`` まで広げる。

    Returns:
        pd.DataFrame: ``bid, date, side (+1 上限 / -1 下限), band, ret (前日比), locked``。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=3)
        >>> c = pd.DataFrame({"A": [100.0, 105.0, 99.75]}, index=idx)
        >>> h = pd.DataFrame({"A": [101.0, 105.0, 106.0]}, index=idx)
        >>> lo = pd.DataFrame({"A": [99.0, 101.0, 99.75]}, index=idx)
        >>> v = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=idx)
        >>> ev = detect_circuit_hits(c, h, lo, c, h, lo, v)
        >>> ev[["bid", "side", "band"]].values.tolist()
        [['A', 1, 0.05], ['A', -1, 0.05]]
    """
    prev = adj_close.shift(1)
    ok = (volume > 0) & prev.notna() & unadj_close.notna()
    if exch is not None:
        ok &= exch.eq(exch.shift(1))
    tin: float | np.ndarray = tol_inside
    tout: float | np.ndarray = tol_outside
    if tick is not None:
        rel_tick = (tick / unadj_close.shift(1).where(lambda x: x > 0)).to_numpy()
        rel_tick = np.clip(np.nan_to_num(rel_tick, nan=0.0), 0.0, MAX_TICK_TOL)
        tin = np.maximum(tol_inside, rel_tick)
        tout = np.maximum(tol_outside, rel_tick + 1e-6)
    out = []
    for side, ext, adj_ext in ((1, unadj_high, adj_high), (-1, unadj_low, adj_low)):
        at_ext = (unadj_close - ext).abs() <= rtol * ext.abs()
        r_ext = adj_ext / prev - 1.0
        band = nearest_band(r_ext.to_numpy(), bands, tin, tout)
        sign_ok = np.sign(r_ext.to_numpy()) == side
        hit = at_ext.to_numpy() & ok.to_numpy() & np.isfinite(band) & sign_ok
        ii, jj = np.nonzero(hit)
        ret = (adj_close / prev - 1.0).to_numpy()[ii, jj]
        locked = (
            unadj_high.to_numpy()[ii, jj] - unadj_low.to_numpy()[ii, jj]
        ) <= rtol * unadj_high.to_numpy()[ii, jj]
        out.append(
            pd.DataFrame(
                {
                    "bid": unadj_close.columns[jj],
                    "date": unadj_close.index[ii],
                    "side": side,
                    "band": band[ii, jj],
                    "ret": ret,
                    "locked": locked,
                }
            )
        )
    ev = pd.concat(out, ignore_index=True)
    return ev.sort_values(["date", "bid", "side"]).reset_index(drop=True)


def circuit_streak(events: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """同じ銘柄・同じ向きの値幅制限が何営業日連続しているか（その日を含む）。

    Args:
        events (pd.DataFrame): :func:`detect_circuit_hits` の出力。
        days (pd.DatetimeIndex): 営業日。

    Returns:
        pd.Series: ``events.index`` を持つ連続日数（1 = 初日）。

    Examples:
        >>> d = pd.bdate_range("2020-01-01", periods=4)
        >>> ev = pd.DataFrame({"bid": ["A"] * 3, "date": d[[0, 1, 3]], "side": [1, 1, 1]})
        >>> circuit_streak(ev, d).tolist()
        [1, 2, 1]
    """
    pos = pd.Series(days.get_indexer(pd.DatetimeIndex(events["date"])), events.index)
    out = pd.Series(1, index=events.index)
    for _, g in events.assign(pos=pos).sort_values("pos").groupby(["bid", "side"]):
        p = g["pos"].to_numpy()
        run = np.ones(len(p), dtype=int)
        for k in range(1, len(p)):
            if p[k] == p[k - 1] + 1:
                run[k] = run[k - 1] + 1
        out.loc[g.index] = run
    return out


# ---------------------------------------------------------------------------
# 出来高の急増
# ---------------------------------------------------------------------------


def abnormal_volume(
    value: pd.DataFrame,
    lookback: int = VOLUME_LOOKBACK,
    min_obs: int = VOLUME_MIN_OBS,
) -> pd.DataFrame:
    """売買代金を「前日までの ``lookback`` 営業日の中央値」で割った比（当日は基準に含めない）。

    売買代金が 0 / 欠損の日は基準から除き、その日の比は NaN にする（値の持ち越し・売買停止）。

    Args:
        value (pd.DataFrame): 売買代金（営業日 × 銘柄）。
        lookback (int): 基準の営業日数。
        min_obs (int): 基準に必要な最小観測数。

    Returns:
        pd.DataFrame: 比（営業日 × 銘柄）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=6)
        >>> v = pd.DataFrame({"A": [1.0, 1.0, 1.0, 0.0, 1.0, 10.0]}, index=idx)
        >>> abnormal_volume(v, lookback=3, min_obs=2)["A"].tolist()
        [nan, nan, 1.0, nan, 1.0, 10.0]
    """
    v = value.where(value > 0)
    base = v.shift(1).rolling(lookback, min_periods=min_obs).median()
    return v / base


def market_volume_days(
    av: pd.DataFrame,
    member: pd.DataFrame,
    threshold: float = 3.0,
    frac: float = 0.25,
) -> pd.DatetimeIndex:
    """構成銘柄の ``frac``（既定 25%、全営業日の約 1〜2%）以上が同時に出来高急増（比 ≥ ``threshold``）した日（指数見直し・満期などの全体要因）。

    Args:
        av (pd.DataFrame): :func:`abnormal_volume` の出力。
        member (pd.DataFrame): 構成銘柄フラグ（bool）。
        threshold (float): 急増の閾値。
        frac (float): 銘柄の割合の閾値。

    Returns:
        pd.DatetimeIndex: 該当する営業日。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=2)
        >>> av = pd.DataFrame({"A": [5.0, 1.0], "B": [1.0, 1.0]}, index=idx)
        >>> m = av > 0
        >>> list(market_volume_days(av, m, frac=0.5).strftime("%Y-%m-%d"))
        ['2020-01-01']
    """
    m = member.reindex_like(av).fillna(False).astype(bool)
    hit = ((av >= threshold) & m).sum(axis=1)
    n = (av.notna() & m).sum(axis=1)
    share = hit / n.replace(0, np.nan)
    return pd.DatetimeIndex(share.index[share >= frac])


def index_review_days(days: pd.DatetimeIndex, last_n: int = 3) -> pd.DatetimeIndex:
    """指数の定期見直しが執行される可能性の高い日（見直し月の最後の ``last_n`` 営業日）。

    MSCI は 2/5/8/11 月の最終営業日の終値で入れ替え、NSE（Nifty）は 3/9 月末、BSE（Sensex）は 6/12 月。
    パッシブ資金の売買で出来高が急増するが、情報は無いので、ブロック取引の代理からは除く。

    Args:
        days (pd.DatetimeIndex): 営業日。
        last_n (int): 月末から何営業日か。

    Returns:
        pd.DatetimeIndex: 該当する営業日。

    Examples:
        >>> d = pd.bdate_range("2020-02-20", "2020-03-10")
        >>> list(index_review_days(d, 2).strftime("%m-%d"))
        ['02-27', '02-28']
    """
    s = pd.Series(days, index=days)
    ym = days.year * 100 + days.month
    rank = s.groupby(ym).rank(ascending=False)
    sel = days.month.isin(INDEX_REVIEW_MONTHS) & (rank <= last_n).to_numpy()
    # 最後の月が途中で切れている場合は「月末」と判定できないので除く
    if len(days):
        last = days[-1]
        sel &= ~(
            (days.year == last.year) & (days.month == last.month) & (last.day < 25)
        )
    return days[sel]


def detect_volume_spikes(
    av: pd.DataFrame,
    ret: pd.DataFrame,
    member: pd.DataFrame,
    threshold: float = 10.0,
    quiet: float = 0.02,
    move: float = 0.05,
    exclude_days: pd.DatetimeIndex | None = None,
    cooldown: int = 20,
) -> pd.DataFrame:
    """出来高急増の日を「静かな急増」（ブロック取引の代理）と「大きな値動きを伴う急増」に分けて返す。

    - ``quiet``: 比 ≥ ``threshold`` かつ |当日リターン| ≤ ``quiet``。
    - ``news_up`` / ``news_down``: 比 ≥ ``threshold`` かつ リターン ≥ ``move`` / ≤ ``-move``。
    - 中間（``quiet`` < |r| < ``move``）は ``mid``。
    - 同じ銘柄で直前 ``cooldown`` 営業日以内に急増があれば除く（最初の 1 日だけ残す）。

    Args:
        av (pd.DataFrame): :func:`abnormal_volume` の出力。
        ret (pd.DataFrame): 当日リターン（クリップしていないもの）。
        member (pd.DataFrame): 構成銘柄フラグ。
        threshold (float): 急増の閾値（倍）。
        quiet (float): 「静か」とみなす |リターン| の上限。
        move (float): 「大きな値動き」の |リターン| の下限。
        exclude_days (pd.DatetimeIndex | None): 除く日（:func:`index_review_days` など）。
        cooldown (int): 同じ銘柄の急増を数え直すまでの営業日数。

    Returns:
        pd.DataFrame: ``bid, date, av, ret, kind``。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=3)
        >>> av = pd.DataFrame({"A": [1.0, 12.0, 15.0], "B": [11.0, 1.0, 1.0]}, index=idx)
        >>> r = pd.DataFrame({"A": [0.0, 0.01, 0.0], "B": [0.08, 0.0, 0.0]}, index=idx)
        >>> detect_volume_spikes(av, r, av > 0)[["bid", "kind"]].values.tolist()
        [['B', 'news_up'], ['A', 'quiet']]
    """
    m = member.reindex_like(av).fillna(False).astype(bool)
    big = (av >= threshold) & m & ret.reindex_like(av).notna()
    if cooldown > 0:
        prior = (av >= threshold).astype(float).shift(1).rolling(
            cooldown, min_periods=1
        ).max().fillna(0.0) > 0
        big &= ~prior
    if exclude_days is not None:
        big.loc[big.index.isin(exclude_days)] = False
    ii, jj = np.nonzero(big.to_numpy())
    r = ret.reindex_like(av).to_numpy()[ii, jj]
    ev = pd.DataFrame(
        {
            "bid": av.columns[jj],
            "date": av.index[ii],
            "av": av.to_numpy()[ii, jj],
            "ret": r,
        }
    )
    ev["kind"] = np.select(
        [np.abs(r) <= quiet, r >= move, r <= -move],
        ["quiet", "news_up", "news_down"],
        "mid",
    )
    return ev.sort_values(["date", "bid"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 決算期
# ---------------------------------------------------------------------------


def results_season(days: pd.DatetimeIndex) -> pd.Series:
    """各営業日がどの四半期決算の開示期間に入るか（入らなければ NaN）。

    SEBI LODR Reg. 33: 四半期決算は四半期末から 45 日以内、年度末（3 月期）は 60 日以内に開示。
    期間は「四半期末 + ``RESULTS_START_LAG`` 日 〜 期限」。2020 年（コロナ）は期限が延長されたので
    期間外の発表がありうる点に注意。

    Args:
        days (pd.DatetimeIndex): 営業日。

    Returns:
        pd.Series: ``days`` を index とする四半期末の ``YYYYMM``（float、期間外は NaN）。

    Examples:
        >>> d = pd.DatetimeIndex(["2021-04-05", "2021-04-12", "2021-05-28", "2021-06-05", "2021-08-10"])
        >>> results_season(d).tolist()
        [nan, 202103.0, 202103.0, nan, 202106.0]
    """
    out = pd.Series(np.nan, index=days)
    years = range(days.min().year - 1, days.max().year + 1)
    for y in years:
        for mth, lag in RESULTS_END_LAG.items():
            qend = pd.Timestamp(year=y, month=mth, day=1) + pd.offsets.MonthEnd(0)
            lo = qend + pd.Timedelta(days=RESULTS_START_LAG)
            hi = qend + pd.Timedelta(days=lag)
            out[(days >= lo) & (days <= hi)] = y * 100 + mth
    return out


def first_spike_in_season(
    av: pd.DataFrame,
    member: pd.DataFrame,
    season: pd.Series,
    threshold: float = 5.0,
    exclude_days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """各銘柄・各決算期で、最初に出来高の比が ``threshold``（既定 5 倍、構成銘柄・日の約 4.5%）以上になった日（決算発表の代理）。

    「最初の」日はその日の終値の時点で分かる（期間中の最大日を選ぶと先読みになる）。

    Args:
        av (pd.DataFrame): :func:`abnormal_volume` の出力。
        member (pd.DataFrame): 構成銘柄フラグ。
        season (pd.Series): :func:`results_season` の出力（NaN = 期間外）。
        threshold (float): 急増の閾値（倍）。
        exclude_days (pd.DatetimeIndex | None): 候補から除く日（全体の出来高急増日など）。

    Returns:
        pd.DataFrame: ``bid, date, season, av``。

    Examples:
        >>> d = pd.DatetimeIndex(["2021-04-12", "2021-04-13", "2021-04-14"])
        >>> av = pd.DataFrame({"A": [1.0, 6.0, 7.0], "B": [5.5, 1.0, 9.0]}, index=d)
        >>> first_spike_in_season(av, av > 0, results_season(d))[["bid", "date"]].astype(str).values.tolist()
        [['B', '2021-04-12'], ['A', '2021-04-13']]
    """
    m = member.reindex_like(av).fillna(False).astype(bool)
    s = season.reindex(av.index)
    hit = (av >= threshold) & m
    hit.loc[s.isna().to_numpy()] = False
    if exclude_days is not None:
        hit.loc[hit.index.isin(exclude_days)] = False
    ii, jj = np.nonzero(hit.to_numpy())
    ev = pd.DataFrame(
        {
            "bid": av.columns[jj],
            "date": av.index[ii],
            "season": s.to_numpy()[ii].astype(int),
            "av": av.to_numpy()[ii, jj],
        }
    )
    ev = ev.sort_values("date").drop_duplicates(["bid", "season"])
    return ev.sort_values(["date", "bid"]).reset_index(drop=True)


def first_spike_outside_season(
    av: pd.DataFrame,
    member: pd.DataFrame,
    season: pd.Series,
    threshold: float = 5.0,
    exclude_days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """対照群: 決算期間の外で、各銘柄・各「期間外の区間」の最初の出来高急増日。

    Args:
        av (pd.DataFrame): :func:`abnormal_volume` の出力。
        member (pd.DataFrame): 構成銘柄フラグ。
        season (pd.Series): :func:`results_season` の出力。
        threshold (float): 急増の閾値。
        exclude_days (pd.DatetimeIndex | None): 候補から除く日。

    Returns:
        pd.DataFrame: ``bid, date, season（直前の決算期）, av``。

    Examples:
        >>> d = pd.DatetimeIndex(["2021-06-01", "2021-06-02", "2021-06-03"])
        >>> av = pd.DataFrame({"A": [1.0, 6.0, 7.0]}, index=d)
        >>> first_spike_outside_season(av, av > 0, results_season(d))["date"].astype(str).tolist()
        ['2021-06-02']
    """
    s = season.reindex(av.index)
    off = s.isna()
    # 期間外の区間に「直前の決算期 × 10 + 5」の仮ラベルを付ける（最初の期間より前は 5）
    pseudo = (s.ffill().fillna(0.0) * 10 + 5).where(off)
    ev = first_spike_in_season(av, member, pseudo, threshold, exclude_days)
    ev["season"] = (ev["season"] // 10).astype(int)
    return ev


# ---------------------------------------------------------------------------
# 無償増資・分割・株主割当
# ---------------------------------------------------------------------------


def is_simple_ratio(factor: float, max_den: int = 20, tol: float = 1e-4) -> bool:
    """調整係数が小さな整数比（分割・無償増資）かを判定する。株主割当（ライツ）は端数になる。

    Args:
        factor (float): 権利落ち日の調整係数（前日の ``adj/unadj`` ÷ 当日の ``adj/unadj``）。
        max_den (int): 分母の上限。
        tol (float): 許容相対誤差。

    Returns:
        bool: 整数比なら True。

    Examples:
        >>> [is_simple_ratio(x) for x in (0.5, 2 / 3, 0.1, 0.90785, 0.625456)]
        [True, True, True, False, False]
    """
    if not np.isfinite(factor) or factor <= 0:
        return False
    fr = Fraction(float(factor)).limit_denominator(max_den)
    return abs(float(fr) - factor) <= tol * factor and fr.numerator <= max_den


def detect_corporate_actions(
    adj_close: pd.DataFrame,
    unadj_close: pd.DataFrame,
    min_change: float = 0.005,
) -> pd.DataFrame:
    """調整係数 ``adj_close / unadj_close`` が前の値付き日から変わった日（権利落ち日）を検出する。

    係数 ``factor = 前日の比 / 当日の比``（< 1 が分割・無償増資・株主割当、> 1 は併合）。整数比は
    ``bonus_split``、それ以外（< 1）は ``rights``、> 1 は ``consolidation``。

    Args:
        adj_close (pd.DataFrame): 調整済み終値。
        unadj_close (pd.DataFrame): 非調整の終値。
        min_change (float): 比の相対変化の下限。

    Returns:
        pd.DataFrame: ``bid, date, factor, kind``。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=4)
        >>> u = pd.DataFrame({"A": [100.0, 102.0, 51.0, 50.0]}, index=idx)
        >>> a = pd.DataFrame({"A": [50.0, 51.0, 51.0, 50.0]}, index=idx)
        >>> detect_corporate_actions(a, u)[["bid", "factor", "kind"]].values.tolist()
        [['A', 0.5, 'bonus_split']]
    """
    ratio = (adj_close / unadj_close).where(unadj_close > 0)
    prev = ratio.ffill().shift(1)
    factor = prev / ratio
    chg = (factor - 1.0).abs() > min_change
    ii, jj = np.nonzero(chg.to_numpy() & ratio.notna().to_numpy())
    f = factor.to_numpy()[ii, jj]
    ev = pd.DataFrame(
        {"bid": adj_close.columns[jj], "date": adj_close.index[ii], "factor": f}
    )
    simple = np.array([is_simple_ratio(x) for x in f], dtype=bool)
    ev["kind"] = np.select([f > 1, simple], ["consolidation", "bonus_split"], "rights")
    return ev.sort_values(["date", "bid"]).reset_index(drop=True)


def share_growth_after(
    events: pd.DataFrame,
    changes: pd.DataFrame,
    lo_days: int = -5,
    hi_days: int = 120,
) -> pd.Series:
    """各イベント（権利落ち日）の前後 ``lo_days``〜``hi_days`` 暦日の発行済株数の増加率（変化点の積）。

    端数の調整係数（``rights``）には、株主割当のほかに **会社分割（demerger）・特別配当の調整** が混ざる
    （例: Reliance 2023-07 = Jio Financial、ITC 2025-01 = ITC Hotels、Kesoram 2025-03 = セメント事業）。
    株主割当なら割当の後に株数が増え、会社分割では増えないので、これで分ける。割当は権利落ちの後なので
    **事後の値を使う分類** だが、事象の種類（割当か分割か）は権利落ち日より前に公告されている。
    一部払込の株主割当（Reliance 2020、Bharti 2021 など）は別の銘柄コードで上場するので増えない側に入る。

    Args:
        events (pd.DataFrame): ``bid, date``。
        changes (pd.DataFrame): 株数の変化点 ``bid, date, chg``
            （``build_events_ownership_capital.load_share_changes`` + ``attach_bid``）。
        lo_days (int): 窓の始まり（暦日、負は権利落ち日より前）。
        hi_days (int): 窓の終わり（暦日）。

    Returns:
        pd.Series: ``events.index`` を持つ増加率（変化点が無ければ 0）。

    Examples:
        >>> ev = pd.DataFrame({"bid": ["A", "B"], "date": pd.to_datetime(["2020-01-10", "2020-01-10"])})
        >>> ch = pd.DataFrame({"bid": ["A", "A"], "date": pd.to_datetime(["2020-02-01", "2021-01-01"]),
        ...                    "chg": [0.25, 0.5]})
        >>> share_growth_after(ev, ch).round(2).tolist()
        [0.25, 0.0]
    """
    by = {b: g for b, g in changes.groupby("bid")}
    out = []
    for b, d in zip(events["bid"], pd.DatetimeIndex(events["date"])):
        g = by.get(b)
        if g is None:
            out.append(0.0)
            continue
        m = (g["date"] >= d + pd.Timedelta(days=lo_days)) & (
            g["date"] <= d + pd.Timedelta(days=hi_days)
        )
        out.append(float(np.prod(1.0 + g.loc[m, "chg"].to_numpy()) - 1.0))
    return pd.Series(out, index=events.index)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_all(data_root: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """すべてのイベント一覧を作り、構成銘柄のイベントだけを CSV に書き出す。

    Args:
        data_root (Path): ``data`` ディレクトリ。
        out_dir (Path): 出力先（``experiments/event_studies/events``）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → イベント一覧。

    Examples:
        >>> evs = build_all(Path("data"), Path("experiments/event_studies/events"))  # doctest: +SKIP
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from alphaeval.event import load_daily_panel, unclipped_returns

    p = load_daily_panel(data_root, extra_fields=("value",))
    raw = load_raw_price(data_root)
    days = p.days
    raw = {k: v.reindex(index=days, columns=p.ret.columns) for k, v in raw.items()}
    member = p.member

    circ = detect_circuit_hits(
        raw["unadj_close"],
        raw["unadj_high"],
        raw["unadj_low"],
        raw["adj_close"],
        raw["adj_high"],
        raw["adj_low"],
        raw["unadj_volume"],
        raw["exch_int_code"],
    )
    circ["streak"] = circuit_streak(circ, days)
    circ["member"] = (
        member.stack()
        .reindex(pd.MultiIndex.from_arrays([circ["date"], circ["bid"]]))
        .fillna(False)
        .to_numpy()
    )

    av = abnormal_volume(p.extra["value"])
    ret_raw = unclipped_returns(raw["adj_close"])
    mkt_days = market_volume_days(av, member)
    idx_days = index_review_days(days)
    excl = mkt_days.union(idx_days)
    spikes = detect_volume_spikes(av, ret_raw, member, exclude_days=excl)

    season = results_season(days)
    res_in = first_spike_in_season(av, member, season, exclude_days=mkt_days)
    res_out = first_spike_outside_season(av, member, season, exclude_days=excl)

    ca = detect_corporate_actions(raw["adj_close"], raw["unadj_close"])
    # 端数の係数を株主割当（株数が増える）と会社分割など（増えない）に分ける
    import build_events_ownership_capital as boc

    changes = boc.attach_bid(
        boc.load_share_changes(data_root / "turnover_org"),
        sedol_map(load_universe_long(data_root)),
        "date",
    )
    ca["sh_growth"] = share_growth_after(ca, changes)
    ca["subkind"] = np.where(
        ca["kind"] != "rights",
        ca["kind"],
        np.where(
            ca["sh_growth"] > RIGHTS_SHARE_GROWTH, "rights_issue", "demerger_other"
        ),
    )
    ca["member"] = (
        member.stack()
        .reindex(pd.MultiIndex.from_arrays([ca["date"], ca["bid"]]))
        .fillna(False)
        .to_numpy()
    )

    out = {
        "circuit_hits": circ.loc[circ["member"]].drop(columns="member"),
        "volume_spikes": spikes,
        "results_spikes": res_in,
        "offseason_spikes": res_out,
        "corporate_actions": ca.loc[ca["member"]].drop(columns="member"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        d = df.copy()
        d["date"] = pd.DatetimeIndex(d["date"]).strftime("%Y-%m-%d")
        d.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.6g")
        logger.info("%s: %d events", name, len(d))
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。

    Args:
        argv (Sequence[str] | None): 引数（``None`` で ``sys.argv``）。

    Returns:
        argparse.Namespace: ``data_root``, ``out_dir``。

    Examples:
        >>> parse_args([]).out_dir
        PosixPath('experiments/event_studies/events')
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument(
        "--out-dir", type=Path, default=Path("experiments/event_studies/events")
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """イベント一覧を書き出す。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。

    Examples:
        >>> main(["--data-root", "data"])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    build_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
