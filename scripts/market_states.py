"""市場の状態変数（月次）を共有パネル（``build_market_panel.py``）から作る。

``experiments/market_basics/03_state_variables`` で使った定義を関数にしたもの。状態は 2 種類ある。

- **月末に確定する状態**（予測・ルール化に使える）: 月末 :math:`t` までのデータだけで作り、月 :math:`t+1` のリターンの条件に使う。
  ``rv21`` / ``rv63``（市場の実現ボラ）、``avg_corr``（平均ペア相関）、``breadth_200``（200 日線を上回る比率）、
  ``hl52``（52 週高値更新 − 安値更新の比率）、``size_cyc``（EW − CW の 12 か月）、``value_shock``（売買代金ショック）、
  ``bear24``（BM の過去 24 か月累積が負）、``drawdown``（BM の高値からの下落率）。
- **同じ月の状態**（記述用。その月に何が起きていたか）: 月 :math:`t` のリターンと同じ月に観測する。
  ``mkt``（BM リターン）、``size_spread``（EW − CW）、``win_share``（BM に勝った銘柄の比率）、``csd``（横断面 SD）、
  ``top10_minus_rest``（BM 上位 10 銘柄 − それ以外）、``fx``（USD/INR の変化率、正 = INR 安）。

- **マクロの状態**（月末に確定）: Bloomberg の日次系列（``scripts/build_macro.py`` → ``data/macro/daily.pkl``）から
  :func:`macro_states` で作る。金利（インド・米国の水準・傾き・スプレッド）、USDINR・DXY、原油・金・銅、
  VIX・SPX・EM − World、NIFTY のリターンと実現ボラ。海外系列はインドの引けより後に確定するので 1 営業日前の値を使う。

すべて月末の ``DatetimeIndex``。構成銘柄は「月末 :math:`t-1` のユニバース → 月 :math:`t` の営業日」。

Examples:
    ノートブックから::

        from build_market_panel import load_panel
        from market_states import lagged_states, load_macro, macro_states, same_month_states
        panel = load_panel("../../data/market_panel", fields=("ret", "close", "value"))
        lag = lagged_states(panel)
        now = same_month_states(panel, "../../data/fx.csv")
        macro = macro_states(load_macro("../../data/macro/daily.pkl"), trading_days=panel.days)
        states = lag.join(macro)  # どちらも月末 t に確定 → 月 t+1 のリターンの条件に使う
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from build_market_panel import MarketPanel

BM_INDEX = "cw_msci"  # MSCI India プロキシ（大型 + 中型の時価総額加重）


def last_trading_days(days: pd.DatetimeIndex) -> pd.Series:
    """各月の最終営業日。

    Args:
        days (pd.DatetimeIndex): 営業日。

    Returns:
        pd.Series: 月末日付 → その月の最終営業日。

    Examples:
        >>> d = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"])
        >>> last_trading_days(d).dt.strftime("%m-%d").tolist()
        ['01-31', '02-03']
    """
    s = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    s.index = s.index.to_timestamp(how="end").normalize()
    return s


def at_month_end(daily: pd.Series, last_day: pd.Series) -> pd.Series:
    """日次の系列から各月の最終営業日の値を取り、月末日付で返す。

    Args:
        daily (pd.Series): 営業日の系列。
        last_day (pd.Series): :func:`last_trading_days` の出力。

    Returns:
        pd.Series: 月末日付の系列。

    Examples:
        >>> d = pd.to_datetime(["2020-01-30", "2020-01-31"])
        >>> at_month_end(pd.Series([1.0, 2.0], index=d), last_trading_days(d)).tolist()
        [2.0]
    """
    return pd.Series(
        daily.reindex(last_day.to_numpy()).to_numpy(), index=last_day.index
    )


def realized_vol(index_d: pd.Series, last_day: pd.Series, window: int) -> pd.Series:
    """指数の日次リターンの実現ボラ（年率、月末に確定）。

    Args:
        index_d (pd.Series): 指数の日次リターン。
        last_day (pd.Series): 各月の最終営業日。
        window (int): 窓（営業日）。

    Returns:
        pd.Series: 月末 → 年率ボラ。

    Examples:
        >>> rv = realized_vol(panel.daily_index["cw_imi"], last_trading_days(panel.days), 63)  # doctest: +SKIP
    """
    rv = index_d.rolling(window, min_periods=int(window * 0.8)).std() * np.sqrt(252)
    return at_month_end(rv, last_day)


def average_pair_correlation(
    ret_d: pd.DataFrame, member_m: pd.DataFrame, last_day: pd.Series, window: int = 63
) -> pd.Series:
    """月末 :math:`t` の構成銘柄の、直近 ``window`` 営業日の平均ペア相関（近似）。

    等ウェイトポートフォリオの分散 / 個別銘柄の標準偏差の平均の 2 乗で近似する（銘柄数が多いときの平均相関）。

    Args:
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        member_m (pd.DataFrame): 月末 × 銘柄の真偽値（月末 :math:`t` の構成銘柄）。
        last_day (pd.Series): 各月の最終営業日。
        window (int): 窓（営業日）。

    Returns:
        pd.Series: 月末 → 平均ペア相関。

    Examples:
        >>> rho = average_pair_correlation(ret_d, cap.notna(), last_trading_days(ret_d.index))  # doctest: +SKIP
    """
    days = ret_d.index
    pos = pd.Series(np.arange(len(days)), index=days)
    col = pd.Series(np.arange(ret_d.shape[1]), index=ret_d.columns)
    arr = ret_d.to_numpy()
    out = {}
    for m, d in last_day.items():
        if m not in member_m.index:
            continue
        e = pos[d]
        if e < window:
            continue
        names = member_m.columns[member_m.loc[m].fillna(False).to_numpy(bool)]
        cols = col[names.intersection(ret_d.columns)].to_numpy()
        win = arr[e - window + 1 : e + 1][:, cols]
        win = win[:, np.isfinite(win).sum(axis=0) >= int(window * 0.8)]
        if win.shape[1] < 20:
            continue
        sd = np.nanstd(win, axis=0, ddof=1)
        port = np.nanmean(win, axis=1)
        out[m] = np.var(port, ddof=1) / np.mean(sd) ** 2
    return pd.Series(out, dtype=float)


def breadth_above_ma(
    close_d: pd.DataFrame,
    member_m: pd.DataFrame,
    last_day: pd.Series,
    window: int = 200,
) -> pd.Series:
    """月末 :math:`t` の構成銘柄のうち、終値が ``window`` 日移動平均を上回る比率。

    Args:
        close_d (pd.DataFrame): 営業日 × 銘柄の終値。
        member_m (pd.DataFrame): 月末 × 銘柄の真偽値。
        last_day (pd.Series): 各月の最終営業日。
        window (int): 移動平均の日数。

    Returns:
        pd.Series: 月末 → 比率。

    Examples:
        >>> b = breadth_above_ma(close_d, cap.notna(), last_trading_days(close_d.index))  # doctest: +SKIP
    """
    px = close_d.where(close_d > 0).ffill(limit=5)
    ma = px.rolling(window, min_periods=int(window * 0.9)).mean()
    above = (px > ma).astype(float).where(ma.notna())
    snap = above.reindex(last_day.to_numpy())
    snap.index = last_day.index
    mem = (
        member_m.reindex(index=snap.index, columns=snap.columns)
        .fillna(False)
        .astype(bool)
    )
    s = snap.where(mem)
    return s.mean(axis=1).where(s.notna().sum(axis=1) >= 20)


def high_low_52w(close_d: pd.DataFrame, member_m: pd.DataFrame) -> pd.Series:
    """月 :math:`t` に 52 週高値を更新した銘柄の比率 − 安値を更新した比率（構成銘柄は月末 :math:`t-1`）。

    Args:
        close_d (pd.DataFrame): 営業日 × 銘柄の終値。
        member_m (pd.DataFrame): 月末 × 銘柄の真偽値。

    Returns:
        pd.Series: 月末 → 比率の差。

    Examples:
        >>> hl = high_low_52w(close_d, cap.notna())  # doctest: +SKIP
    """
    px = close_d.where(close_d > 0).ffill(limit=5)
    pmax = px.shift(1).rolling(252, min_periods=200).max()
    pmin = px.shift(1).rolling(252, min_periods=200).min()
    per = px.index.to_period("M")
    hi = (px >= pmax).where(pmax.notna()).astype(float).groupby(per).max()
    lo = (px <= pmin).where(pmin.notna()).astype(float).groupby(per).max()
    for x in (hi, lo):
        x.index = x.index.to_timestamp(how="end").normalize()
    mem = (
        member_m.shift(1)
        .reindex(index=hi.index, columns=hi.columns)
        .fillna(False)
        .astype(bool)
    )
    return hi.where(mem).mean(axis=1) - lo.where(mem).mean(axis=1)


def value_shock(value_d: pd.DataFrame, member_d: pd.DataFrame) -> pd.Series:
    """構成銘柄の合計売買代金（月平均）/ 過去 12 か月平均 の対数。

    Args:
        value_d (pd.DataFrame): 営業日 × 銘柄の売買代金。
        member_d (pd.DataFrame): 営業日 × 銘柄の真偽値（その日の構成銘柄）。

    Returns:
        pd.Series: 月末 → 対数比。

    Examples:
        >>> vs = value_shock(value_d, panel.member_daily("cap").notna())  # doctest: +SKIP
    """
    agg = value_d.where(member_d).sum(axis=1, min_count=20)
    m = agg.groupby(agg.index.to_period("M")).mean()
    m.index = m.index.to_timestamp(how="end").normalize()
    return np.log(m / m.shift(1).rolling(12, min_periods=10).mean())


def lagged_states(panel: MarketPanel) -> pd.DataFrame:
    """月末に確定する状態変数（月 :math:`t+1` のリターンの条件に使う）。

    ``panel`` には日次の ``ret`` / ``close`` / ``value`` が必要。

    Args:
        panel (MarketPanel): 共有パネル。

    Returns:
        pd.DataFrame: 月末 × 状態（``rv21, rv63, avg_corr, breadth_200, hl52, size_cyc, value_shock,
        bear24, drawdown``）。

    Examples:
        >>> st = lagged_states(load_panel(fields=("ret", "close", "value")))  # doctest: +SKIP
    """
    ret_d, close_d, value_d = (panel.daily[k] for k in ("ret", "close", "value"))
    member_m = panel.monthly["cap"].notna()
    last_day = last_trading_days(panel.days)
    idx_d, idx_m = panel.daily_index, panel.monthly_index
    out = pd.DataFrame(index=last_day.index)
    out["rv21"] = realized_vol(idx_d[BM_INDEX], last_day, 21)
    out["rv63"] = realized_vol(idx_d[BM_INDEX], last_day, 63)
    out["avg_corr"] = average_pair_correlation(ret_d, member_m, last_day)
    out["breadth_200"] = breadth_above_ma(close_d, member_m, last_day)
    out["hl52"] = high_low_52w(close_d, member_m)
    spread = np.log1p(idx_m["ew_imi"]) - np.log1p(idx_m["cw_imi"])
    out["size_cyc"] = spread.rolling(12, min_periods=12).sum()
    out["value_shock"] = value_shock(value_d, panel.member_daily("cap").notna())
    lbm = np.log1p(idx_m[BM_INDEX])
    out["bear24"] = (
        (lbm.rolling(24, min_periods=24).sum() < 0)
        .astype(float)
        .where(lbm.rolling(24).count() == 24)
    )
    level = lbm.cumsum()
    out["drawdown"] = np.expm1(level - level.cummax())
    return out


def same_month_states(
    panel: MarketPanel, fx_path: str | Path | None = None
) -> pd.DataFrame:
    """同じ月に観測する市場の状態（記述用）。

    Args:
        panel (MarketPanel): 共有パネル（月次のみ使う）。
        fx_path (str | Path | None): ``data/fx.csv``（1 USD あたり INR、``yyyymm, rate``）。``None`` なら ``fx`` を作らない。

    Returns:
        pd.DataFrame: 月末 × 状態（``mkt, size_spread, win_share, csd, top10_minus_rest, fx``）。

    Examples:
        >>> now = same_month_states(panel, "data/fx.csv")  # doctest: +SKIP
    """
    cap, drtn, size = panel.monthly["cap"], panel.monthly["drtn"], panel.monthly["size"]
    idx_m = panel.monthly_index
    prev_cap = cap.shift(1)
    r = drtn.where(prev_cap.notna())
    out = pd.DataFrame(index=idx_m.index)
    out["mkt"] = idx_m[BM_INDEX]
    out["size_spread"] = idx_m["ew_imi"] - idx_m["cw_imi"]
    out["win_share"] = (
        r.gt(out["mkt"], axis=0).astype(float).where(r.notna()).mean(axis=1)
    )

    def clipped_sd(row: pd.Series) -> float:
        x = row.dropna()
        if len(x) < 20:
            return np.nan
        lo, hi = x.quantile([0.01, 0.99])
        return float(x.clip(lo, hi).std())

    out["csd"] = r.apply(clipped_sd, axis=1)
    bm_cap = prev_cap.where(size.shift(1).isin([1, 2]))
    rank = bm_cap.rank(axis=1, ascending=False)
    top = r.where(rank <= 10)
    rest = r.where((rank > 10) & bm_cap.notna())
    w_top, w_rest = bm_cap.where(top.notna()), bm_cap.where(rest.notna())
    out["top10_minus_rest"] = (top * w_top).sum(axis=1) / w_top.sum(axis=1) - (
        rest * w_rest
    ).sum(axis=1) / w_rest.sum(axis=1)
    if fx_path is not None:
        fx = pd.read_csv(fx_path)
        fx = fx[fx["currency"] == "INR"]
        s = pd.Series(
            fx["rate"].to_numpy(),
            index=pd.to_datetime(fx["yyyymm"].astype(str), format="%Y%m")
            + pd.offsets.MonthEnd(0),
        )
        out["fx"] = s.pct_change().reindex(out.index)
    return out


# ---------------------------------------------------------------------------
# マクロ（Bloomberg の日次系列、``scripts/build_macro.py`` の ``data/macro/daily.pkl``）
# ---------------------------------------------------------------------------

#: 引けがインドの引け（IST 15:30）より前に確定する系列の接頭辞。それ以外（米国債・為替・コモディティ・
#: 米国や MSCI の指数・VIX）は同じ日付でもインドの引けより後に確定するため、``global_lag`` 営業日だけずらして使う。
INDIA_TIME_PREFIXES: tuple[str, ...] = ("gind", "nifty", "sensex")

#: インドの取引日を推定するのに使う系列（どちらかの値が前の行から変わった平日 = 取引日）。
INDIA_SESSION_SERIES: tuple[str, ...] = ("nifty", "sensex")

#: 月末の値として認める最終観測日の古さ（暦日）。これより古い観測しかない月は NaN。
MAX_STALE_DAYS = 10

#: NIFTY の実現ボラの窓（取引日）と最低観測数。
NIFTY_RV_WINDOW = 21
NIFTY_RV_MIN_OBS = 17

MACRO_STATE_COLUMNS: tuple[str, ...] = (
    "in_yld",
    "in_slope",
    "in_us_spread",
    "d_in_yld",
    "d_us10y",
    "us_slope",
    "usdinr_1m",
    "dxy_1m",
    "brent_1m",
    "oil_curve",
    "cu_au_1m",
    "gold_1m",
    "vix",
    "d_vix",
    "spx_1m",
    "em_world_1m",
    "nifty_1m",
    "nifty_rv21",
)


def load_macro(path: str | Path = Path("data") / "macro" / "daily.pkl") -> pd.DataFrame:
    """``build_macro.py`` が作った日次のマクロ系列を読む。

    Args:
        path (str | Path): ``data/macro/daily.pkl``。

    Returns:
        pd.DataFrame: 日付（平日 + インドの特別取引日の週末）× 系列 ID（``gind5yr``, ``usgg10yr``, ``usdinr``,
        ``co1``, ``spx``, ``m1ef`` …）の float。値の無い日は NaN。

    Examples:
        >>> daily = load_macro("data/macro/daily.pkl")  # doctest: +SKIP
        >>> daily["usdinr"].tail()  # doctest: +SKIP
    """
    daily = pd.read_pickle(path)
    if not isinstance(daily.index, pd.DatetimeIndex):
        raise TypeError(f"{path}: index が DatetimeIndex ではありません")
    return daily.sort_index().astype(float)


def drop_weekend_copies(daily: pd.DataFrame) -> pd.DataFrame:
    """暦日の系列から、前の行と全列が同じ（前日の値で埋めただけの）土日の行を除く。

    Bloomberg の暦日エクスポートは土日を前日の値で埋めている。値が変わった土日の行はインドの特別取引日
    （予算発表日・ディワリのムフラット取引など）なので残す。平日の祝日の行（前日の値のコピー）はそのまま残す。
    判定は前の行との比較だけなので、後の日付のデータには依存しない。

    Args:
        daily (pd.DataFrame): 日付 × 系列。NaN 同士は同じ値とみなす。

    Returns:
        pd.DataFrame: 土日のコピー行を除いたもの。

    Examples:
        >>> idx = pd.to_datetime(["2015-02-27", "2015-02-28", "2015-03-01", "2015-03-02"])
        >>> df = pd.DataFrame({"nifty": [1.0, 2.0, 2.0, 3.0]}, index=idx)
        >>> drop_weekend_copies(df).index.strftime("%m-%d").tolist()
        ['02-27', '02-28', '03-02']
    """
    daily = daily.sort_index()
    prev = daily.shift(1)
    same = (daily.eq(prev) | (daily.isna() & prev.isna())).all(axis=1)
    same.iloc[:1] = False
    weekend = daily.index.dayofweek >= 5
    return daily[~(same.to_numpy() & weekend)]


def india_trading_days(daily: pd.DataFrame) -> pd.DatetimeIndex:
    """マクロ系列からインドの取引日（平日）を推定する。

    ``nifty`` か ``sensex`` の値が前の行から変わった **平日** を取引日とする。平日の祝日（前日の値のコピー）は
    除かれる。土日の特別取引日（予算発表日・ムフラット取引）は、評価に使う月次リターンの営業日カレンダー
    （``data/market_panel``）に入っていないので除く（月末の基準日にしない）。

    Args:
        daily (pd.DataFrame): 日付 × 系列（``nifty`` / ``sensex`` の少なくとも一方を含む）。

    Returns:
        pd.DatetimeIndex: 推定した取引日。

    Examples:
        >>> idx = pd.to_datetime(["2015-02-26", "2015-02-27", "2015-02-28", "2015-03-02", "2015-03-03"])
        >>> df = pd.DataFrame({"nifty": [1.0, 2.0, 3.0, 4.0, 4.0]}, index=idx)
        >>> india_trading_days(df).strftime("%m-%d").tolist()
        ['02-26', '02-27', '03-02']
    """
    cols = [c for c in INDIA_SESSION_SERIES if c in daily.columns]
    if not cols:
        raise KeyError(f"取引日の推定に {INDIA_SESSION_SERIES} のどれかが必要です")
    daily = daily.sort_index()
    changed = pd.Series(False, index=daily.index)
    for c in cols:
        s = daily[c]
        prev = s.ffill().shift(1)
        changed |= s.notna() & (s.ne(prev) | prev.isna())
    days = daily.index[changed.to_numpy()]
    return days[days.dayofweek < 5]


def india_calendar(
    daily: pd.DataFrame, trading_days: pd.DatetimeIndex | None = None
) -> pd.DatetimeIndex:
    """月末の基準日を決めるインドの取引日カレンダー。

    ``trading_days``（評価に使う営業日。``data/market_panel`` の日次指数の index など）があればそれを使い、
    その範囲外の期間だけ :func:`india_trading_days` の推定で補う。無ければ推定だけを使う。

    Args:
        daily (pd.DataFrame): 日付 × 系列（:func:`india_trading_days` に渡す）。
        trading_days (pd.DatetimeIndex | None): 評価用の営業日カレンダー。

    Returns:
        pd.DatetimeIndex: 取引日（昇順、重複なし）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-27", "2020-02-07")
        >>> df = pd.DataFrame({"nifty": np.arange(len(idx), dtype=float)}, index=idx)
        >>> cal = pd.to_datetime(["2020-01-30", "2020-01-31"])
        >>> india_calendar(df, cal).strftime("%m-%d").tolist()[:4]
        ['01-27', '01-28', '01-29', '01-30']
    """
    derived = india_trading_days(daily)
    if trading_days is None or len(trading_days) == 0:
        return derived
    cal = pd.DatetimeIndex(trading_days).sort_values().unique()
    extra = derived[(derived < cal[0]) | (derived > cal[-1])]
    return cal.union(extra)


def reference_days(
    data_days: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex | None = None,
    complete_only: bool = True,
) -> pd.Series:
    """各月の基準日 :math:`L_m`（その月の最終取引日）を、月末日付 → 日付の Series で返す。

    ``calendar`` のうちデータの期間（``data_days`` の最初〜最後）に入る日だけを使う。``complete_only`` なら、
    データの最終日がその月の最終平日より前（月の途中でデータが切れている）の最終月は除く。

    Args:
        data_days (pd.DatetimeIndex): データの日付。
        calendar (pd.DatetimeIndex | None): 取引日カレンダー（``None`` なら ``data_days`` 自体）。
        complete_only (bool): 途中で切れている最終月を除くか。

    Returns:
        pd.Series: 月末（:func:`last_trading_days` と同じ）→ :math:`L_m`。

    Examples:
        >>> data = pd.bdate_range("2018-03-01", "2018-04-30")
        >>> cal = data.drop(pd.to_datetime(["2018-03-29", "2018-03-30"]))  # 3/29, 3/30 は休場
        >>> reference_days(data, cal).dt.strftime("%m-%d").tolist()
        ['03-28', '04-30']
    """
    data_days = pd.DatetimeIndex(data_days).sort_values()
    cal = data_days if calendar is None else pd.DatetimeIndex(calendar).sort_values()
    if len(data_days) == 0:
        return pd.Series(dtype="datetime64[ns]")
    cal = cal[(cal >= data_days[0]) & (cal <= data_days[-1])]
    ref = last_trading_days(cal)
    if complete_only and len(ref):
        me = ref.index[-1]
        last_weekday = me - pd.Timedelta(days=max(me.dayofweek - 4, 0))
        if data_days[-1] < last_weekday:
            ref = ref.iloc[:-1]
    return ref


def month_end_values(
    daily: pd.DataFrame | pd.Series,
    lag: int = 0,
    max_stale_days: int = MAX_STALE_DAYS,
    complete_only: bool = True,
    ref: pd.Series | None = None,
) -> pd.DataFrame:
    """各月の基準日（の ``lag`` 営業日前）以前で最後の有効値を、月末日付で取る。

    月 :math:`m` の基準日 :math:`L_m` は ``ref``（:func:`reference_days`。インドの最終取引日）。``ref`` が無ければ
    ``daily`` の index のうちその月の最後の日付。``lag > 0`` なら :math:`L_m - \\text{lag}` 営業日を基準日にする
    （インドの引けより後に確定する海外系列用）。各列について基準日以前の最後の非 NaN 値を取り、その観測日が
    基準日から ``max_stale_days`` 暦日より古ければ NaN。

    Args:
        daily (pd.DataFrame | pd.Series): 日付 × 系列（``DatetimeIndex``）。
        lag (int): 基準日を何営業日前にずらすか。
        max_stale_days (int): 有効とみなす観測の古さの上限（暦日）。
        complete_only (bool): ``ref`` が無いとき、途中で切れている最終月を除くか。
        ref (pd.Series | None): 月末日付 → 基準日 :math:`L_m`。

    Returns:
        pd.DataFrame: 月末（``to_timestamp(how="end").normalize()``、:func:`last_trading_days` と同じ）× 系列。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-27", "2020-02-28"])
        >>> s = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]}, index=idx)
        >>> month_end_values(s)["x"].tolist()
        [2.0, 3.0]
        >>> month_end_values(s, lag=1)["x"].tolist()
        [1.0, 3.0]
        >>> me = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> ref = pd.Series(pd.to_datetime(["2020-01-30", "2020-02-28"]), index=me)
        >>> month_end_values(s, ref=ref)["x"].tolist()
        [1.0, 3.0]
    """
    frame = daily.to_frame() if isinstance(daily, pd.Series) else daily
    frame = frame.sort_index()
    if ref is None:
        ref = reference_days(frame.index, complete_only=complete_only)
    cutoff = pd.DatetimeIndex(ref.to_numpy())
    if lag:
        cutoff = cutoff - pd.offsets.BDay(lag)
    out = pd.DataFrame(index=ref.index, columns=frame.columns, dtype=float)
    for c in frame.columns:
        s = frame[c].dropna()
        if s.empty:
            continue
        pos = s.index.searchsorted(cutoff, side="right") - 1
        safe = np.clip(pos, 0, None)
        age = cutoff - s.index[safe]
        ok = (pos >= 0) & (age <= pd.Timedelta(days=max_stale_days))
        out[c] = np.where(ok, s.to_numpy(dtype=float)[safe], np.nan)
    return out


def _is_india_time(col: str) -> bool:
    """系列 ID がインドの引けまでに確定する系列か。

    Args:
        col (str): 系列 ID。

    Returns:
        bool: :data:`INDIA_TIME_PREFIXES` のどれかで始まれば ``True``。

    Examples:
        >>> _is_india_time("gind5yr"), _is_india_time("usgg10yr")
        (True, False)
    """
    return col.startswith(INDIA_TIME_PREFIXES)


def macro_reference_days(
    daily: pd.DataFrame,
    trading_days: pd.DatetimeIndex | None = None,
    complete_only: bool = True,
) -> pd.Series:
    """マクロ系列の月末の基準日 :math:`L_m`（インドの最終取引日）。

    Args:
        daily (pd.DataFrame): :func:`load_macro` の出力（土日のコピー行はここで除く）。
        trading_days (pd.DatetimeIndex | None): 評価用の営業日カレンダー（:func:`india_calendar`）。
        complete_only (bool): 途中で切れている最終月を除くか。

    Returns:
        pd.Series: 月末日付 → :math:`L_m`。

    Examples:
        >>> ref = macro_reference_days(load_macro(), panel.days)  # doctest: +SKIP
    """
    daily = drop_weekend_copies(daily)
    cal = india_calendar(daily, trading_days)
    return reference_days(daily.index, cal, complete_only=complete_only)


def macro_month_end(
    daily: pd.DataFrame,
    global_lag: int = 1,
    complete_only: bool = True,
    trading_days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """日次マクロ系列を月末に揃える（インド時間の系列は :math:`L_m`、海外系列は :math:`L_m` の ``global_lag`` 営業日前）。

    :math:`L_m` はインドの最終取引日（:func:`macro_reference_days`）。Bloomberg の行は平日の祝日も含むので、
    行の日付をそのまま基準日にすると、月末の平日がインドの祝日のとき海外系列の基準日がインドの最終取引日
    以降になり、月 :math:`t+1` のリターン期間に入った海外の引けを使ってしまう。

    Args:
        daily (pd.DataFrame): :func:`load_macro` の出力（暦日のままでもよい。土日のコピー行はここで除く）。
        global_lag (int): 海外系列の基準日を何営業日前にするか。``0`` なら同じ日（数時間の先読みを許す）。
        complete_only (bool): 途中で切れている最終月を除くか。
        trading_days (pd.DatetimeIndex | None): 評価用の営業日カレンダー（``None`` ならマクロ系列から推定）。

    Returns:
        pd.DataFrame: 月末 × 系列の水準。

    Examples:
        >>> m = macro_month_end(load_macro(), trading_days=panel.days)  # doctest: +SKIP
    """
    daily = drop_weekend_copies(daily)
    ref = macro_reference_days(daily, trading_days, complete_only=complete_only)
    india = [c for c in daily.columns if _is_india_time(c)]
    other = [c for c in daily.columns if not _is_india_time(c)]
    parts = [
        month_end_values(daily[india], 0, ref=ref),
        month_end_values(daily[other], global_lag, ref=ref),
    ]
    return pd.concat(parts, axis=1)[list(daily.columns)]


def trading_day_returns(level: pd.Series) -> pd.Series:
    """指数の日次対数リターン（前日と同じ値の行 = 休場日のコピーは除く）。

    Args:
        level (pd.Series): 指数の水準（日付 index）。

    Returns:
        pd.Series: 値が変わった日の対数リターン（休場日を挟んだ場合は休場前の値からのリターン）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
        >>> r = trading_day_returns(pd.Series([100.0, 100.0, 110.0, 99.0], index=idx))
        >>> r.index.strftime("%m-%d").tolist()
        ['01-03', '01-06']
    """
    s = level.dropna()
    s = s[s.ne(s.shift(1))]
    return np.log(s).diff().dropna()


def macro_states(
    daily: pd.DataFrame,
    india_tenor: str = "5yr",
    global_lag: int = 1,
    complete_only: bool = True,
    trading_days: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """マクロの状態変数（月末 :math:`t` に確定、月 :math:`t+1` のリターンの条件に使う）。

    index は :func:`lagged_states` と同じ月末日付。基準日 :math:`L_t` は月 :math:`t` のインドの最終取引日
    （``trading_days`` = 評価用の営業日カレンダー。``None`` ならマクロ系列の NIFTY / SENSEX から推定）。
    インド時間の系列（``gind*``, ``nifty``, ``sensex``）は :math:`L_t` 以前、海外系列（米国債・USDINR・DXY・
    コモディティ・SPX・VIX・MSCI）は :math:`L_t` の ``global_lag`` 営業日前以前の観測だけで作る
    （海外の引けはインドの引けより後なので、同じ日付の値は :math:`L_t` のインドの引け時点では未知）。
    カレンダーに無い土日の特別取引日（2015-02-28 の予算発表日など）が月末にあっても、その月の値には入らない
    （翌月の変化に入る）。「1M 変化」は月末 :math:`t` と :math:`t-1` の値の差（どちらも同じ規則で取った値）。

    | 状態 | 定義 | 単位 |
    | --- | --- | --- |
    | ``in_yld`` | インド国債利回り（``gind{india_tenor}``）の水準 | % |
    | ``in_slope`` | インド ``gind{india_tenor}`` − ``gind3m`` | %pt |
    | ``in_us_spread`` | インド ``gind{india_tenor}`` − 米国 ``usgg{india_tenor}`` | %pt |
    | ``d_in_yld`` | ``in_yld`` の 1M 変化 | %pt |
    | ``d_us10y`` | 米国 10 年 ``usgg10yr`` の 1M 変化 | %pt |
    | ``us_slope`` | 米国 ``usgg10yr`` − ``usgg3m`` | %pt |
    | ``usdinr_1m`` | USDINR の 1M 変化率（正 = INR 安。``same_month_states`` の ``fx`` と同じ向き） | 小数 |
    | ``dxy_1m`` | DXY の 1M 変化率（正 = ドル高） | 小数 |
    | ``brent_1m`` | ブレント第 3 限月 ``co3`` の 1M 対数変化（下の注を参照） | 対数 |
    | ``oil_curve`` | ``co1 / co3 − 1``（正 = バックワーデーション） | 小数 |
    | ``cu_au_1m`` | 銅 / 金 比（``hg1 / gc1``）の 1M 対数変化（正 = 景気敏感） | 対数 |
    | ``gold_1m`` | 金第 1 限月 ``gc1`` の 1M 対数リターン | 対数 |
    | ``vix`` | VIX の水準 | pt |
    | ``d_vix`` | VIX の 1M 変化 | pt |
    | ``spx_1m`` | S&P 500 の 1M リターン | 小数 |
    | ``em_world_1m`` | MSCI EM NR − MSCI World NR の 1M リターン差（USD 建て） | 小数 |
    | ``nifty_1m`` | NIFTY 50 の 1M リターン（価格指数、INR 建て） | 小数 |
    | ``nifty_rv21`` | NIFTY の直近 21 取引日の日次対数リターンの標準偏差 × √252（休場日のコピーは除く） | 年率、小数 |

    **原油の限月の注**: ブレント先物の期近は月末の最終営業日に満了し、ジェネリック ``co1`` / ``co3`` はその翌日に
    次の限月へ移る。月末の基準日（満了の 1〜2 営業日前）でサンプリングすると、1M 変化には必ず限月の乗り換え
    （ロール）が 1 回入り、純粋な同一限月の価格変化にはならない。ロールの段差は期近ほど大きい
    （2017 年以降、月初営業日の日次リターンの WTI 第 3 限月との差は ``co1`` で平均 1.7%、``co3`` で 0.9%、
    他の日は 0.4% 前後）ので、``brent_1m`` は ``co3`` で作る。それでも隣り合う限月の差（期先のカレンダー
    スプレッド）が混ざる。``oil_curve`` の ``co1`` は満了直前の限月。``gc1`` / ``hg1`` もロールを含むが、
    金・銅のキャリーは小さい。

    ``india_tenor`` の既定が ``"5yr"`` なのは、現在の ``macro.xlsx`` の ``GIND10YR`` が原油（``CL1``）の値で
    壊れているため（``build_macro.py`` が重複を検出して NaN にしている）。取り直したら ``"10yr"`` を渡す。
    指定した年限の系列が無い・全期間 NaN のときは ``ValueError``。

    Args:
        daily (pd.DataFrame): :func:`load_macro` の出力。
        india_tenor (str): インド国債の長期側の年限（``"5yr"``, ``"10yr"``, ``"20yr"`` …）。米国側も同じ年限を使う。
        global_lag (int): 海外系列の基準日を何営業日前にするか（``0`` で同日、先読み数時間を許す）。
        complete_only (bool): 途中で切れている最終月を除くか。
        trading_days (pd.DatetimeIndex | None): 評価用の営業日カレンダー（``load_panel(...).days`` など）。
            範囲外の期間はマクロ系列からの推定で補う。

    Returns:
        pd.DataFrame: 月末 × :data:`MACRO_STATE_COLUMNS`。

    Raises:
        ValueError: ``gind{india_tenor}`` / ``usgg{india_tenor}`` が無い、または全期間 NaN のとき。

    Examples:
        >>> st = macro_states(load_macro("data/macro/daily.pkl"), trading_days=panel.days)  # doctest: +SKIP
        >>> st[["in_yld", "vix"]].tail()  # doctest: +SKIP
    """
    for c in (f"gind{india_tenor}", f"usgg{india_tenor}"):
        if c not in daily.columns or daily[c].isna().all():
            raise ValueError(
                f"{c} が無いか全期間 NaN です（india_tenor={india_tenor!r}）。"
                "build_macro.py の series.csv の note を確認してください"
            )
    daily = drop_weekend_copies(daily)
    ref = macro_reference_days(daily, trading_days, complete_only=complete_only)
    m = macro_month_end(
        daily,
        global_lag=global_lag,
        complete_only=complete_only,
        trading_days=trading_days,
    )
    in_long, us_long = m[f"gind{india_tenor}"], m[f"usgg{india_tenor}"]
    out = pd.DataFrame(index=m.index)
    out["in_yld"] = in_long
    out["in_slope"] = in_long - m["gind3m"]
    out["in_us_spread"] = in_long - us_long
    out["d_in_yld"] = in_long.diff()
    out["d_us10y"] = m["usgg10yr"].diff()
    out["us_slope"] = m["usgg10yr"] - m["usgg3m"]
    out["usdinr_1m"] = m["usdinr"].pct_change(fill_method=None)
    out["dxy_1m"] = m["dxy"].pct_change(fill_method=None)
    out["brent_1m"] = np.log(m["co3"]).diff()
    out["oil_curve"] = m["co1"] / m["co3"] - 1
    out["cu_au_1m"] = np.log(m["hg1"] / m["gc1"]).diff()
    out["gold_1m"] = np.log(m["gc1"]).diff()
    out["vix"] = m["vix"]
    out["d_vix"] = m["vix"].diff()
    out["spx_1m"] = m["spx"].pct_change(fill_method=None)
    out["em_world_1m"] = m["m1ef"].pct_change(fill_method=None) - m["m1wo"].pct_change(
        fill_method=None
    )
    out["nifty_1m"] = m["nifty"].pct_change(fill_method=None)
    r = trading_day_returns(daily["nifty"])
    rv = r.rolling(NIFTY_RV_WINDOW, min_periods=NIFTY_RV_MIN_OBS).std() * np.sqrt(252)
    out["nifty_rv21"] = month_end_values(rv, ref=ref).iloc[:, 0]
    return out[list(MACRO_STATE_COLUMNS)]
