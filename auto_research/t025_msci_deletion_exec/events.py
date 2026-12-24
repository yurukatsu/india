"""t025 のイベントと日付: MSCI の定期見直しの表を封印つきで読み、売る日・効力発生日・判断日を決める。

- **イベントの表**（``experiments/event_studies/events/``、``scripts/build_events_index_flows.py`` が作る）
  - ``msci_review_events.csv``: 列 ``bid`` / ``known``（見直し月の月末 t）/ ``kind`` / ``from_size`` /
    ``to_size`` / ``date``（効力発生日）/ ``detected``。``kind == "small_del"`` は、月末 t−1 に小型
    （サイズ区分 3）で、月末 t にユニバースの外（0）になった銘柄（小型株指数からの除外）。
  - ``msci_effective_days.csv``: 列 ``known`` / ``effective``（効力発生日）/ ``last_day`` / ``peak`` /
    ``second`` / ``detected`` / ``n_bids``。見直し月ごとに 1 行。
  - どちらも、日付の列のどれかが ``config.DEV_END``（2021-12-31）より後の行は、読み込んだ直後に捨てる
    （封印。日付が欠損の行も、封印の内側と確かめられないので捨てる）。
- **営業日**: ``data.daily("ret")`` の日のうち、日次リターンのある銘柄が ``MIN_NAMES``（50）以上の日。
- **日付**（見直し月 t ごと）
  - ``T``: 効力発生日以前の最後の営業日。
  - ``S``: ``T`` の ``SELL_LAG``（9）営業日前。MSCI の発表を ``T`` の 10 営業日前の米国の引け後と見て、
    その後で最初のインドの取引日。
  - ``d_t``: 月末 t 以前の最後の営業日（判断日）。``d_prev``: 月末 t−1 以前の最後の営業日（前月の判断日）。
  - ``T1``: ``T`` の翌営業日（診断 (b) の買いの日）。
  - ``apply``: ``S > d_prev`` のときだけ、早めの売りを当てる。

Examples:
    >>> import pandas as pd
    >>> days = pd.bdate_range("2020-05-01", "2020-05-29")
    >>> cal = review_calendar(pd.Series({pd.Timestamp("2020-05-31"): pd.Timestamp("2020-05-28")}), days)
    >>> cal.loc["2020-05-31", "S"]
    Timestamp('2020-05-15 00:00:00')
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from auto_research.common import config

#: イベントの表の置き場所
EVENTS_DIR: Path = config.ROOT / "experiments" / "event_studies" / "events"
#: 見直しのイベント（銘柄ごと）
REVIEW_CSV: Path = EVENTS_DIR / "msci_review_events.csv"
#: 見直し月ごとの効力発生日
EFFECTIVE_CSV: Path = EVENTS_DIR / "msci_effective_days.csv"
#: イベントの表の日付の列
REVIEW_DATE_COLS: tuple[str, ...] = ("known", "date")
#: 効力発生日の表の日付の列
EFFECTIVE_DATE_COLS: tuple[str, ...] = ("known", "effective", "last_day")
#: 営業日と見なす、日次リターンのある銘柄数の下限
MIN_NAMES: int = 50
#: 本命の売りの日: 効力発生日 T の何営業日前か（T−9 = T−10 の米国の引け後の発表の、次のインドの取引日）
SELL_LAG: int = 9
#: 診断 (a) の売りの日（T−5）
DIAG_SELL_LAG: int = 5
#: MSCI の定期見直しの月
REVIEW_MONTHS: tuple[int, ...] = (2, 5, 8, 11)


def load_sealed_csv(
    path: Path,
    date_cols: tuple[str, ...],
    end: pd.Timestamp = config.DEV_END,
) -> pd.DataFrame:
    """CSV を日付の列を解釈して読み、日付のどれかが ``end`` より後の行（と日付が欠損の行）を捨てる。

    Args:
        path (Path): CSV のパス。
        date_cols (tuple[str, ...]): 日付として読む列。
        end (pd.Timestamp): 残す最後の日付（既定は開発期間の終わり 2021-12-31）。

    Returns:
        pd.DataFrame: すべての日付の列が ``end`` 以前の行（行番号は振り直す）。

    Examples:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "x.csv"
        >>> _ = p.write_text("known,date\\n2021-11-30,2021-11-25\\n2021-11-30,2022-01-03\\n")
        >>> load_sealed_csv(p, ("known", "date")).shape[0]
        1
    """
    df = pd.read_csv(path, parse_dates=list(date_cols))
    dates = df[list(date_cols)]
    late = (dates > end).any(axis=1)
    missing = dates.isna().any(axis=1)
    return df.loc[~late & ~missing].reset_index(drop=True)


def load_events(
    end: pd.Timestamp = config.DEV_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """見直しのイベントの表と効力発生日の表を、封印つきで読む。

    Args:
        end (pd.Timestamp): 残す最後の日付（既定は ``config.DEV_END``）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (イベント、効力発生日)。どちらも日付の列はすべて ``end`` 以前。

    Examples:
        >>> rev, eff = load_events()  # doctest: +SKIP
        >>> rev["known"].max() <= config.DEV_END  # doctest: +SKIP
        True
    """
    rev = load_sealed_csv(REVIEW_CSV, REVIEW_DATE_COLS, end)
    eff = load_sealed_csv(EFFECTIVE_CSV, EFFECTIVE_DATE_COLS, end)
    return rev, eff


def trading_days(ret: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.DatetimeIndex:
    """日次リターンのある銘柄が ``min_names`` 以上の日を営業日として返す。

    Args:
        ret (pd.DataFrame): 日 × 銘柄の日次リターン。
        min_names (int): 営業日と見なす銘柄数の下限。

    Returns:
        pd.DatetimeIndex: 営業日（昇順）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01", "2020-01-02"])
        >>> r = pd.DataFrame({"a": [None, 0.01], "b": [None, 0.0]}, index=idx)
        >>> trading_days(r, min_names=2).tolist()
        [Timestamp('2020-01-02 00:00:00')]
    """
    return pd.DatetimeIndex(ret.index[ret.notna().sum(axis=1) >= min_names])


def last_on_or_before(days: pd.DatetimeIndex, when: pd.Timestamp) -> pd.Timestamp:
    """``when`` 以前の最後の営業日を返す（無ければ ``NaT``）。

    Args:
        days (pd.DatetimeIndex): 営業日（昇順）。
        when (pd.Timestamp): 基準の日。

    Returns:
        pd.Timestamp: ``days`` のうち ``when`` 以前で最後の日。

    Examples:
        >>> days = pd.to_datetime(["2020-05-28", "2020-05-29", "2020-06-01"])
        >>> last_on_or_before(pd.DatetimeIndex(days), pd.Timestamp("2020-05-31"))
        Timestamp('2020-05-29 00:00:00')
    """
    k = int(days.searchsorted(when, side="right")) - 1
    return pd.Timestamp(days[k]) if k >= 0 else pd.NaT


def review_calendar(
    effective: pd.Series,
    days: pd.DatetimeIndex,
    lag: int = SELL_LAG,
) -> pd.DataFrame:
    """見直し月 t ごとの日付（``T``・``S``・``d_t``・``d_prev``・``T1``）と、早めの売りを当てるかを返す。

    Args:
        effective (pd.Series): 見直し月の月末 t → 効力発生日。
        days (pd.DatetimeIndex): 営業日（:func:`trading_days`）。
        lag (int): 売りの日 ``S`` を ``T`` の何営業日前にするか（本命 9、診断 (a) は 5）。

    Returns:
        pd.DataFrame: 行 = 見直し月の月末 t（昇順）、列 ``effective``・``T``・``S``・``d_t``・``d_prev``・
        ``T1``（``T`` の翌営業日。データの外なら ``NaT``）・``apply``（``S > d_prev``）。

    Examples:
        >>> days = pd.bdate_range("2020-04-01", "2020-06-05")
        >>> eff = pd.Series({pd.Timestamp("2020-05-31"): pd.Timestamp("2020-05-28")})
        >>> row = review_calendar(eff, days).iloc[0]
        >>> row["T"], row["S"], row["d_t"], row["d_prev"], row["T1"], row["apply"]
        (Timestamp('2020-05-28 00:00:00'), Timestamp('2020-05-15 00:00:00'), Timestamp('2020-05-29 00:00:00'), Timestamp('2020-04-30 00:00:00'), Timestamp('2020-05-29 00:00:00'), True)
    """
    rows = []
    for t, eff_day in effective.sort_index().items():
        t = pd.Timestamp(t)
        k_t = int(days.searchsorted(pd.Timestamp(eff_day), side="right")) - 1
        T = pd.Timestamp(days[k_t]) if k_t >= 0 else pd.NaT
        S = pd.Timestamp(days[k_t - lag]) if k_t - lag >= 0 else pd.NaT
        T1 = pd.Timestamp(days[k_t + 1]) if 0 <= k_t < len(days) - 1 else pd.NaT
        d_t = last_on_or_before(days, t)
        d_prev = last_on_or_before(days, t - pd.offsets.MonthEnd(1))
        ok = bool(pd.notna(S) and pd.notna(d_prev) and S > d_prev)
        rows.append(
            {
                "t": t,
                "effective": pd.Timestamp(eff_day),
                "T": T,
                "S": S,
                "d_t": d_t,
                "d_prev": d_prev,
                "T1": T1,
                "apply": ok,
            }
        )
    out = pd.DataFrame(rows).set_index("t")
    out.index.name = None
    return out


def effective_series(eff: pd.DataFrame) -> pd.Series:
    """効力発生日の表から、見直し月の月末 t → 効力発生日の対応を作る。

    Args:
        eff (pd.DataFrame): :func:`load_events` の効力発生日の表（列 ``known``・``effective``）。

    Returns:
        pd.Series: 月末 t → 効力発生日（t の昇順）。

    Raises:
        ValueError: 同じ月末の行が 2 つ以上あるとき。

    Examples:
        >>> e = pd.DataFrame({"known": pd.to_datetime(["2020-05-31"]), "effective": pd.to_datetime(["2020-05-28"])})
        >>> effective_series(e).tolist()
        [Timestamp('2020-05-28 00:00:00')]
    """
    if eff["known"].duplicated().any():
        raise ValueError("効力発生日の表に、同じ見直し月の行が複数あります")
    s = eff.set_index("known")["effective"].sort_index()
    s.index = pd.DatetimeIndex(s.index) + pd.offsets.MonthEnd(0)
    s.index.name = None
    return s


def proxy_effective_series(
    eff: pd.DataFrame,
    days: pd.DatetimeIndex,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
    months: tuple[int, ...] = REVIEW_MONTHS,
) -> pd.Series:
    """診断 (c) 用: ``(start, end]`` のすべての見直し月 t の効力発生日。表に無い月（2009〜10 年など）は ``d_t``。

    効力発生日の表は 2011 年からしかない。イベントの表を作るスクリプトも、回転率のピークが見つからない月は
    月の最終営業日で代用している。同じ扱いにする。

    Args:
        eff (pd.DataFrame): 効力発生日の表。
        days (pd.DatetimeIndex): 営業日。
        start (pd.Timestamp): この月末より後の見直し月から（既定 2009-01-31、つまり 2009-02 から）。
        end (pd.Timestamp): この月末以前の見直し月まで（既定 2021-12-31）。
        months (tuple[int, ...]): 見直しの月。

    Returns:
        pd.Series: 見直し月の月末 t → 効力発生日（表に無い月は t 以前の最後の営業日）。

    Examples:
        >>> days = pd.bdate_range("2009-01-01", "2009-03-31")
        >>> e = pd.DataFrame({"known": pd.to_datetime([]), "effective": pd.to_datetime([])})
        >>> proxy_effective_series(e, days, end=pd.Timestamp("2009-03-31")).tolist()
        [Timestamp('2009-02-27 00:00:00')]
    """
    known = effective_series(eff)
    ends = pd.date_range(start, end, freq=pd.offsets.MonthEnd())
    ends = ends[(ends > start) & ends.month.isin(list(months))]
    out = {}
    for t in ends:
        out[t] = known.loc[t] if t in known.index else last_on_or_before(days, t)
    return pd.Series(out, dtype="datetime64[ns]").sort_index()
