"""``scripts/build_macro.py`` と ``scripts/market_states.py`` のマクロ部分のテスト。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_module(name: str) -> ModuleType:
    """スクリプトをモジュールとして読み込む。

    Args:
        name (str): ``scripts/`` 内のファイル名（拡張子なし）。

    Returns:
        ModuleType: 読み込んだモジュール。
    """
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load_module("market_states")
bm = _load_module("build_macro")

ALL_IDS = (
    "gind3m",
    "gind5yr",
    "usgg3m",
    "usgg5yr",
    "usgg10yr",
    "usdinr",
    "dxy",
    "co1",
    "co3",
    "hg1",
    "gc1",
    "vix",
    "spx",
    "m1ef",
    "m1wo",
    "nifty",
)


def _calendar_frame(
    start: str, end: str, values: dict[str, np.ndarray] | None = None
) -> pd.DataFrame:
    """暦日（土日を含む）の合成データを作り、土日は金曜の値で埋める（Bloomberg と同じ形）。

    Args:
        start (str): 開始日。
        end (str): 終了日。
        values (dict[str, np.ndarray] | None): 平日の値（列 → 平日数の配列）。無い列は 100 + 平日番号。

    Returns:
        pd.DataFrame: 暦日 × :data:`ALL_IDS`。
    """
    days = pd.date_range(start, end, freq="D")
    wd = days[days.dayofweek < 5]
    base = pd.DataFrame(index=wd)
    for i, c in enumerate(ALL_IDS):
        if values and c in values:
            base[c] = values[c]
        else:
            base[c] = 100.0 + i + np.arange(len(wd), dtype=float)
    return base.reindex(days).ffill()


INDIA_IDS = tuple(c for c in ALL_IDS if c.startswith(("gind", "nifty")))


def _india_holiday(daily: pd.DataFrame, day: str) -> pd.DataFrame:
    """平日 ``day`` をインドの休場日にする（インド時間の系列を前の行の値のコピーにする。海外系列は動く）。

    Args:
        daily (pd.DataFrame): 暦日 × 系列。
        day (str): 休場にする平日。

    Returns:
        pd.DataFrame: 変更したコピー。土日の行も休場日の値で埋め直す。
    """
    out = daily.copy()
    d = pd.Timestamp(day)
    prev = out.index[out.index.get_loc(d) - 1]
    cols = list(INDIA_IDS)
    out.loc[d, cols] = out.loc[prev, cols].to_numpy()
    nxt = d + pd.Timedelta(days=1)
    while nxt in out.index and nxt.dayofweek >= 5:
        out.loc[nxt, cols] = out.loc[d, cols].to_numpy()
        nxt += pd.Timedelta(days=1)
    return out


def _weekend_session(daily: pd.DataFrame, day: str, jump: float) -> pd.DataFrame:
    """土日 ``day`` にインドの特別取引日を入れる（インド時間の系列だけ ``jump`` 倍）。

    Args:
        daily (pd.DataFrame): 暦日 × 系列。
        day (str): 土曜か日曜。
        jump (float): その日のインド時間の系列の倍率。

    Returns:
        pd.DataFrame: 変更したコピー（同じ週末の後の日も同じ値で埋める）。
    """
    out = daily.copy()
    d = pd.Timestamp(day)
    assert d.dayofweek >= 5
    cols = list(INDIA_IDS)
    out.loc[d, cols] = out.loc[d, cols].to_numpy() * jump
    nxt = d + pd.Timedelta(days=1)
    while nxt in out.index and nxt.dayofweek >= 5:
        out.loc[nxt, cols] = out.loc[d, cols].to_numpy()
        nxt += pd.Timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# build_macro
# ---------------------------------------------------------------------------


def test_series_id() -> None:
    """ティッカーから小文字の系列 ID を作る。"""
    assert bm.series_id("GIND10YR Index") == "gind10yr"
    assert bm.series_id("USDINR Curncy") == "usdinr"
    assert bm.series_id("SCO1 Comdty") == "sco1"


def test_read_macro_xlsx(tmp_path: Path) -> None:
    """ヘッダー 4 行 + 列名の xlsx を読み、``#N/A N/A`` を NaN にする。

    Args:
        tmp_path (Path): pytest の一時ディレクトリ。
    """
    header = [
        [None, "Rates", "FX"],
        [None, "India 10Y", "USD-INR"],
        [None, "GIND10YR Index", "USDINR Curncy"],
        [None, "PX_LAST", "PX_LAST"],
        ["date", "GIND10YR Index__PX_LAST", "USDINR Curncy__PX_LAST"],
    ]
    body = [
        [pd.Timestamp("2020-01-03"), 6.5, 71.0],
        [pd.Timestamp("2020-01-04"), "#N/A N/A", 71.0],
    ]
    path = tmp_path / "m.xlsx"
    pd.DataFrame(header + body).to_excel(
        path, sheet_name="data", header=False, index=False
    )
    daily, meta = bm.read_macro_xlsx(path)
    assert list(daily.columns) == ["gind10yr", "usdinr"]
    assert daily.dtypes.eq(float).all()
    assert np.isnan(daily.loc["2020-01-04", "gind10yr"])
    assert meta.set_index("id").loc["usdinr", "ticker"] == "USDINR Curncy"
    assert meta.set_index("id").loc["gind10yr", "category"] == "Rates"


def test_mask_stale_runs_keeps_first_rows_of_run() -> None:
    """連続 ``max_run`` 行までは残し、``max_run + 1`` 行目以降を NaN にする。NaN は連続を切る。"""
    df = pd.DataFrame({"x": [1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, np.nan, 2.0, 3.0]})
    out = bm.mask_stale_runs(df, max_run=3)["x"]
    assert out.iloc[:5].tolist() == [1.0, 1.0, 2.0, 2.0, 2.0]
    assert out.iloc[5:8].isna().all()
    assert out.iloc[8:].tolist() == [2.0, 3.0]


def test_mask_stale_runs_is_causal() -> None:
    """途中で切ったデータの結果が、全期間の結果の同じ部分と一致する（後のデータで過去の NaN が変わらない）。"""
    rng = np.random.default_rng(3)
    x = np.repeat(rng.normal(size=40), rng.integers(1, 8, size=40))
    df = pd.DataFrame({"x": x})
    full = bm.mask_stale_runs(df, max_run=4)
    assert full["x"].isna().any()
    for k in range(1, len(df) + 1):
        pd.testing.assert_frame_equal(
            bm.mask_stale_runs(df.iloc[:k], max_run=4), full.iloc[:k]
        )


def test_clean_daily_is_causal() -> None:
    """土日の除外と張り付きの NaN は、データを途中で切っても切る前の行で変わらない。"""
    rng = np.random.default_rng(4)
    days = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    wd = days[days.dayofweek < 5]
    stale = np.repeat(rng.normal(size=20), 13)[: len(wd)]
    stale = np.concatenate([stale, np.full(len(wd) - len(stale), 1.0)])
    base = pd.DataFrame(
        {"gind20yr": stale, "usdinr": 70 + rng.normal(size=len(wd)).cumsum()}, index=wd
    )
    base.iloc[100:140, 0] = 7.0  # 40 行の張り付き
    raw = base.reindex(days).ffill()
    full, _ = bm.clean_daily(raw, known_duplicates={}, series_notes={})
    assert full["gind20yr"].isna().any()
    for t in pd.date_range("2020-02-29", "2020-12-31", freq="M"):
        part, _ = bm.clean_daily(
            raw[raw.index <= t], known_duplicates={}, series_notes={}
        )
        pd.testing.assert_frame_equal(part, full[full.index <= t])


def test_find_duplicate_columns_and_clean_daily_masks_known_duplicate() -> None:
    """既知の組（gind10yr, cl1）が一致したときは gind10yr を全期間 NaN にする。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    a = rng.normal(size=300).cumsum() + 100
    df = pd.DataFrame(
        {"gind10yr": a, "cl1": a, "usdinr": rng.normal(size=300) + 70}, index=idx
    )
    pairs = bm.find_duplicate_columns(df)
    assert [(p[0], p[1]) for p in pairs] == [("gind10yr", "cl1")]
    clean, notes = bm.clean_daily(df)
    assert clean["gind10yr"].isna().all()
    assert clean["cl1"].notna().all()
    assert "CL1" in notes["gind10yr"]


def test_clean_daily_keeps_repulled_series() -> None:
    """取り直して cl1 と一致しなくなった gind10yr は NaN にせず、``india_tenor="10yr"`` で使える。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "gind10yr": 7 + rng.normal(0, 0.01, 300).cumsum(),
            "cl1": 60 + rng.normal(size=300).cumsum(),
        },
        index=idx,
    )
    clean, notes = bm.clean_daily(df)
    assert clean["gind10yr"].notna().all()
    assert "gind10yr" not in notes


def test_clean_daily_unknown_duplicate_is_noted_not_masked() -> None:
    """既知でない重複は注記だけ（NaN にはしない）。``broken`` を渡せば一致に関係なく NaN にできる。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    a = np.arange(300.0)
    df = pd.DataFrame({"spx": a, "sox": a, "vix": np.sin(a)}, index=idx)
    clean, notes = bm.clean_daily(df, series_notes={})
    assert clean.notna().all().all()
    assert "sox" in notes["spx"] and "spx" in notes["sox"]
    clean, notes = bm.clean_daily(df, broken={"vix": "test"}, series_notes={})
    assert clean["vix"].isna().all() and "test" in notes["vix"]


def test_clean_daily_series_notes() -> None:
    """:data:`SERIES_NOTES` の注記は、その系列があるときだけ ``notes`` に入る。"""
    idx = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({"gind1yr": np.arange(10.0)}, index=idx)
    _, notes = bm.clean_daily(df)
    assert "疑わしい" in notes["gind1yr"]
    assert "gind20yr" not in notes


# ---------------------------------------------------------------------------
# market_states: 月末サンプリング
# ---------------------------------------------------------------------------


def test_drop_weekend_copies_keeps_special_sessions() -> None:
    """値の変わった土日（特別取引日）は残し、前日のコピーの土日は除く。"""
    # 2015-02-28（土）は予算発表日の特別取引: 値が変わっているので残す
    idx = pd.to_datetime(["2015-02-27", "2015-02-28", "2015-03-01", "2015-03-02"])
    df = pd.DataFrame({"nifty": [1.0, 2.0, 2.0, 3.0], "spx": [5.0] * 4}, index=idx)
    out = ms.drop_weekend_copies(df)
    assert list(out.index.strftime("%Y-%m-%d")) == [
        "2015-02-27",
        "2015-02-28",
        "2015-03-02",
    ]


def test_drop_weekend_copies_treats_nan_as_equal() -> None:
    """NaN 同士は同じ値とみなす。"""
    idx = pd.to_datetime(["2020-01-03", "2020-01-04"])  # 金, 土
    df = pd.DataFrame({"a": [1.0, 1.0], "b": [np.nan, np.nan]}, index=idx)
    assert len(ms.drop_weekend_copies(df)) == 1


def test_india_trading_days_excludes_holidays_and_weekend_sessions() -> None:
    """平日の休場（コピー）と土日の特別取引日は取引日に入らない。"""
    daily = _calendar_frame("2018-03-01", "2018-04-30")
    daily = _india_holiday(daily, "2018-03-29")
    daily = _india_holiday(daily, "2018-03-30")
    daily = _weekend_session(daily, "2018-03-31", 1.05)
    days = ms.india_trading_days(ms.drop_weekend_copies(daily))
    assert pd.Timestamp("2018-03-28") in days
    for d in ("2018-03-29", "2018-03-30", "2018-03-31"):
        assert pd.Timestamp(d) not in days
    assert (days.dayofweek < 5).all()


def test_india_calendar_extends_given_calendar() -> None:
    """与えたカレンダーの範囲外は推定で補い、範囲内は与えたカレンダーを使う。"""
    daily = _calendar_frame("2020-01-01", "2020-03-31")
    given = pd.bdate_range("2020-01-01", "2020-02-14").drop(pd.Timestamp("2020-01-31"))
    cal = ms.india_calendar(daily, given)
    assert pd.Timestamp("2020-01-31") not in cal  # 範囲内は与えたカレンダー
    assert pd.Timestamp("2020-03-31") in cal  # 範囲外は推定
    assert ms.india_calendar(daily).equals(ms.india_trading_days(daily))


def test_month_end_weekend_month_end_uses_friday() -> None:
    """月末が日曜なら金曜の値を取る。"""
    # 2020-05-31 は日曜: 月末値は 5/29（金）の値
    daily = ms.drop_weekend_copies(_calendar_frame("2020-04-01", "2020-06-30"))
    m = ms.month_end_values(daily[["nifty"]])
    assert m.index.tolist() == list(
        pd.to_datetime(["2020-04-30", "2020-05-31", "2020-06-30"])
    )
    assert m.loc["2020-05-31", "nifty"] == daily.loc["2020-05-29", "nifty"]


def test_month_end_holiday_and_nan_use_last_valid() -> None:
    """最終営業日が欠損なら、それ以前の最後の有効値を取る。"""
    idx = pd.bdate_range("2021-01-01", "2021-02-26")
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    s["2021-01-29"] = np.nan  # 1 月の最終営業日が欠損（休場）
    m = ms.month_end_values(s.to_frame("x"))
    assert m.loc["2021-01-31", "x"] == s["2021-01-28"]
    assert m.loc["2021-02-28", "x"] == s["2021-02-26"]


def test_month_end_stale_limit() -> None:
    """``max_stale_days`` より古い観測しか無い月は NaN。"""
    idx = pd.bdate_range("2021-01-01", "2021-03-31")
    s = pd.Series(1.0, index=idx)
    s["2021-02-01":] = np.nan  # 2 月以降は値が無い
    m = ms.month_end_values(s.to_frame("x"), max_stale_days=10)
    assert m.loc["2021-01-31", "x"] == 1.0
    assert m.loc["2021-02-28":, "x"].isna().all()


def test_month_end_lag_uses_previous_business_day() -> None:
    """``lag=1`` なら基準日の 1 営業日前以前の値を取る。"""
    idx = pd.to_datetime(["2020-01-29", "2020-01-30", "2020-01-31", "2020-02-28"])
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    m = ms.month_end_values(df, lag=1)
    assert m.loc["2020-01-31", "x"] == 2.0
    # 2/27 の観測は無いので、基準日 2/27 以前の最後の値（1/31、28 日前）は古すぎて NaN
    assert np.isnan(m.loc["2020-02-29", "x"])


def test_month_end_drops_incomplete_last_month() -> None:
    """データが月の途中で切れている最終月は除く（``complete_only``）。"""
    idx = pd.bdate_range("2026-10-01", "2026-11-25")
    df = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)
    m = ms.month_end_values(df)
    assert m.index[-1] == pd.Timestamp("2026-10-31")
    m2 = ms.month_end_values(df, complete_only=False)
    assert m2.index[-1] == pd.Timestamp("2026-11-30")


def test_month_end_complete_when_last_weekday_is_friday() -> None:
    """最終平日（金曜）までデータがあれば完結した月とみなす。"""
    # 2020-05-31 は日曜、最終平日は 5/29（金）: 5/29 まであれば完結した月
    idx = pd.bdate_range("2020-05-01", "2020-05-29")
    m = ms.month_end_values(pd.DataFrame({"x": 1.0}, index=idx))
    assert m.index.tolist() == [pd.Timestamp("2020-05-31")]


def test_reference_days_drops_months_after_data() -> None:
    """カレンダーがデータより先まであっても、データの期間外の日は基準日にしない。"""
    data = pd.bdate_range("2020-01-01", "2020-02-14")
    cal = pd.bdate_range("2020-01-01", "2020-03-31")
    ref = ms.reference_days(data, cal)
    assert ref.index.tolist() == [pd.Timestamp("2020-01-31")]
    ref2 = ms.reference_days(data, cal, complete_only=False)
    assert ref2.iloc[-1] == pd.Timestamp("2020-02-14")


def test_macro_month_end_india_vs_global_lag() -> None:
    """インド時間の系列は月末の取引日、海外系列は 1 営業日前の値を取る。"""
    daily = _calendar_frame("2020-01-01", "2020-03-31")
    m = ms.macro_month_end(daily, global_lag=1)
    clean = ms.drop_weekend_copies(daily)
    t = pd.Timestamp("2020-01-31")  # 金曜
    assert m.loc[t, "nifty"] == clean.loc["2020-01-31", "nifty"]
    assert m.loc[t, "gind5yr"] == clean.loc["2020-01-31", "gind5yr"]
    assert m.loc[t, "spx"] == clean.loc["2020-01-30", "spx"]
    assert m.loc[t, "usdinr"] == clean.loc["2020-01-30", "usdinr"]
    m0 = ms.macro_month_end(daily, global_lag=0)
    assert m0.loc[t, "spx"] == clean.loc["2020-01-31", "spx"]


@pytest.mark.parametrize("given_calendar", [False, True])
def test_macro_month_end_indian_holiday_at_month_end(given_calendar: bool) -> None:
    """月末の平日がインドの休場なら、基準日はインドの最終取引日（海外系列はその 1 営業日前）。

    2018-03: 3/29（木）・3/30（金）がインドの休場、最終取引日は 3/28（水）。海外系列は 3/27 の値で、
    3/28 以降（月 :math:`t+1` のリターン期間に入る海外の引け）を使わない。

    Args:
        given_calendar (bool): 評価用カレンダーを渡すか（``False`` なら推定）。
    """
    daily = _calendar_frame("2018-02-01", "2018-04-30")
    daily = _india_holiday(daily, "2018-03-29")
    daily = _india_holiday(daily, "2018-03-30")
    cal = None
    if given_calendar:
        cal = pd.bdate_range("2018-02-01", "2018-04-30").drop(
            pd.to_datetime(["2018-03-29", "2018-03-30"])
        )
    m = ms.macro_month_end(daily, global_lag=1, trading_days=cal)
    t = pd.Timestamp("2018-03-31")
    assert m.loc[t, "nifty"] == daily.loc["2018-03-28", "nifty"]
    assert m.loc[t, "spx"] == daily.loc["2018-03-27", "spx"]
    assert m.loc[t, "usdinr"] == daily.loc["2018-03-27", "usdinr"]
    ref = ms.macro_reference_days(daily, cal)
    assert ref[t] == pd.Timestamp("2018-03-28")


@pytest.mark.parametrize("given_calendar", [False, True])
def test_macro_month_end_saturday_session_goes_to_next_month(
    given_calendar: bool,
) -> None:
    """カレンダーに無い月末の土曜の特別取引（2015-02-28 の予算発表日）は、その月の値に入れない。

    2 月の NIFTY は 2/27（金）の値。土曜の動きは 3 月の ``nifty_1m`` に入る。

    Args:
        given_calendar (bool): 評価用カレンダーを渡すか（``False`` なら推定）。
    """
    daily = _calendar_frame("2015-01-01", "2015-03-31")
    daily = _weekend_session(daily, "2015-02-28", 1.10)
    cal = pd.bdate_range("2015-01-01", "2015-03-31") if given_calendar else None
    m = ms.macro_month_end(daily, trading_days=cal)
    feb, mar = pd.Timestamp("2015-02-28"), pd.Timestamp("2015-03-31")
    assert m.loc[feb, "nifty"] == daily.loc["2015-02-27", "nifty"]
    st = ms.macro_states(daily, trading_days=cal)
    assert st.loc[mar, "nifty_1m"] == pytest.approx(
        daily.loc["2015-03-31", "nifty"] / daily.loc["2015-02-27", "nifty"] - 1
    )


# ---------------------------------------------------------------------------
# market_states: 状態変数の定義
# ---------------------------------------------------------------------------


def _states_input(
    holidays: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """乱数の日次データと、その月末値（:func:`macro_month_end`）を作る。

    Args:
        holidays (bool): 月末のインドの休場（2019-03-29, 2020-06-30）と月末の土曜の特別取引
            （2019-11-30）を入れるか。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (暦日の日次データ, 月末 × 系列)。
    """
    rng = np.random.default_rng(1)
    days = pd.date_range("2019-01-01", "2020-12-31", freq="D")
    n = int((days.dayofweek < 5).sum())
    values = {c: np.exp(rng.normal(0, 0.01, n).cumsum()) * 100 for c in ALL_IDS}
    for c in ("gind3m", "gind5yr", "usgg3m", "usgg5yr", "usgg10yr"):
        values[c] = 5 + rng.normal(0, 0.02, n).cumsum()
    daily = _calendar_frame("2019-01-01", "2020-12-31", values)
    if holidays:
        daily = _india_holiday(daily, "2019-03-29")
        daily = _india_holiday(daily, "2020-06-30")
        daily = _weekend_session(daily, "2019-11-30", 1.02)
    return daily, ms.macro_month_end(daily)


def test_macro_states_definitions() -> None:
    """各状態が月末値から定義どおりに計算される。"""
    daily, m = _states_input()
    st = ms.macro_states(daily)
    assert list(st.columns) == list(ms.MACRO_STATE_COLUMNS)
    assert st.index.equals(m.index)
    t, p = pd.Timestamp("2020-06-30"), pd.Timestamp("2020-05-31")
    r = st.loc[t]
    assert r["in_yld"] == pytest.approx(m.loc[t, "gind5yr"])
    assert r["in_slope"] == pytest.approx(m.loc[t, "gind5yr"] - m.loc[t, "gind3m"])
    assert r["in_us_spread"] == pytest.approx(m.loc[t, "gind5yr"] - m.loc[t, "usgg5yr"])
    assert r["d_in_yld"] == pytest.approx(m.loc[t, "gind5yr"] - m.loc[p, "gind5yr"])
    assert r["d_us10y"] == pytest.approx(m.loc[t, "usgg10yr"] - m.loc[p, "usgg10yr"])
    assert r["us_slope"] == pytest.approx(m.loc[t, "usgg10yr"] - m.loc[t, "usgg3m"])
    assert r["usdinr_1m"] == pytest.approx(m.loc[t, "usdinr"] / m.loc[p, "usdinr"] - 1)
    assert r["dxy_1m"] == pytest.approx(m.loc[t, "dxy"] / m.loc[p, "dxy"] - 1)
    assert r["brent_1m"] == pytest.approx(np.log(m.loc[t, "co3"] / m.loc[p, "co3"]))
    assert r["oil_curve"] == pytest.approx(m.loc[t, "co1"] / m.loc[t, "co3"] - 1)
    cu_au = m["hg1"] / m["gc1"]
    assert r["cu_au_1m"] == pytest.approx(np.log(cu_au[t] / cu_au[p]))
    assert r["gold_1m"] == pytest.approx(np.log(m.loc[t, "gc1"] / m.loc[p, "gc1"]))
    assert r["vix"] == pytest.approx(m.loc[t, "vix"])
    assert r["d_vix"] == pytest.approx(m.loc[t, "vix"] - m.loc[p, "vix"])
    assert r["spx_1m"] == pytest.approx(m.loc[t, "spx"] / m.loc[p, "spx"] - 1)
    em = m.loc[t, "m1ef"] / m.loc[p, "m1ef"] - m.loc[t, "m1wo"] / m.loc[p, "m1wo"]
    assert r["em_world_1m"] == pytest.approx(em)
    assert r["nifty_1m"] == pytest.approx(m.loc[t, "nifty"] / m.loc[p, "nifty"] - 1)


def test_usdinr_positive_means_inr_weaker() -> None:
    """USDINR が上がる（INR 安）と ``usdinr_1m`` が大きくなる。"""
    daily, _ = _states_input()
    daily = daily.copy()
    daily.loc["2020-06-15":, "usdinr"] = daily.loc["2020-06-15":, "usdinr"] * 1.1
    st = ms.macro_states(daily)
    base = ms.macro_states(_states_input()[0])
    assert st.loc["2020-06-30", "usdinr_1m"] > base.loc["2020-06-30", "usdinr_1m"]


def test_nifty_rv21_skips_holiday_copies() -> None:
    """NIFTY の実現ボラは休場日のコピー（リターン 0）を除いて計算する。"""
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    rng = np.random.default_rng(2)
    nifty = pd.Series(np.exp(rng.normal(0, 0.01, len(days)).cumsum()) * 1e4, index=days)
    nifty.iloc[10] = nifty.iloc[9]  # 平日の休場（前日のコピー）
    daily = _calendar_frame("2020-01-01", "2020-03-31")
    daily["nifty"] = nifty.reindex(daily.index).ffill()
    st = ms.macro_states(daily)
    r = np.log(nifty.drop(nifty.index[10])).diff().dropna()
    expected = r[r.index <= "2020-03-31"].iloc[-21:].std() * np.sqrt(252)
    assert st.loc["2020-03-31", "nifty_rv21"] == pytest.approx(expected)


@pytest.mark.parametrize("holidays", [False, True])
def test_macro_states_no_lookahead(holidays: bool) -> None:
    """月末 t までで切ったデータの状態が、全期間の状態と一致する（休場・特別取引日ありでも）。

    Args:
        holidays (bool): 月末の休場と土曜の特別取引を入れるか。
    """
    daily, _ = _states_input(holidays)
    cal = ms.india_trading_days(ms.drop_weekend_copies(daily))
    full = ms.macro_states(daily, trading_days=cal)
    for t in full.index[1:]:
        part = ms.macro_states(
            daily[daily.index <= t], complete_only=False, trading_days=cal
        )
        pd.testing.assert_series_equal(part.loc[t], full.loc[t])


@pytest.mark.parametrize("holidays", [False, True])
def test_macro_states_future_shock_does_not_leak(holidays: bool) -> None:
    """インドの最終取引日より後の値を変えても、その月までの状態は変わらない。

    休場ありのとき 2020-06 の最終取引日は 6/29 なので、6/30 以降（海外系列は 6/29 以降）を変える。

    Args:
        holidays (bool): 月末の休場と土曜の特別取引を入れるか。
    """
    daily, _ = _states_input(holidays)
    cut = "2020-06-30" if holidays else "2020-07-01"
    shocked = daily.copy()
    india = list(INDIA_IDS)
    other = [c for c in daily.columns if c not in india]
    shocked.loc[cut:, india] *= 3.0
    last_india = pd.Timestamp("2020-06-29" if holidays else "2020-06-30")
    shocked.loc[last_india:, other] *= 3.0
    # 休場日の値も変わるので、取引日は元のデータ（評価用カレンダーに相当）で固定する
    cal = ms.india_trading_days(ms.drop_weekend_copies(daily))
    a = ms.macro_states(daily, trading_days=cal)
    b = ms.macro_states(shocked, trading_days=cal)
    pd.testing.assert_frame_equal(a.loc[:"2020-06-30"], b.loc[:"2020-06-30"])
    assert not np.allclose(a.loc["2020-07-31"], b.loc["2020-07-31"], equal_nan=True)


def test_macro_states_tenor_argument() -> None:
    """``india_tenor`` でインド・米国の長期側の年限を切り替える。"""
    daily, m = _states_input()
    daily = daily.assign(gind10yr=daily["gind5yr"] + 1.0)
    st = ms.macro_states(daily, india_tenor="10yr")
    t = pd.Timestamp("2020-06-30")
    assert st.loc[t, "in_yld"] == pytest.approx(m.loc[t, "gind5yr"] + 1.0)
    assert st.loc[t, "in_us_spread"] == pytest.approx(
        m.loc[t, "gind5yr"] + 1.0 - m.loc[t, "usgg10yr"]
    )


def test_macro_states_raises_when_tenor_all_nan() -> None:
    """指定した年限の系列が全期間 NaN（取り込みミスで NaN にした gind10yr など）ならエラー。"""
    daily, _ = _states_input()
    with pytest.raises(ValueError, match="gind10yr"):
        ms.macro_states(daily.assign(gind10yr=np.nan), india_tenor="10yr")
    with pytest.raises(ValueError, match="gind20yr"):
        ms.macro_states(daily, india_tenor="20yr")
