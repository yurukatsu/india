"""インド特有のパッシブ・運用ルール起因の資金フローのイベントを作る（``experiments/event_studies/01_index_flows``）。

3 種類のイベント表を ``experiments/event_studies/events/`` に CSV で書き出す。

1. **MSCI 定期見直し**（``msci_effective_days.csv`` / ``msci_review_events.csv``）

   - 月次ユニバース（MSCI India IMI プロキシ）の月末 :math:`t` のサイズ区分を前月末と比べ、見直し月
     （2・5・8・11 月）の変化を分類する（:func:`classify_size_changes`）。
     ``std_add``（小型 or 非構成 → 大型・中型 = MSCI India 標準指数への採用）、``std_del``（逆）、
     ``small_add`` / ``small_del``（非構成 ↔ 小型 = 小型株指数だけの出入り）、``large_up`` / ``large_down``
     （中型 ↔ 大型。標準指数の中の移動なので EM 連動資金の売買は生じない＝プラセボ）。
   - 効力発生日（指数ファンドが終値で売買する日）は MSCI が発表時に公表するが、手元に一覧が無いので、
     見直し月の最後の 8 営業日のうち、変化した銘柄の異常回転率の中央値が最大の日を探す
     （:func:`detect_effective_days`）。ピークが弱い（2010 年以前に多い）月は最終営業日で代用し ``detected=False``。
     月末 :math:`t` のユニバースが **効力発生後** の構成であることは、この回転率のピークが月 :math:`t`
     の中にあることで確かめられる。

2. **AMFI の時価総額区分**（``amfi_category_events.csv``）

   - SEBI の 2017-10 の通達で、投信の「大型 = 上位 100 位、中型 = 101〜250 位、小型 = 251 位以下」が
     AMFI の半年ごとの一覧（6 月末・12 月末までの 6 か月平均の **全株式** 時価総額で順位付け、
     1 月・7 月の第 1 週に公表、投信は 1 か月以内に組み替え）で決まるようになった。
   - 全上場銘柄の時価総額は無いので、ユニバース構成銘柄の全株式時価総額（``shares × price``）を
     日次の終値で伸ばし（:func:`daily_full_cap`）、6 か月平均で順位を付ける（:func:`six_month_avg_rank`）。
   - ユニバースに無い大型銘柄（浮動株の少ない公営企業など）があるため、AMFI の 100 位・250 位は手元の順位では
     もっと上になる。報道された境界値（:data:`AMFI_CUTOFFS`）から「手元で何位までが AMFI の大型・中型に当たるか」
     を求め、その間の一覧は時間で線形補間する（:func:`calibrated_thresholds`）。
   - 区分の変化（``S→M`` など）を ``kind`` に、境界のすぐ内側に留まった・届かなかった銘柄を対照
     （``control_*``）として同じ表に入れる（:func:`amfi_category_events`）。2017 年以前は同じ方法で作った
     **プラセボ**（制度が無い期間）。

3. **SEBI の通達**（``sebi_circulars.csv``）: マルチキャップ型の 25 / 25 / 25 規制（2020-09-11 金曜夕方）と
   フレキシキャップ型の新設による実質的な撤回（2020-11-06 金曜夕方）。

Examples:
    全イベントを書き出す::

        uv run python scripts/build_events_index_flows.py

    出力先を変える::

        uv run python scripts/build_events_index_flows.py --out /tmp/events
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("build_events_index_flows")

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUT = Path("experiments") / "event_studies" / "events"
REVIEW_MONTHS: tuple[int, ...] = (2, 5, 8, 11)
#: 効力発生日を回転率から検出できるのは 2011 年以降（それ以前はピークが無い月が多い）。
MSCI_START = "2011-01-01"

#: 報道された AMFI の境界値（6 か月平均の全株式時価総額、億ルピー＝crore）。
#: キーは一覧の基準日（6 月末・12 月末）。``est`` は公表前の証券会社の推計。
AMFI_CUTOFFS: dict[str, tuple[float, float, str]] = {
    "2017-12-31": (
        29304.0,
        8584.0,
        "DSIJ (first AMFI list, Jul-Dec 2017, pub Jan 2018)",
    ),
    "2019-12-31": (27454.0, 8801.0, "Business Standard 2024-06-17 (Jul-Dec 2019)"),
    "2020-06-30": (26677.0, 6955.0, "Business Standard 2020-07-07 (Edelweiss calc)"),
    "2023-12-31": (67000.0, 22000.0, "Business Standard 2024-01-04"),
    "2024-06-30": (84300.0, 27600.0, "Business Today 2024-07-05"),
    "2024-12-31": (100000.0, 33200.0, "Business Today 2025-01-06"),
    "2025-06-30": (91600.0, 30800.0, "Business Today 2025-07-07"),
    "2025-12-31": (105000.0, 34800.0, "Business Standard 2025-12-26 (Nuvama est)"),
    "2026-06-30": (106000.0, 33600.0, "5paisa (Nuvama est)"),
}

#: SEBI の通達（取引時間後に出たので 0 日目は翌営業日）。
SEBI_CIRCULARS: tuple[tuple[str, str, str], ...] = (
    (
        "2020-09-11",
        "multicap_25",
        "SEBI: マルチキャップ型は大・中・小に各 25% 以上（2021-01 まで）",
    ),
    (
        "2020-11-06",
        "flexicap",
        "SEBI: フレキシキャップ型を新設（マルチキャップからの移行を許容＝実質撤回）",
    ),
)

CATEGORY_ORDER = {"L": 1, "M": 2, "S": 3}


# ---------------------------------------------------------------------------
# MSCI 定期見直し
# ---------------------------------------------------------------------------
def classify_size_changes(
    monthly_size: pd.DataFrame,
    months: Sequence[int] = REVIEW_MONTHS,
    start: str | pd.Timestamp = MSCI_START,
) -> pd.DataFrame:
    """月末のサイズ区分の変化を MSCI 見直しのイベントに分類する。

    Args:
        monthly_size (pd.DataFrame): 月末 × 銘柄のサイズ区分（1 大型 / 2 中型 / 3 小型、非構成は NaN）。
        months (Sequence[int]): 見直し月。
        start (str | pd.Timestamp): この日以降の月末だけを使う。

    Returns:
        pd.DataFrame: 列 ``bid`` / ``known``（月末）/ ``kind`` / ``from_size`` / ``to_size``
        （非構成は 0）。``kind`` は ``std_add`` / ``std_del`` / ``small_add`` / ``small_del`` /
        ``large_up`` / ``large_down``。

    Examples:
        >>> idx = pd.to_datetime(["2020-04-30", "2020-05-31"])
        >>> m = pd.DataFrame({"A": [np.nan, 3], "B": [3, 2], "C": [2, 1], "D": [3, np.nan]}, index=idx)
        >>> classify_size_changes(m, start="2020-01-01")[["bid", "kind"]].values.tolist()
        [['A', 'small_add'], ['B', 'std_add'], ['C', 'large_up'], ['D', 'small_del']]
    """
    ms = monthly_size.sort_index()
    prev = ms.shift(1).fillna(0).astype(int)
    cur = ms.fillna(0).astype(int)
    keep = (ms.index >= pd.Timestamp(start)) & ms.index.month.isin(list(months))
    keep[0] = False
    a = prev[keep].stack()
    b = cur[keep].stack()
    df = pd.DataFrame({"from_size": a, "to_size": b})
    df = df[df["from_size"] != df["to_size"]].reset_index()
    df.columns = ["known", "bid", "from_size", "to_size"]
    f, t = df["from_size"], df["to_size"]
    kind = np.select(
        [
            (f == 0) & t.isin([1, 2]),
            (f == 3) & t.isin([1, 2]),
            f.isin([1, 2]) & ((t == 0) | (t == 3)),
            (f == 0) & (t == 3),
            (f == 3) & (t == 0),
            (f == 2) & (t == 1),
            (f == 1) & (t == 2),
        ],
        [
            "std_add",
            "std_add",
            "std_del",
            "small_add",
            "small_del",
            "large_up",
            "large_down",
        ],
        default="other",
    )
    df["kind"] = kind
    df = df[df["kind"] != "other"]
    return (
        df[["bid", "known", "kind", "from_size", "to_size"]]
        .sort_values(["known", "bid"])
        .reset_index(drop=True)
    )


def log_abnormal_turnover(
    turnover: pd.DataFrame, window: int = 60, gap: int = 20, eps: float = 1e-7
) -> pd.DataFrame:
    """回転率の対数比 :math:`\\log(TO_t / \\mathrm{median}(TO_{t-gap-window+1..t-gap}))`。

    Args:
        turnover (pd.DataFrame): 営業日 × 銘柄の回転率。
        window (int): 基準の中央値をとる日数。
        gap (int): 基準の窓を当日から離す日数（見直し前の売買で基準が膨らむのを避ける）。
        eps (float): 0 割り防止。

    Returns:
        pd.DataFrame: 異常回転率（対数）。

    Examples:
        >>> to = pd.DataFrame({"A": [1.0] * 30 + [4.0]})
        >>> round(float(log_abnormal_turnover(to, window=10, gap=5)["A"].iloc[-1]), 3)
        1.386
    """
    base = turnover.rolling(window, min_periods=window // 3).median().shift(gap)
    return np.log((turnover + eps) / (base + eps))


def detect_effective_days(
    abn_turnover: pd.DataFrame,
    events: pd.DataFrame,
    lookback: int = 8,
    min_peak: float = 0.7,
    min_gap: float = 0.3,
) -> pd.DataFrame:
    """見直し月ごとに、効力発生日（指数ファンドの売買が集中する日）を異常回転率のピークで探す。

    Args:
        abn_turnover (pd.DataFrame): :func:`log_abnormal_turnover` の出力（営業日 × 銘柄）。
        events (pd.DataFrame): 列 ``bid`` / ``known``（見直し月の月末）。
        lookback (int): 月の最後の何営業日から探すか。
        min_peak (float): ピーク（変化した銘柄の中央値）の下限。
        min_gap (float): ピークと 2 番目の差の下限。

    Returns:
        pd.DataFrame: 列 ``known`` / ``effective`` / ``last_day`` / ``peak`` / ``second`` /
        ``detected`` / ``n_bids``。検出できない月は ``effective = last_day``。

    Examples:
        >>> days = pd.bdate_range("2020-05-01", "2020-05-29")
        >>> at = pd.DataFrame(0.0, index=days, columns=["A", "B"])
        >>> at.loc["2020-05-27"] = 2.0
        >>> ev = pd.DataFrame({"bid": ["A", "B"], "known": pd.Timestamp("2020-05-31")})
        >>> detect_effective_days(at, ev)[["effective", "detected"]].values.tolist()
        [[Timestamp('2020-05-27 00:00:00'), True]]
    """
    days = abn_turnover.index
    rows = []
    for known, g in events.groupby("known"):
        known = pd.Timestamp(known)
        month_days = days[(days.year == known.year) & (days.month == known.month)]
        if len(month_days) == 0:
            continue
        last = month_days[-lookback:]
        bids = [b for b in g["bid"].unique() if b in abn_turnover.columns]
        med = abn_turnover.loc[last, bids].median(axis=1)
        if med.notna().sum() == 0:
            peak_day, peak, second = month_days[-1], np.nan, np.nan
        else:
            peak_day = med.idxmax()
            peak = float(med.max())
            rest = med.drop(peak_day)
            second = float(rest.max()) if rest.notna().any() else np.nan
        detected = bool(
            np.isfinite(peak)
            and peak >= min_peak
            and (peak - np.nan_to_num(second)) >= min_gap
        )
        rows.append(
            {
                "known": known,
                "effective": peak_day if detected else month_days[-1],
                "last_day": month_days[-1],
                "peak": peak,
                "second": second,
                "detected": detected,
                "n_bids": len(bids),
            }
        )
    return pd.DataFrame(rows)


def msci_review_events(
    monthly_size: pd.DataFrame,
    turnover: pd.DataFrame,
    start: str | pd.Timestamp = MSCI_START,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MSCI 見直しのイベント表と効力発生日の表を作る。

    Args:
        monthly_size (pd.DataFrame): 月末 × 銘柄のサイズ区分。
        turnover (pd.DataFrame): 営業日 × 銘柄の回転率。
        start (str | pd.Timestamp): 開始日。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (イベント ``bid, known, kind, from_size, to_size, date,
        detected``、効力発生日の表)。``date`` は効力発生日（0 日目 = その日の終値までの 1 日）。

    Examples:
        >>> ev, eff = msci_review_events(p.monthly["size"], p.extra["turnover"])  # doctest: +SKIP
    """
    ev = classify_size_changes(monthly_size, start=start)
    eff = detect_effective_days(log_abnormal_turnover(turnover), ev)
    ev = ev.merge(eff[["known", "effective", "detected"]], on="known", how="inner")
    ev = ev.rename(columns={"effective": "date"})
    return ev.reset_index(drop=True), eff


# ---------------------------------------------------------------------------
# AMFI の時価総額区分
# ---------------------------------------------------------------------------
def monthly_full_cap(universe: pd.DataFrame) -> pd.DataFrame:
    """ユニバースから月末の全株式時価総額（億ルピー）を作る。

    ユニバースの ``cap`` は浮動株調整後（USD 百万）なので使わず、``shares``（百万株）× ``price``（ルピー）
    / 10 を全株式時価総額（crore）とする。

    Args:
        universe (pd.DataFrame): 列 ``yyyymm`` / ``bid`` / ``shares`` / ``price``。

    Returns:
        pd.DataFrame: 月末日付 × 銘柄。

    Examples:
        >>> u = pd.DataFrame({"yyyymm": [202001], "bid": ["A"], "shares": [10.0], "price": [100.0]})
        >>> monthly_full_cap(u).iloc[0, 0]
        100.0
    """
    u = universe.assign(full=universe["shares"] * universe["price"] / 10.0)
    w = u.pivot_table(index="yyyymm", columns="bid", values="full")
    w.index = pd.to_datetime(w.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(
        0
    )
    return w.sort_index()


def daily_full_cap(full_m: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """月末の全株式時価総額を日次の終値で伸ばす（前月末の株数 × 当日の終値）。

    前月末に構成銘柄でない日は NaN（株数が分からないため）。

    Args:
        full_m (pd.DataFrame): 月末 × 銘柄の全株式時価総額（:func:`monthly_full_cap`）。
        close (pd.DataFrame): 営業日 × 銘柄の終値（分割調整済み）。

    Returns:
        pd.DataFrame: 営業日 × 銘柄の全株式時価総額。

    Examples:
        >>> days = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-02-04"])
        >>> close = pd.DataFrame({"A": [10.0, 11.0, 12.0]}, index=days)
        >>> fm = pd.DataFrame({"A": [100.0]}, index=pd.to_datetime(["2020-01-31"]))
        >>> daily_full_cap(fm, close)["A"].tolist()
        [nan, 110.0, 120.0]
    """
    month_close = close.groupby(close.index.to_period("M")).last()
    fm = full_m.copy()
    fm.index = fm.index.to_period("M")
    fm = fm.reindex(columns=close.columns)
    per_unit = fm / month_close.reindex(index=fm.index, columns=close.columns)
    prev = per_unit.copy()
    prev.index = prev.index + 1  # 前月末の値を当月に使う
    fac = prev.reindex(close.index.to_period("M"))
    fac.index = close.index
    return close * fac


def list_dates(start: str = "2008-06-30", end: str = "2026-06-30") -> pd.DatetimeIndex:
    """AMFI 型の一覧の基準日（6 月末・12 月末）。

    Args:
        start (str): 最初の基準日。
        end (str): 最後の基準日。

    Returns:
        pd.DatetimeIndex: 基準日。

    Examples:
        >>> list_dates("2019-06-30", "2020-06-30").strftime("%Y-%m-%d").tolist()
        ['2019-06-30', '2019-12-31', '2020-06-30']
    """
    d = pd.date_range(start, end, freq="M")
    return d[d.month.isin([6, 12])]


def six_month_avg_rank(
    dcap: pd.DataFrame, dates: Sequence[pd.Timestamp], min_coverage: float = 0.5
) -> pd.DataFrame:
    """基準日までの 6 か月の平均全株式時価総額と、その降順の順位。

    Args:
        dcap (pd.DataFrame): 営業日 × 銘柄の全株式時価総額。
        dates (Sequence[pd.Timestamp]): 基準日。
        min_coverage (float): 6 か月のうち値のある営業日の割合の下限。

    Returns:
        pd.DataFrame: 列 ``list_date`` / ``bid`` / ``avg_cap`` / ``rank``（1 が最大）/ ``n_ranked``。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", "2020-06-30")
        >>> dcap = pd.DataFrame({"A": 1.0, "B": 2.0}, index=days)
        >>> six_month_avg_rank(dcap, [pd.Timestamp("2020-06-30")])[["bid", "rank"]].values.tolist()
        [['B', 1], ['A', 2]]
    """
    out = []
    for d in dates:
        d = pd.Timestamp(d)
        lo = d - pd.DateOffset(months=6) + pd.Timedelta(days=1)
        win = dcap.loc[lo:d]
        if win.empty:
            continue
        cov = win.notna().mean()
        avg = win.mean()[cov >= min_coverage].dropna().sort_values(ascending=False)
        out.append(
            pd.DataFrame(
                {
                    "list_date": d,
                    "bid": avg.index,
                    "avg_cap": avg.values,
                    "rank": np.arange(1, len(avg) + 1),
                    "n_ranked": len(avg),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def calibrated_thresholds(
    ranks: pd.DataFrame,
    cutoffs: Mapping[str, tuple[float, float, str]] = AMFI_CUTOFFS,
) -> pd.DataFrame:
    """報道された AMFI 境界値から、手元の順位で何位までが大型・中型かを決める。

    境界値のある基準日は「平均時価総額が境界値以上の銘柄数」、無い基準日は前後の値を時間で線形補間
    （範囲外は端の値）する。

    Args:
        ranks (pd.DataFrame): :func:`six_month_avg_rank` の出力。
        cutoffs (Mapping[str, tuple[float, float, str]]): 基準日 → (大型の下限, 中型の下限, 出所)。

    Returns:
        pd.DataFrame: 列 ``list_date`` / ``k_large`` / ``k_mid`` / ``calibrated``（境界値から直接か）。

    Examples:
        >>> r = pd.DataFrame({"list_date": pd.Timestamp("2020-06-30"), "bid": list("ABCD"),
        ...                   "avg_cap": [40.0, 30.0, 20.0, 10.0], "rank": [1, 2, 3, 4]})
        >>> calibrated_thresholds(r, {"2020-06-30": (35.0, 15.0, "x")})[["k_large", "k_mid"]].values.tolist()
        [[1, 3]]
    """
    dates = pd.DatetimeIndex(sorted(ranks["list_date"].unique()))
    known = {}
    for k, (lg, md, _) in cutoffs.items():
        d = pd.Timestamp(k)
        r = ranks[ranks["list_date"] == d]
        if r.empty:
            continue
        known[d] = (int((r["avg_cap"] >= lg).sum()), int((r["avg_cap"] >= md).sum()))
    kd = pd.DatetimeIndex(sorted(known))
    x = kd.asi8.astype(float)
    kl = np.array([known[d][0] for d in kd], float)
    km = np.array([known[d][1] for d in kd], float)
    xs = dates.asi8.astype(float)
    return pd.DataFrame(
        {
            "list_date": dates,
            "k_large": np.rint(np.interp(xs, x, kl)).astype(int),
            "k_mid": np.rint(np.interp(xs, x, km)).astype(int),
            "calibrated": dates.isin(kd),
        }
    )


def amfi_category_events(
    ranks: pd.DataFrame, thresholds: pd.DataFrame, band: int = 20
) -> pd.DataFrame:
    """前回の一覧からの区分変化（と境界付近の対照）をイベントにする。

    区分は ``rank ≤ k_large`` → ``L``、``≤ k_mid`` → ``M``、それ以外 → ``S``。前回・今回の両方で順位が
    ある銘柄だけを使う。対照は「区分が変わらず、今回の順位が境界から ``band`` 位以内」の銘柄:

    - ``control_M_nearL``: 中型のまま、境界のすぐ下（``S→M`` ではなく ``M→L`` の対照）
    - ``control_L_nearM``: 大型のまま、境界のすぐ上（``L→M`` の対照）
    - ``control_S_nearM`` / ``control_M_nearS``: 中型 / 小型の境界で同様

    Args:
        ranks (pd.DataFrame): :func:`six_month_avg_rank` の出力。
        thresholds (pd.DataFrame): :func:`calibrated_thresholds` の出力。
        band (int): 対照とする境界からの順位の幅。

    Returns:
        pd.DataFrame: 列 ``bid`` / ``list_date`` / ``prev_rank`` / ``rank`` / ``from_cat`` / ``to_cat`` /
        ``kind``（``S→M`` / ``M→L`` / ``L→M`` / ``M→S`` / ``control_*``）/ ``k_large`` / ``k_mid``。

    Examples:
        >>> d0, d1 = pd.Timestamp("2020-06-30"), pd.Timestamp("2020-12-31")
        >>> r = pd.DataFrame({"list_date": [d0, d0, d1, d1], "bid": ["A", "B", "B", "A"],
        ...                   "avg_cap": [2, 1, 2, 1], "rank": [1, 2, 1, 2]})
        >>> th = pd.DataFrame({"list_date": [d0, d1], "k_large": [1, 1], "k_mid": [2, 2]})
        >>> amfi_category_events(r, th)[["bid", "kind"]].values.tolist()
        [['A', 'L→M'], ['B', 'M→L']]
    """
    r = ranks.merge(thresholds[["list_date", "k_large", "k_mid"]], on="list_date")
    r["cat"] = np.where(
        r["rank"] <= r["k_large"], "L", np.where(r["rank"] <= r["k_mid"], "M", "S")
    )
    dates = sorted(r["list_date"].unique())
    out = []
    for d0, d1 in pairwise(dates):
        a = r[r["list_date"] == d0].set_index("bid")
        b = r[r["list_date"] == d1].set_index("bid")
        common = a.index.intersection(b.index)
        m = pd.DataFrame(
            {
                "bid": common,
                "list_date": d1,
                "prev_rank": a.loc[common, "rank"].values,
                "rank": b.loc[common, "rank"].values,
                "from_cat": a.loc[common, "cat"].values,
                "to_cat": b.loc[common, "cat"].values,
                "k_large": b.loc[common, "k_large"].values,
                "k_mid": b.loc[common, "k_mid"].values,
            }
        )
        kind = np.where(
            m["from_cat"] != m["to_cat"], m["from_cat"] + "→" + m["to_cat"], ""
        )
        same = m["from_cat"] == m["to_cat"]
        kl, km, rk = m["k_large"], m["k_mid"], m["rank"]
        kind = np.where(
            same & (m["to_cat"] == "M") & (rk <= kl + band), "control_M_nearL", kind
        )
        kind = np.where(
            same & (m["to_cat"] == "L") & (rk > kl - band), "control_L_nearM", kind
        )
        kind = np.where(
            same & (m["to_cat"] == "M") & (rk > km - band), "control_M_nearS", kind
        )
        kind = np.where(
            same & (m["to_cat"] == "S") & (rk <= km + band), "control_S_nearM", kind
        )
        m["kind"] = kind
        out.append(m[m["kind"] != ""])
    ev = pd.concat(out, ignore_index=True)
    return ev.sort_values(["list_date", "kind", "rank"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 暦
# ---------------------------------------------------------------------------
def turn_of_month_flags(
    days: pd.DatetimeIndex, before: int = 1, after: int = 3
) -> pd.Series:
    """月替わり（月の最後の ``before`` 営業日 + 最初の ``after`` 営業日）の印。

    Args:
        days (pd.DatetimeIndex): 営業日。
        before (int): 月末側の営業日数。
        after (int): 月初側の営業日数。

    Returns:
        pd.Series: ``days`` を index とする bool。

    Examples:
        >>> d = pd.bdate_range("2020-01-01", "2020-02-29")
        >>> turn_of_month_flags(d, 1, 2)[lambda s: s].index.strftime("%m-%d").tolist()
        ['01-01', '01-02', '01-31', '02-03', '02-04', '02-28']
    """
    s = pd.Series(np.arange(len(days)), index=days)
    per = days.to_period("M")
    pos_first = s.groupby(per).rank(method="first").astype(int)  # 1 = 月初の営業日
    pos_last = s.groupby(per).rank(method="first", ascending=False).astype(int)
    return (pos_first <= after) | (pos_last <= before)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build(data_root: Path, out: Path) -> dict[str, pd.DataFrame]:
    """全イベント表を作って CSV に書く。

    Args:
        data_root (Path): ``data`` ディレクトリ。
        out (Path): 出力ディレクトリ。

    Returns:
        dict[str, pd.DataFrame]: ファイル名（拡張子なし）→ 表。
    """
    from alphaeval.event import load_daily_panel

    p = load_daily_panel(data_root, extra_fields=("turnover", "close"), raw=False)
    ev, eff = msci_review_events(p.monthly["size"], p.extra["turnover"])
    frames = [
        pd.read_pickle(f)[["yyyymm", "bid", "shares", "price"]]
        for f in sorted((data_root / "universe").glob("*.pkl"))
    ]
    full_m = monthly_full_cap(pd.concat(frames, ignore_index=True))
    dcap = daily_full_cap(full_m, p.extra["close"])
    ranks = six_month_avg_rank(dcap, list_dates())
    th = calibrated_thresholds(ranks)
    amfi = amfi_category_events(ranks, th)
    sebi = pd.DataFrame(SEBI_CIRCULARS, columns=["date", "name", "note"])
    cut = pd.DataFrame(
        [(k, *v) for k, v in AMFI_CUTOFFS.items()],
        columns=["list_date", "large_cutoff_cr", "mid_cutoff_cr", "source"],
    )
    tables = {
        "msci_effective_days": eff,
        "msci_review_events": ev,
        "amfi_thresholds": th,
        "amfi_cutoffs": cut,
        "amfi_category_events": amfi,
        "sebi_circulars": sebi,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        logger.info("wrote %s (%d rows)", out / f"{name}.csv", len(df))
    return tables


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``data_root`` / ``out``。
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    build(args.data_root, args.out)


if __name__ == "__main__":
    main()
