"""個別銘柄のマクロ・ベータ（市場を制御した部分ベータ）を月末ごとに推定し、``data/macro_beta`` と alpha 形式で書き出す。

各月末 :math:`t` に、:math:`t` までのデータだけを使って、週次リターン（インドの水曜終値どうし）の直近
``WINDOW_WEEKS``（104 週、最低 ``MIN_WEEKS`` = 52 週）で次の回帰を銘柄ごとに行う。

.. math::

    r_{i,w} = a_i + b^{mkt}_i \\, r^{mkt}_w + b^{f}_i \\, f_w + e_{i,w}

:math:`r^{mkt}` は ``cw_imi``（MSCI India IMI プロキシの時価総額加重、価格リターン）。:math:`b^f_i` は「市場全体の
動きを除いた後、ファクター :math:`f` にどれだけ余分に反応するか」（市場に対する相対感応度）で、市場自体のマクロ
感応度（例: 市場全体の INR ベータは約 −1）はここに入らない。

ファクター（インドでの経路。週次の変化。``+`` の向き）:

| ファクター | 系列 | 定義 | インドで効く経路 |
| --- | --- | --- | --- |
| ``inr`` | ``usdinr`` | :math:`\\Delta \\log` USDINR（+ = INR 安） | IT・製薬などのドル建て輸出企業は INR 安で増益、原油・部材の輸入企業や外貨建て債務の重い企業（電力・インフラ・航空）は減益。FPI の売りと INR 安は同時に起きやすい |
| ``oil`` | ブレント（``co3``、限月の乗り換えを ``cl3`` で埋めた連続系列） | :math:`\\Delta \\log` ブレント（USD） | インドは原油の 8 割超を輸入。石油販売会社（OMC: 小売価格の転嫁が遅れる）・塗料・航空・タイヤ・化学は原料高で悪化、上流（ONGC・Oil India）は好転 |
| ``oil_inr`` | ``co3`` × ``usdinr`` | ``oil + inr``（INR 建てブレントの対数変化） | インドの輸入企業が実際に払うのは INR 建ての原油価格。原油高と INR 安が重なる局面（2013、2018、2022）が最も効く |
| ``in_rate`` | ``gind5yr`` | インド国債 5 年利回りの変化（%pt。1 = 100bp） | 銀行（保有国債の評価損・預金コスト）、NBFC（調達コスト）、不動産・耐久財（住宅ローン・割賦）に効く。``GIND10YR`` は壊れているので 5 年 |
| ``us_rate`` | ``usgg10yr`` | 米国 10 年利回りの変化（%pt） | 米金利上昇は FPI の資金流出・INR 安・高 PER のグロース株の割引率上昇の経路でインド株に効く |
| ``em`` | ``m1ef`` | :math:`\\Delta \\log` MSCI EM（NR、USD） | FPI のリスク選好の代理。FPI 保有比率の高い銘柄ほど EM と連動しやすいはず（仮説。MSCI EM にはインド自体が約 2 割含まれる点に注意） |
| ``gold`` | ``gc1`` | :math:`\\Delta \\log` 金先物 | インドは世界有数の金の消費国。宝飾（Titan など）と金担保ローン（Muthoot、Manappuram）は金価格で担保価値・在庫評価が変わる |
| ``copper`` | ``hg1`` | :math:`\\Delta \\log` 銅先物 | 非鉄（Hindalco、Vedanta、Hindustan Copper）は LME 価格に連動。世界の景気敏感度の代理でもある |
| ``vix`` | ``vix`` | :math:`\\Delta \\log` VIX | 世界のリスクオフ。FPI 保有の多い銘柄・高ベータ株ほど VIX 上昇で売られやすい |

時点の揃え方（先読みなし）:

- 週の基準日 :math:`a_w` は、木曜〜水曜の週ごとのインドの最終取引日（通常は水曜）。株式の週次リターンは
  :math:`a_{w-1}` の終値 → :math:`a_w` の終値（``data/market_panel_px`` の ``daily_ret`` を複利で累積）。
  週次にするのは、日次では海外市場と取引時間がずれる（非同期取引）ため。
- ファクターの水準は :func:`market_states.month_end_values` で、インド時間の系列（``gind*``）は :math:`a_w` 以前、
  海外系列は :math:`a_w` の ``GLOBAL_LAG``（1）営業日前以前の最後の有効値（10 暦日より古ければ NaN）。海外の引けは
  インドの引けより後なので、同じ日付の値は :math:`a_w` の引け時点では未知。土日のコピー行は
  :func:`market_states.drop_weekend_copies` で除く。
- 月末 :math:`t` の推定には、基準日 :math:`a_w \\le L_t`（月 :math:`t` のインドの最終取引日）の週だけを使う。
- ブレントのジェネリック先物は満了の翌営業日に次の限月へ移り、その日の変化に限月間の価格差（ロール）が入る。
  ``co3``（第 3 限月。期近よりロールの段差が小さい）の日次対数変化のうち、ロール日（:func:`brent_roll_days`）だけを
  WTI 第 3 限月 ``cl3`` の同じ日の変化で置き換えた連続系列を使う（WTI の満了は月の 20 日前後でブレントと重ならない）。
  金・銅（``gc1`` / ``hg1``）もロールを含むが、キャリーが小さいのでそのまま使う。

推定と出力:

- 単変量の部分ベータ（主）: 上の式をファクターごとに推定。標準誤差は OLS の通常の式。
- Dimson 版（副）: :math:`r^{mkt}` と :math:`f` の 1 週ラグを加え、:math:`b^f_0 + b^f_1` を出す（反応の遅い銘柄用）。
- 多変量版（副）: 市場 + ``oil_inr`` 以外の 8 ファクターを同時に入れる（``oil_inr = oil + inr`` は完全な共線）。
- 縮小推定（Vasicek / 経験ベイズ）: 月 :math:`t` の構成銘柄の GICS セクターごとに、事前平均 :math:`m_g`
  （セクター内の生ベータを 1 / 99% で抑えた平均）と事前分散 :math:`\\tau^2_g = \\max(\\mathrm{Var}_g(b) -
  \\overline{se^2_g}, 0)` を推定し、:math:`b^{shr}_i = m_g + w_i (b_i - m_g)`、
  :math:`w_i = \\tau^2_g / (\\tau^2_g + se_i^2)`。構成銘柄が ``MIN_SECTOR_SIZE`` 未満のセクターは全体で 1 つの事前分布。
  :math:`\\mathrm{Var}_g(b) - \\overline{se^2_g}` は月ごとの振れが大きいので、当月を含む直近 ``PRIOR_SMOOTH_MONTHS``
  （12）か月の平均を取ってから 0 で下を抑える（:func:`add_shrinkage`）。多くのファクターでセクター内のベータの
  ばらつきは推定誤差とほぼ同じ大きさで、:math:`w_i` は 0 に近い（セクター平均とほぼ同じ値になる）。
- 株式の週次リターンは週ごとに横断面の 0.5 / 99.5% で抑える（データ誤り対策）。週内の日次リターンに 1 日でも
  欠損があればその週は欠損。窓内の週次リターンの ``MAX_ZERO_SHARE`` 超がちょうど 0（値付かず）の銘柄は推定しない。

出力:

| パス | 内容 |
| --- | --- |
| ``data/macro_beta/factors_weekly.pkl`` | 週の基準日 × (``mkt`` + 9 ファクター) |
| ``data/macro_beta/returns_weekly.pkl`` | 週の基準日 × BID の週次リターン（抑えた後、全銘柄） |
| ``data/macro_beta/uni.pkl`` | index (``date`` = 月末, ``bid``)、列 MultiIndex (``kind``, ``factor``)。``kind`` は ``raw`` / ``se`` / ``t`` / ``shrunk`` / ``weight`` / ``nobs`` / ``bmkt`` / ``dimson`` / ``dimson_se`` / ``dimson_lag_t`` |
| ``data/macro_beta/multi.pkl`` | 同じ形。``kind`` は ``raw`` / ``se`` / ``t`` / ``shrunk`` / ``weight``、``factor`` は ``mkt`` + 8 ファクター、``nobs`` は ``factor = "all"`` |
| ``data/macro_beta/prior.pkl`` | 月末 × 方式 × ファクター × セクター の事前平均・事前分散・平均 se²・銘柄数 |
| ``data/macro_beta/meta.json`` | パラメータ |
| ``input/msci_india_imi/alpha/macro_beta/beta_<factor>/YYYYMM.dat`` | 縮小後の単変量部分ベータ（月末 t の構成銘柄） |

Examples:
    全部作る（数分）::

        uv run python scripts/build_macro_beta.py

    ノートブックから読む::

        import pandas as pd
        uni = pd.read_pickle("../../data/macro_beta/uni.pkl")
        beta_inr = uni[("shrunk", "inr")].unstack()  # 月末 × BID
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from build_market_panel import SECTOR_NAMES, load_panel
from market_states import (
    drop_weekend_copies,
    last_trading_days,
    load_macro,
    month_end_values,
)

from alphaeval.dates import to_int, to_timestamp
from alphaeval.io import write_score_file

logger = logging.getLogger("build_macro_beta")

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_PANEL_DIR = Path("data") / "market_panel_px"
DEFAULT_MACRO = Path("data") / "macro" / "daily.pkl"
DEFAULT_OUT_DIR = Path("data") / "macro_beta"
DEFAULT_ALPHA_DIR = Path("input") / "msci_india_imi" / "alpha" / "macro_beta"

MARKET_INDEX = "cw_imi"
WINDOW_WEEKS = 104
MIN_WEEKS = 52
GLOBAL_LAG = 1
WEEK_END_DAY = 2  # 水曜
WINSOR_Q = 0.005
MAX_ZERO_SHARE = 0.25
MIN_SECTOR_SIZE = 5
PRIOR_WINSOR_Q = 0.01
PRIOR_SMOOTH_MONTHS = 12
INDIA_TENOR = "5yr"
END_MONTH = 202607

#: 単変量の部分ベータを出すファクター（順序は出力の列順）。
FACTORS: tuple[str, ...] = (
    "inr",
    "oil",
    "oil_inr",
    "in_rate",
    "us_rate",
    "em",
    "gold",
    "copper",
    "vix",
)

#: 多変量版に入れるファクター（``oil_inr = oil + inr`` は完全な共線なので除く）。
MULTI_FACTORS: tuple[str, ...] = (
    "inr",
    "oil",
    "in_rate",
    "us_rate",
    "em",
    "gold",
    "copper",
    "vix",
)

#: ファクター → 元の系列（``oil`` はロール調整した ``co3``）。
FACTOR_SERIES: dict[str, str] = {
    "inr": "usdinr",
    "oil": "co3",
    "in_rate": f"gind{INDIA_TENOR}",
    "us_rate": "usgg10yr",
    "em": "m1ef",
    "gold": "gc1",
    "copper": "hg1",
    "vix": "vix",
}

#: 利回り（水準の差、%pt）で変化を取るファクター。それ以外は対数変化。
RATE_FACTORS: tuple[str, ...] = ("in_rate", "us_rate")

#: ブレントの満了ルールが変わった最初の限月（2016 年 3 月限から「限月の 2 か月前の最終営業日」）。
BRENT_RULE_CHANGE = pd.Period("2016-03", "M")


# ---------------------------------------------------------------------------
# 原油のロール
# ---------------------------------------------------------------------------


def brent_expiry(contract: pd.Period) -> pd.Timestamp:
    """ICE ブレント先物の満了日（平日カレンダーでの近似。英国の祝日は考えない）。

    - 2016 年 2 月限まで: 限月の初日の 15 暦日前の日の直前の営業日。
    - 2016 年 3 月限から: 限月の 2 か月前の月の最終営業日。

    Args:
        contract (pd.Period): 限月（月次の Period）。

    Returns:
        pd.Timestamp: 満了日。

    Examples:
        >>> brent_expiry(pd.Period("2016-02", "M")).date()
        datetime.date(2016, 1, 15)
        >>> brent_expiry(pd.Period("2016-03", "M")).date()
        datetime.date(2016, 1, 29)
    """
    if contract < BRENT_RULE_CHANGE:
        d = contract.start_time.normalize() - pd.Timedelta(days=15)
        return d - pd.offsets.BDay(1)
    return pd.offsets.BMonthEnd().rollforward((contract - 2).start_time).normalize()


def brent_roll_days(rows: pd.DatetimeIndex, co3: pd.Series) -> pd.DatetimeIndex:
    """ブレントのジェネリック先物が次の限月に移る日（``co3`` の変化にロールの段差が入る日）。

    満了日 :math:`E` の後で ``co3`` の値が最初に変わった行（ブレントの次の取引日）をロール日とする。
    2016 年 2 月限までの旧ルールの期間は、満了日の推定がずれやすい（データでは段差が満了日の前後 2 営業日に
    散らばる）ので、:math:`E` の 1 行前〜2 行後のブレントの取引日をすべてロール日として扱う。

    Args:
        rows (pd.DatetimeIndex): 日次の行（土日のコピー行を除いた後、昇順）。
        co3 (pd.Series): ``co3`` の水準（``rows`` の index）。

    Returns:
        pd.DatetimeIndex: ロール日（昇順）。

    Examples:
        >>> idx = pd.bdate_range("2017-01-25", "2017-02-03")
        >>> co3 = pd.Series(np.arange(len(idx), dtype=float) + 50, index=idx)
        >>> brent_roll_days(idx, co3).strftime("%m-%d").tolist()
        ['02-01']
    """
    rows = pd.DatetimeIndex(rows)
    s = co3.reindex(rows)
    traded = rows[(s.notna() & s.ne(s.shift(1))).to_numpy()]
    if len(traded) == 0:
        return pd.DatetimeIndex([])
    first = pd.Period(rows[0], "M")
    last = pd.Period(rows[-1], "M") + 3
    out: list[pd.Timestamp] = []
    for m in pd.period_range(first, last, freq="M"):
        e = brent_expiry(m)
        if e < traded[0] or e >= traded[-1]:
            continue
        p = int(traded.searchsorted(e, side="right"))  # 満了日より後の最初の取引日
        ks = range(-2, 2) if m < BRENT_RULE_CHANGE else range(1)
        for k in ks:
            q = p + k
            if 0 <= q < len(traded):
                out.append(traded[q])
    return pd.DatetimeIndex(sorted(set(out)))


def roll_adjusted_brent(daily: pd.DataFrame) -> pd.Series:
    """ロールの段差を除いたブレントの連続水準（初日 = ``co3`` の初値）。

    ``co3`` の日次対数変化のうち :func:`brent_roll_days` の日だけ ``cl3`` の同じ日の対数変化で置き換え、累積する。
    欠損日を挟んだ変化は次の有効日に入れる。ロール日に ``cl3`` の変化が無ければ 0（その日の変化を捨てる）。

    Args:
        daily (pd.DataFrame): 日次のマクロ系列（``co3``, ``cl3`` を含む。土日のコピー行は除いておく）。

    Returns:
        pd.Series: ``daily`` の index の水準（``co3`` が最初に有効になる前は NaN）。

    Examples:
        >>> idx = pd.bdate_range("2017-01-25", "2017-02-03")
        >>> co3 = pd.Series(50.0, index=idx); co3.loc["2017-02-01":] = 55.0  # ロールの段差 10%
        >>> cl3 = pd.Series(40.0, index=idx)
        >>> lvl = roll_adjusted_brent(pd.DataFrame({"co3": co3, "cl3": cl3}))
        >>> float(lvl.iloc[-1])
        50.0
    """
    daily = daily.sort_index()
    co3 = daily["co3"]
    r = (
        np.log(co3.dropna()).diff().reindex(daily.index)
    )  # 欠損日を挟んだ変化は次の有効日に入れる
    roll = brent_roll_days(daily.index, co3)
    sub = np.log(daily["cl3"].dropna()).diff().reindex(roll).fillna(0.0)
    r.loc[roll] = sub.to_numpy()
    first = co3.first_valid_index()
    if first is None:
        return pd.Series(np.nan, index=daily.index)
    r = r.loc[first:].fillna(0.0)
    r.iloc[0] = 0.0
    lvl = float(co3.loc[first]) * np.exp(r.cumsum())
    return lvl.where(co3.loc[first:].notna()).reindex(daily.index)


# ---------------------------------------------------------------------------
# 週次の系列
# ---------------------------------------------------------------------------


def weekly_anchors(
    days: pd.DatetimeIndex,
    week_end_day: int = WEEK_END_DAY,
    drop_incomplete: bool = True,
) -> pd.Series:
    """各営業日 → その日が属する週の基準日（週 = ``week_end_day`` の翌日〜``week_end_day``、基準日 = 週内の最終営業日）。

    Args:
        days (pd.DatetimeIndex): インドの営業日。
        week_end_day (int): 週の最終曜日（0 = 月 … 2 = 水）。
        drop_incomplete (bool): 最後の週がデータの終わりで途中までしか無い（最終日が週の最終曜日より前）なら除く。

    Returns:
        pd.Series: index = 営業日、値 = 基準日。

    Examples:
        >>> d = pd.to_datetime(["2020-01-06", "2020-01-08", "2020-01-09", "2020-01-14"])  # 月 水 木 火
        >>> weekly_anchors(d, drop_incomplete=False).dt.strftime("%m-%d").tolist()
        ['01-08', '01-08', '01-14', '01-14']
        >>> weekly_anchors(d).dt.strftime("%m-%d").tolist()
        ['01-08', '01-08']
    """
    days = pd.DatetimeIndex(days).sort_values()
    offset = (week_end_day - days.dayofweek) % 7
    key = days + pd.to_timedelta(offset, unit="D")
    if drop_incomplete and len(days) and key[-1] > days[-1]:
        keep = key < key[-1]  # データが週の最終曜日より前で切れている最後の週は除く
        days, key = days[keep], key[keep]
    s = pd.Series(days, index=days)
    anchor = s.groupby(key).transform("max")
    return anchor


def compound_weekly(daily_ret: pd.DataFrame, anchor_of: pd.Series) -> pd.DataFrame:
    """日次リターンを週次に複利で累積する（週内に 1 日でも欠損があれば欠損）。

    Args:
        daily_ret (pd.DataFrame): 営業日 × 銘柄（または系列）の単純リターン。
        anchor_of (pd.Series): :func:`weekly_anchors` の出力。

    Returns:
        pd.DataFrame: 基準日 × 銘柄の週次単純リターン。最初の（前の基準日の無い）週は除く。

    Examples:
        >>> d = pd.bdate_range("2020-01-02", "2020-01-15")
        >>> r = pd.DataFrame({"x": 0.01}, index=d)
        >>> w = compound_weekly(r, weekly_anchors(d))
        >>> w.index.strftime("%m-%d").tolist(), round(float(w["x"].iloc[0]), 6)
        (['01-15'], 0.05101)
    """
    daily_ret = daily_ret.reindex(anchor_of.index)
    key = anchor_of.to_numpy()
    lr = np.log1p(daily_ret.astype(float))
    g = lr.groupby(key)
    total = g.sum(min_count=1)
    complete = g.count().eq(g.size(), axis=0)
    out = np.expm1(total.where(complete))
    out.index = pd.DatetimeIndex(out.index)
    return out.iloc[1:]


def winsorize_rows(df: pd.DataFrame, q: float = WINSOR_Q) -> pd.DataFrame:
    """各行（週）の横断面の分位点 ``q`` / ``1 - q`` で抑える。

    Args:
        df (pd.DataFrame): 日付 × 銘柄。
        q (float): 下側の分位点。

    Returns:
        pd.DataFrame: 同じ形。

    Examples:
        >>> df = pd.DataFrame([[0.0, 1.0, 2.0, 100.0]])
        >>> winsorize_rows(df, 0.25).iloc[0].tolist()
        [0.75, 1.0, 2.0, 26.5]
    """
    lo = df.quantile(q, axis=1)
    hi = df.quantile(1 - q, axis=1)
    return df.clip(lo, hi, axis=0)


def weekly_factor_returns(
    daily: pd.DataFrame,
    anchors: pd.DatetimeIndex,
    global_lag: int = GLOBAL_LAG,
) -> pd.DataFrame:
    """週の基準日に揃えたファクターの週次変化（:data:`FACTORS` の順）。

    Args:
        daily (pd.DataFrame): :func:`market_states.load_macro` の出力（土日のコピー行はここで除く）。
        anchors (pd.DatetimeIndex): 週の基準日（インドの取引日）。
        global_lag (int): 海外系列を基準日の何営業日前の値にするか。

    Returns:
        pd.DataFrame: 基準日 × ファクター。変化の単位は対数（``in_rate`` / ``us_rate`` は %pt）。

    Examples:
        >>> f = weekly_factor_returns(load_macro(), anchors)  # doctest: +SKIP
    """
    daily = drop_weekend_copies(daily)
    lv = pd.DataFrame(index=daily.index)
    for f, col in FACTOR_SERIES.items():
        lv[f] = roll_adjusted_brent(daily) if f == "oil" else daily[col]
    ref = pd.Series(anchors, index=anchors)
    india = [f for f in lv.columns if FACTOR_SERIES[f].startswith("gind")]
    other = [f for f in lv.columns if f not in india]
    level = pd.concat(
        [
            month_end_values(lv[india], lag=0, ref=ref),
            month_end_values(lv[other], lag=global_lag, ref=ref),
        ],
        axis=1,
    )
    out = pd.DataFrame(index=level.index)
    for f in FACTOR_SERIES:
        x = level[f]
        out[f] = x.diff() if f in RATE_FACTORS else np.log(x).diff()
    out["oil_inr"] = out["oil"] + out["inr"]
    out.index.name = "date"
    return out[list(FACTORS)]


# ---------------------------------------------------------------------------
# 回帰
# ---------------------------------------------------------------------------


def masked_ols(
    x: np.ndarray, y: np.ndarray, min_obs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """共通の説明変数 ``x`` で、欠損のある多数の被説明変数 ``y`` の列を一度に OLS で回す。

    ``x`` に欠損のある行は全銘柄で除き、``y`` の欠損は銘柄ごとに除く。

    Args:
        x (np.ndarray): (T, k) の説明変数（定数項を含めて渡す）。
        y (np.ndarray): (T, N) の被説明変数。
        min_obs (int): 推定に必要な観測数（``k + 2`` 未満なら ``k + 2``）。

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: 係数 (N, k)、共分散 (N, k, k)、観測数 (N,)。推定できない銘柄は NaN。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> xx = np.column_stack([np.ones(200), rng.normal(size=200)])
        >>> yy = np.column_stack([1 + 2 * xx[:, 1] + 0.1 * rng.normal(size=200), np.full(200, np.nan)])
        >>> b, cov, n = masked_ols(xx, yy, 50)
        >>> np.round(b[0], 1).tolist(), bool(np.isnan(b[1, 0])), n.tolist()
        ([1.0, 2.0], True, [200, 0])
    """
    _, k = x.shape
    n = y.shape[1]
    row_ok = np.isfinite(x).all(axis=1)
    w = np.isfinite(y) & row_ok[:, None]
    x0 = np.where(row_ok[:, None], x, 0.0)
    y0 = np.where(w, y, 0.0)
    wf = w.astype(float)
    nobs = w.sum(axis=0)
    beta = np.full((n, k), np.nan)
    cov = np.full((n, k, k), np.nan)
    ok = nobs >= max(min_obs, k + 2)
    if not ok.any():
        return beta, cov, nobs
    xtx = np.einsum("tn,tj,tk->njk", wf[:, ok], x0, x0)
    xty = np.einsum("tj,tn->nj", x0, y0[:, ok])
    rank = np.linalg.matrix_rank(xtx)
    inv = np.linalg.pinv(xtx)
    b = np.einsum("njk,nk->nj", inv, xty)
    fit = x0 @ b.T
    resid = (y0[:, ok] - fit) * wf[:, ok]
    sse = (resid**2).sum(axis=0)
    dof = nobs[ok] - k
    s2 = sse / dof
    full = rank == k
    b[~full] = np.nan
    c = inv * s2[:, None, None]
    c[~full] = np.nan
    beta[ok] = b
    cov[ok] = c
    return beta, cov, nobs


def shrink_to_sector(
    beta: pd.Series,
    se: pd.Series,
    sector: pd.Series,
    min_size: int = MIN_SECTOR_SIZE,
    winsor_q: float = PRIOR_WINSOR_Q,
    tau2: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """ベータをセクターの事前分布に向けて縮小する（経験ベイズ / Vasicek）。

    セクター :math:`g` の事前平均 :math:`m_g` は横断面の 1 / 99% で抑えた生ベータのセクター平均、事前分散は
    :math:`\\tau^2_g = \\max(\\mathrm{Var}_g(b) - \\overline{se^2}_g, 0)`（推定誤差の分を引いた真のばらつき）。
    :math:`se^2` も横断面の ``1 - winsor_q`` 分位点で抑えてから平均する（標準誤差の極端に大きい少数の銘柄で
    :math:`\\overline{se^2}` が膨らみ、全銘柄が完全に縮小されるのを防ぐ）。
    :math:`w_i = \\tau^2_g / (\\tau^2_g + se_i^2)`、:math:`b^{shr}_i = m_g + w_i (b_i - m_g)`。
    推定値のある銘柄が ``min_size`` 未満のセクター（とセクター欠損）は、全銘柄で作った事前分布を使う。

    Args:
        beta (pd.Series): BID → 生ベータ。
        se (pd.Series): BID → 標準誤差。
        sector (pd.Series): BID → セクター（GICS 2 桁）。
        min_size (int): セクター単独で事前分布を作る最小銘柄数。
        winsor_q (float): 事前平均・分散を作るときの横断面の抑え（下側の分位点）。
        tau2 (pd.Series | None): セクター（``-1`` = 全体）→ 事前分散 の上書き（過去の月で平滑化した値など）。
            無いセクターはその月の推定値を使う。

    Returns:
        tuple[pd.Series, pd.Series, pd.DataFrame]: 縮小後のベータ、ウェイト :math:`w_i`、
        事前分布の表（index = セクター（``-1`` = 全体）、列 ``mean, var, mean_se2, excess, tau2, n``。
        ``excess = var − mean_se2``（負もとる）、``tau2`` は実際に使った事前分散）。

    Examples:
        >>> b = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        >>> se = pd.Series(0.5, index=b.index)
        >>> shr, w, prior = shrink_to_sector(b, se, pd.Series(1, index=b.index), min_size=3, winsor_q=0.0)
        >>> round(float(w.iloc[0]), 3), round(float(shr.iloc[-1]), 2)
        (0.929, 5.82)
    """
    ok = beta.notna() & se.notna() & (se > 0)
    b, s2 = beta[ok], se[ok] ** 2
    sec = sector.reindex(b.index)
    lo, hi = (
        b.quantile([winsor_q, 1 - winsor_q]) if winsor_q > 0 else (b.min(), b.max())
    )
    bw = b.clip(lo, hi)
    s2w = s2.clip(upper=s2.quantile(1 - winsor_q)) if winsor_q > 0 else s2

    def prior(mask: pd.Series) -> tuple[float, float, float, int]:
        x, v = bw[mask], s2w[mask]
        return float(x.mean()), float(x.var(ddof=1)), float(v.mean()), int(mask.sum())

    rows = {-1: prior(pd.Series(True, index=b.index))}
    counts = sec.value_counts()
    for g, cnt in counts.items():
        if cnt >= min_size:
            rows[g] = prior(sec == g)
    table = pd.DataFrame(rows, index=["mean", "var", "mean_se2", "n"]).T
    table["excess"] = table["var"] - table["mean_se2"]
    table["tau2"] = table["excess"].clip(lower=0.0)
    if tau2 is not None:
        over = tau2.reindex(table.index)
        table["tau2"] = over.fillna(table["tau2"]).clip(lower=0.0)
    table = table[["mean", "var", "mean_se2", "excess", "tau2", "n"]]
    key = sec.where(sec.isin([g for g in rows if g != -1]), -1).fillna(-1)
    m = table["mean"].reindex(key.to_numpy()).to_numpy()
    t2 = table["tau2"].reindex(key.to_numpy()).to_numpy()
    w = np.where(t2 + s2.to_numpy() > 0, t2 / (t2 + s2.to_numpy()), 0.0)
    shr = pd.Series(m + w * (b.to_numpy() - m), index=b.index).reindex(beta.index)
    weight = pd.Series(w, index=b.index).reindex(beta.index)
    table["n"] = table["n"].astype(int)
    table.index.name = "sector"
    return shr, weight, table


def _design(cols: Sequence[np.ndarray]) -> np.ndarray:
    """定数項付きの説明変数行列。

    Args:
        cols (Sequence[np.ndarray]): (T,) の説明変数の列。

    Returns:
        np.ndarray: (T, 1 + len(cols))。

    Examples:
        >>> _design([np.array([1.0, 2.0])]).tolist()
        [[1.0, 1.0], [1.0, 2.0]]
    """
    return np.column_stack([np.ones(len(cols[0])), *cols])


def estimate_month(
    y: pd.DataFrame,
    mkt: pd.Series,
    factors: pd.DataFrame,
    min_obs: int = MIN_WEEKS,
    max_zero_share: float = MAX_ZERO_SHARE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 か月分（1 つの窓）の単変量・Dimson・多変量のベータを推定する。

    Args:
        y (pd.DataFrame): 窓の週 × 銘柄の週次リターン（月末の構成銘柄に絞ったもの）。
        mkt (pd.Series): 同じ週の市場リターン。
        factors (pd.DataFrame): 同じ週のファクター（1 週ラグを作るため、窓の 1 週前の行を先頭に含めてよい。
            その場合 ``y`` / ``mkt`` の先頭行は NaN にしておく）。
        min_obs (int): 必要な週数。
        max_zero_share (float): 週次リターンがちょうど 0 の週の比率の上限（超えた銘柄は推定しない）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 単変量（index = BID、列 MultiIndex (kind, factor)）と多変量
        （同じ形、``factor`` は ``mkt`` + :data:`MULTI_FACTORS`）。

    Examples:
        >>> uni, multi = estimate_month(y, mkt, factors)  # doctest: +SKIP
    """
    yy = y.to_numpy(dtype=float)
    zero = (yy == 0).sum(axis=0) / np.maximum(np.isfinite(yy).sum(axis=0), 1)
    yy = np.where((zero > max_zero_share)[None, :], np.nan, yy)
    m = mkt.to_numpy(dtype=float)
    m_lag = np.r_[np.nan, m[:-1]]
    uni: dict[tuple[str, str], np.ndarray] = {}
    for f in FACTORS:
        fv = factors[f].to_numpy(dtype=float)
        b, cov, n = masked_ols(_design([m, fv]), yy, min_obs)
        se = np.sqrt(cov[:, 2, 2])
        uni[("raw", f)] = b[:, 2]
        uni[("se", f)] = se
        uni[("t", f)] = b[:, 2] / se
        uni[("bmkt", f)] = b[:, 1]
        uni[("nobs", f)] = n.astype(float)
        f_lag = np.r_[np.nan, fv[:-1]]
        b, cov, n = masked_ols(_design([m, m_lag, fv, f_lag]), yy, min_obs)
        uni[("dimson", f)] = b[:, 3] + b[:, 4]
        uni[("dimson_se", f)] = np.sqrt(cov[:, 3, 3] + cov[:, 4, 4] + 2 * cov[:, 3, 4])
        uni[("dimson_lag_t", f)] = b[:, 4] / np.sqrt(cov[:, 4, 4])
    uni_df = pd.DataFrame(uni, index=y.columns)
    names = ["mkt", *MULTI_FACTORS]
    xm = _design([m, *(factors[f].to_numpy(dtype=float) for f in MULTI_FACTORS)])
    b, cov, n = masked_ols(xm, yy, min_obs)
    multi: dict[tuple[str, str], np.ndarray] = {}
    for j, f in enumerate(names, start=1):
        se = np.sqrt(cov[:, j, j])
        multi[("raw", f)] = b[:, j]
        multi[("se", f)] = se
        multi[("t", f)] = b[:, j] / se
    multi[("nobs", "all")] = n.astype(float)
    multi_df = pd.DataFrame(multi, index=y.columns)
    for df in (uni_df, multi_df):
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=["kind", "factor"])
    return uni_df, multi_df


def add_shrinkage(
    est: pd.DataFrame,
    sector: pd.Series,
    factors: Sequence[str],
    history: dict[str, list[pd.Series]] | None = None,
    smooth_months: int = PRIOR_SMOOTH_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``est``（:func:`estimate_month` の出力）に ``shrunk`` / ``weight`` を足す。

    事前分散は、セクターごとの「生ベータの分散 − 平均 se²」（``excess``）を当月を含む直近 ``smooth_months`` か月
    （``history`` に溜めた過去の月の値。先読みなし）で平均してから 0 で下を抑えたもの。1 か月のセクター内の
    分散は銘柄数が少なく振れが大きいので、平滑化しないと縮小のウェイトが月ごとに 0 と大きな値を行き来する。

    Args:
        est (pd.DataFrame): index = BID、列 (kind, factor)。``raw`` と ``se`` が必要。
        sector (pd.Series): BID → セクター。
        factors (Sequence[str]): 縮小するファクター。
        history (dict[str, list[pd.Series]] | None): ファクター → 過去の月の ``excess``（セクター → 値）の列。
            この関数が当月の値を末尾に足す（``None`` なら平滑化しない）。
        smooth_months (int): 平滑化の月数（当月を含む）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 列を足した ``est`` と、事前分布の表（index (factor, sector)）。

    Examples:
        >>> est2, prior = add_shrinkage(uni, sector, FACTORS, history={})  # doctest: +SKIP
    """
    parts = {}
    priors = {}
    for f in factors:
        b, se = est[("raw", f)], est[("se", f)]
        _, _, now = shrink_to_sector(b, se, sector)
        tau2 = None
        if history is not None:
            hist = history.setdefault(f, [])
            hist.append(now["excess"])
            recent = pd.concat(hist[-smooth_months:], axis=1)
            tau2 = recent.mean(axis=1).reindex(now.index).clip(lower=0.0)
        shr, w, table = shrink_to_sector(b, se, sector, tau2=tau2)
        parts[("shrunk", f)] = shr
        parts[("weight", f)] = w
        priors[f] = table
    add = pd.DataFrame(parts, index=est.index)
    add.columns = pd.MultiIndex.from_tuples(add.columns, names=["kind", "factor"])
    prior = pd.concat(priors, names=["factor"])
    return pd.concat([est, add], axis=1), prior


def rolling_betas(
    weekly_ret: pd.DataFrame,
    weekly_mkt: pd.Series,
    weekly_factors: pd.DataFrame,
    members: pd.DataFrame,
    sector: pd.DataFrame,
    ref_days: pd.Series,
    window: int = WINDOW_WEEKS,
    min_obs: int = MIN_WEEKS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """各月末 :math:`t` に、基準日 :math:`\\le L_t` の直近 ``window`` 週で推定する。

    Args:
        weekly_ret (pd.DataFrame): 基準日 × BID の週次リターン。
        weekly_mkt (pd.Series): 基準日の市場リターン。
        weekly_factors (pd.DataFrame): 基準日 × ファクター。
        members (pd.DataFrame): 月末 × BID の真偽値（月末 :math:`t` の構成銘柄）。
        sector (pd.DataFrame): 月末 × BID の GICS セクター。
        ref_days (pd.Series): 月末 → :math:`L_t`。推定する月はこの index。
        window (int): 窓の週数。
        min_obs (int): 必要な週数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 単変量（index (date, bid)）、多変量（同）、
        事前分布（index (date, method, factor, sector)）。

    Examples:
        >>> uni, multi, prior = rolling_betas(wr, wm, wf, members, sector, ref)  # doctest: +SKIP
    """
    anchors = weekly_ret.index
    uni_parts, multi_parts, prior_parts = {}, {}, {}
    hist_uni: dict[str, list[pd.Series]] = {}
    hist_multi: dict[str, list[pd.Series]] = {}
    for t, last in ref_days.items():
        e = int(anchors.searchsorted(last, side="right"))
        if e < min_obs + 1:
            continue
        s = max(e - window, 0)
        names = members.columns[members.loc[t].fillna(False).to_numpy(bool)]
        names = names.intersection(weekly_ret.columns)
        if len(names) == 0:
            continue
        lo = max(s - 1, 0)  # 1 週ラグ用に 1 週前から渡し、y / mkt はその行を NaN にする
        y = weekly_ret.iloc[lo:e][names].copy()
        m = weekly_mkt.iloc[lo:e].copy()
        if lo < s:
            y.iloc[0] = np.nan
            m.iloc[0] = np.nan
        f = weekly_factors.iloc[lo:e]
        uni, multi = estimate_month(y, m, f, min_obs)
        uni = uni[uni[("raw", "inr")].notna() | uni[("raw", "oil")].notna()]
        multi = multi[multi[("raw", "mkt")].notna()]
        sec = sector.loc[t].reindex(names)
        uni, pu = add_shrinkage(uni, sec, FACTORS, hist_uni)
        multi, pm = add_shrinkage(multi, sec, ["mkt", *MULTI_FACTORS], hist_multi)
        uni_parts[t], multi_parts[t] = uni, multi
        prior_parts[t] = pd.concat({"uni": pu, "multi": pm}, names=["method"])
        logger.info(
            "%s: 窓 %s〜%s（%d 週）、構成銘柄 %d、推定 %d",
            t.strftime("%Y-%m"),
            anchors[s].date(),
            anchors[e - 1].date(),
            e - s,
            len(names),
            len(uni),
        )
    uni = pd.concat(uni_parts, names=["date", "bid"]).sort_index(axis=1)
    multi = pd.concat(multi_parts, names=["date", "bid"]).sort_index(axis=1)
    prior = pd.concat(prior_parts, names=["date"])
    return uni, multi, prior


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def write_scores(
    uni: pd.DataFrame, dest: Path, end: int = END_MONTH
) -> dict[str, list[int]]:
    """縮小後の単変量部分ベータを ``dest/beta_<factor>/YYYYMM.dat`` に書く。

    Args:
        uni (pd.DataFrame): :func:`rolling_betas` の単変量の出力。
        dest (Path): 出力先（``input/msci_india_imi/alpha/macro_beta``）。
        end (int): 書き出す最後の月（YYYYMM）。

    Returns:
        dict[str, list[int]]: スコア名 → 書き出した月の一覧。

    Examples:
        >>> months = write_scores(uni, Path("/tmp/macro_beta"))  # doctest: +SKIP
    """
    written: dict[str, list[int]] = {}
    for f in FACTORS:
        name = f"beta_{f}"
        panel = uni[("shrunk", f)].unstack()
        months = []
        for t, row in panel.iterrows():
            ym = to_int(t)
            if ym > end:
                continue
            s = row.dropna()
            if s.empty:
                continue
            write_score_file(dest / name / f"{ym}.dat", name, s)
            months.append(ym)
        written[name] = months
    return written


def coverage_table(uni: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """スコアごとの期間とカバレッジ（構成銘柄のうち値のある比率の月平均）。

    Args:
        uni (pd.DataFrame): 単変量の出力。
        members (pd.DataFrame): 月末 × BID の真偽値。

    Returns:
        pd.DataFrame: index = ファクター、列 ``start, end, months, coverage, n_median``。

    Examples:
        >>> coverage_table(uni, members)  # doctest: +SKIP
    """
    rows = {}
    n_mem = members.sum(axis=1)
    for f in FACTORS:
        n = uni[("shrunk", f)].groupby(level="date").count()
        n = n[n > 0]
        cov = n / n_mem.reindex(n.index)
        rows[f] = {
            "start": to_int(n.index.min()),
            "end": to_int(n.index.max()),
            "months": len(n),
            "coverage": float(cov.mean()),
            "n_median": float(n.median()),
        }
    return pd.DataFrame(rows).T


def sector_medians(
    uni: pd.DataFrame, sector: pd.DataFrame, kind: str = "shrunk"
) -> pd.DataFrame:
    """セクター × ファクターの、各月の横断面中央値の全期間平均。

    Args:
        uni (pd.DataFrame): 単変量の出力。
        sector (pd.DataFrame): 月末 × BID のセクター。
        kind (str): ``raw`` / ``shrunk`` など。

    Returns:
        pd.DataFrame: index = セクター名、列 = ファクター。

    Examples:
        >>> sector_medians(uni, panel.monthly["sector"])  # doctest: +SKIP
    """
    sec = sector.stack().rename("sector")
    sec.index.names = ["date", "bid"]
    df = uni[kind].join(sec, how="left")
    med = df.groupby(["date", "sector"]).median().groupby(level="sector").mean()
    med.index = [SECTOR_NAMES.get(int(g), str(g)) for g in med.index]
    return med[list(FACTORS)]


#: 向きの確認に使う業種（名前, GICS の階層, コードの集合, ファクター, 期待する符号）。階層は
#: ``sector``（2 桁）/ ``industry``（6 桁）/ ``sub``（8 桁）。
SIGN_CHECKS: tuple[tuple[str, str, tuple[int, ...], str, int], ...] = (
    ("IT", "sector", (45,), "inr", 1),
    ("製薬（35202010）", "sub", (35202010,), "inr", 1),
    ("石油精製・販売 = OMC（10102030）", "sub", (10102030,), "oil", -1),
    ("石油精製・販売 = OMC（10102030）", "sub", (10102030,), "oil_inr", -1),
    ("上流 E&P・統合（10102010/20）", "sub", (10102010, 10102020), "oil", 1),
    ("航空（20302010）", "sub", (20302010,), "oil", -1),
    ("タイヤ（25101020）", "sub", (25101020,), "oil", -1),
    ("特殊化学（塗料を含む、15101050）", "sub", (15101050,), "oil", -1),
    ("銀行（401010）", "industry", (401010,), "in_rate", -1),
    ("消費者金融 = NBFC（40202010）", "sub", (40202010,), "in_rate", -1),
    ("不動産（60）", "sector", (60,), "in_rate", -1),
    ("金属・鉱業（151040）", "industry", (151040,), "copper", 1),
    ("アパレル・宝飾（25203020）", "sub", (25203020,), "gold", 1),
)

#: README に載せる代表銘柄（``data/universe`` の ``name`` の先頭一致）。
SANITY_NAMES: tuple[str, ...] = (
    "TATA_CONSULTANCY",
    "INFOSYS",
    "SUN_PHARMA",
    "DR_REDDY",
    "BHARAT_PETROLEUM",
    "HINDUSTAN_PETROLEUM",
    "INDIAN_OIL",
    "OIL_&_NATURAL_GAS",
    "OIL_INDIA",
    "RELIANCE_INDUSTRIES",
    "ASIAN_PAINTS",
    "INTERGLOBE",
    "APOLLO_TYRES",
    "STATE_BANK_OF_INDIA",
    "ICICI_BANK",
    "BAJAJ_FINANCE",
    "GODREJ_PROPERTIES",
    "HINDALCO",
    "VEDANTA",
    "TITAN",
    "MUTHOOT_FINANCE",
    "MANAPPURAM",
)


def load_names(data_root: Path) -> pd.DataFrame:
    """``data/universe`` の銘柄名と GICS（8 桁）を縦に積んで読む。

    Args:
        data_root (Path): ``data`` ディレクトリ。

    Returns:
        pd.DataFrame: index (``date`` = 月末, ``bid``)、列 ``name``, ``gics``（float）。

    Examples:
        >>> names = load_names(Path("data"))  # doctest: +SKIP
    """
    frames = []
    for p in sorted((data_root / "universe").glob("*.pkl")):
        u = pd.read_pickle(p)[["yyyymm", "bid", "name", "gics"]]
        frames.append(u)
    u = pd.concat(frames, ignore_index=True)
    u["date"] = [to_timestamp(int(x)) for x in u["yyyymm"]]
    u["gics"] = pd.to_numeric(u["gics"], errors="coerce")
    return u.drop_duplicates(["date", "bid"]).set_index(["date", "bid"])[
        ["name", "gics"]
    ]


def sign_check_table(uni: pd.DataFrame, gics: pd.Series) -> pd.DataFrame:
    """業種の向きの確認: 業種内の縮小後ベータの月次中央値が期待した符号になった月の比率など。

    Args:
        uni (pd.DataFrame): 単変量の出力。
        gics (pd.Series): index (``date``, ``bid``) → GICS 8 桁。

    Returns:
        pd.DataFrame: 行 = :data:`SIGN_CHECKS`、列 ``factor, expected, n_avg, months, median_shrunk,
        median_raw, share_expected``（``median_*`` は月次中央値の全期間平均）。

    Examples:
        >>> sign_check_table(uni, load_names(Path("data"))["gics"])  # doctest: +SKIP
    """
    g = gics.reindex(uni.index)
    levels = {"sector": g // 1_000_000, "industry": g // 100, "sub": g}
    rows = []
    for name, level, codes, f, sign in SIGN_CHECKS:
        mask = levels[level].isin(codes).to_numpy()
        sub = uni[mask]
        if sub.empty:
            continue
        med_s = sub[("shrunk", f)].groupby(level="date").median()
        med_r = sub[("raw", f)].groupby(level="date").median()
        n = sub[("shrunk", f)].groupby(level="date").count()
        rows.append(
            {
                "group": name,
                "factor": f,
                "expected": "+" if sign > 0 else "−",
                "n_avg": f"{n.mean():.1f}",
                "months": str(len(med_s)),
                "median_shrunk": float(med_s.mean()),
                "median_raw": float(med_r.mean()),
                "share_expected": float((np.sign(med_s) == sign).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def named_table(uni: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """代表銘柄（:data:`SANITY_NAMES`）の最新月の縮小後ベータと、全期間の平均。

    Args:
        uni (pd.DataFrame): 単変量の出力。
        names (pd.DataFrame): :func:`load_names` の出力。

    Returns:
        pd.DataFrame: index = 銘柄名、列 = ファクター（最新月）+ ``months``。

    Examples:
        >>> named_table(uni, load_names(Path("data")))  # doctest: +SKIP
    """
    last = uni.index.get_level_values("date").max()
    latest = names["name"].groupby(level="bid").last()
    cur = uni.loc[last]["shrunk"][list(FACTORS)]
    rows = {}
    for key in SANITY_NAMES:
        hit = [b for b in cur.index if str(latest.get(b, "")).startswith(key)]
        if hit:
            rows[latest[hit[0]]] = cur.loc[hit[0]]
    return pd.DataFrame(rows).T


def _fmt_table(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    """DataFrame を Markdown の表にする。

    Args:
        df (pd.DataFrame): 表。
        fmt (str): 数値の書式。

    Returns:
        str: Markdown。

    Examples:
        >>> print(_fmt_table(pd.DataFrame({"a": [1.0]}, index=["x"])))
        | | a |
        | --- | --- |
        | x | 1.00 |
    """
    head = "| | " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| --- | " + " | ".join("---" for _ in df.columns) + " |"
    lines = [head, sep]
    for i, row in df.iterrows():
        cells = [
            fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
            for v in row
        ]
        lines.append(f"| {i} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


README_TEMPLATE = """# マクロ・ベータ（macro_beta）

`scripts/build_macro_beta.py` で `data/market_panel_px`（日次株価）と `data/macro/daily.pkl`（Bloomberg）から生成。
月末 t のスコアは **月末 t までのデータだけ** で推定した、市場（`cw_imi`）を制御した部分ベータ
（週次リターン、直近 {window} 週・最低 {min_weeks} 週、GICS セクターへの経験ベイズ縮小後）。各月ユニバースの構成銘柄に絞った素の値（z 化しない）。

$$ r_{{i,w}} = a_i + b^{{mkt}}_i r^{{mkt}}_w + b^{{f}}_i f_w + e_{{i,w}} $$

ベータは「市場全体の動きに加えて、ファクターにどれだけ余分に反応するか」。市場自体のマクロ感応度は含まない。

## スコア

| スコア | ファクター $f$（週次、+ の向き） | 単位 | インドでの経路 |
| --- | --- | --- | --- |
| `beta_inr` | Δlog USDINR（+ = INR 安） | 対数 | IT・製薬（ドル建て輸出）は +、輸入・外貨建て債務の重い企業は − |
| `beta_oil` | Δlog ブレント（USD、`co3`、ロール日は `cl3` の変化で置換） | 対数 | OMC・塗料・航空・タイヤ・化学は −、上流は + |
| `beta_oil_inr` | Δlog（ブレント × USDINR） = oil + inr | 対数 | 輸入企業が実際に払う INR 建ての原油価格 |
| `beta_in_rate` | インド国債 5 年利回りの変化（`gind5yr`） | %pt（1 = 100bp） | 銀行・NBFC・不動産・耐久財は − |
| `beta_us_rate` | 米国 10 年利回りの変化（`usgg10yr`） | %pt | FPI 流出・割引率 |
| `beta_em` | Δlog MSCI EM NR（USD） | 対数 | FPI のリスク選好（EM にインド自体が約 2 割含まれる） |
| `beta_gold` | Δlog 金先物 `gc1` | 対数 | 宝飾・金担保ローンは + |
| `beta_copper` | Δlog 銅先物 `hg1` | 対数 | 非鉄は + |
| `beta_vix` | Δlog VIX | 対数 | リスクオフ感応度（− = リスクオフで売られる） |

## 期間とカバレッジ

カバレッジ = 構成銘柄のうちスコアのある比率の月平均（{min_weeks} 週分の週次リターンが無い新規上場、窓内の {zero_pct}% 超の週でリターンがちょうど 0 の銘柄は欠損）。

{coverage}

## 時点の揃え方

- 週の基準日 = 木曜〜水曜の週のインドの最終取引日（通常は水曜の終値）。株式の週次リターンは `daily_ret` の複利（週内に欠損が 1 日でもあれば欠損）、週ごとに横断面 0.5 / 99.5% で抑える。
- インド国債（`gind*`）は基準日の値、海外系列（USDINR・原油・金・銅・米金利・MSCI EM・VIX）は基準日の {lag} 営業日前（前日の海外の引け）の値（`market_states.month_end_values`）。月末 t の推定には基準日 ≤ 月 t のインドの最終取引日の週だけを使う。
- ブレントのジェネリック先物は満了の翌営業日に限月が変わる（2016 年 3 月限から満了 = 限月の 2 か月前の最終営業日、それ以前は月半ば）。ロール日の `co3` の変化を WTI 第 3 限月 `cl3` の同じ日の変化で置き換えた連続系列を使う。

## 縮小推定

月 t の構成銘柄の GICS セクターごとに事前平均 $m_g$（生ベータを 1 / 99% で抑えたセクター平均）と事前分散 $\\tau_g^2 = \\max(\\mathrm{{Var}}_g(b) - \\overline{{se^2}}_g, 0)$ を作り、$b^{{shr}}_i = m_g + w_i (b_i - m_g)$、$w_i = \\tau_g^2 / (\\tau_g^2 + se_i^2)$。銘柄数 {min_sector} 未満のセクターは全体の事前分布。$\\mathrm{{Var}}_g(b) - \\overline{{se^2}}_g$ は当月を含む直近 {smooth} か月の平均を取ってから 0 で抑える（1 か月のセクター内分散は振れが大きいため）。

ウェイト $w_i$ の分布（全銘柄・全月）。$w_i = 0$ はセクター平均そのもの。多くのファクターでセクター内のばらつきは推定誤差と同じ程度で、銘柄固有の情報はほとんど残らない（セクター・業種の違いが主な情報）:

{weights}

## セクター別の中央値（縮小後、各月の中央値の全期間平均）

`in_rate` / `us_rate` は 100bp あたりなので値が小さい（−0.016 = 100bp の上昇で市場比 −1.6%）。

{sectors}

## 向きの確認（業種の月次中央値）

`share_expected` = 業種内の縮小後ベータの月次中央値が期待した符号になった月の比率。`median_*` = 月次中央値の全期間平均（`raw` は縮小前）。

{signs}

## 代表銘柄（{last}、縮小後）

{named}

## 副出力（`data/macro_beta/`、git 管理外）

- `uni.pkl`: index (`date` = 月末, `bid`)、列 (`kind`, `factor`)。`kind` = `raw` / `se` / `t` / `shrunk` / `weight` / `nobs` / `bmkt`（同じ回帰の市場ベータ）/ `dimson`（$f$ と $f$ の 1 週ラグの係数の和。市場も 1 週ラグを入れる）/ `dimson_se` / `dimson_lag_t`。
- `multi.pkl`: 市場 + 8 ファクター（`oil_inr` 以外）を同時に入れた多変量版（`raw` / `se` / `t` / `shrunk` / `weight`、`nobs` は `factor = "all"`）。
- `prior.pkl`: index (`date`, `method` = `uni` / `multi`, `factor`, `sector`（`-1` = 全体）) の事前分布（`mean`, `var`, `mean_se2`, `excess` = var − mean_se2（当月）, `tau2`（12 か月平滑後、実際に使った値）, `n`）。
- `factors_weekly.pkl` / `returns_weekly.pkl`: 推定に使った週次のファクターと株式リターン（`mkt` 列 = `cw_imi`）。

読み方: `pd.read_pickle("data/macro_beta/uni.pkl")[("shrunk", "inr")].unstack()` で月末 × BID。

## 注意

- マクロ系列が 2012-12 からなので、最初の月は {first}（{min_weeks} 週）、窓が {window} 週そろうのは {full} 以降。
- 部分ベータは市場を制御した相対感応度。`beta_em` はインド市場を制御した後の EM との連動で、MSCI EM にインドが含まれる分の機械的な連動を含む。
- インド国債の Bloomberg ジェネリックは引け（17:00 IST）が株式の引け（15:30）より遅いが、`market_states` の規約どおり同日の値を使う。
- セクター内で銘柄数の少ない特徴的な業種（航空 = IndiGo、宝飾など）は、セクター平均へ強く縮小される（例: 航空の原油ベータの月次中央値は生 −0.27 → 縮小後 −0.03）。業種単位の判断には `data/macro_beta/uni.pkl` の `raw` / `t` も見ること。OMC はエネルギー・セクター内のばらつき（上流との差）が大きいので縮小が弱い。
- Dimson 版のラグ係数は平均 |t| が小さく（|t| > 2 の比率は 5〜6% で帰無仮説の水準）、週次では非同期取引の影響はほぼ無い。
- 個別銘柄の生ベータで |t| > 2 の比率は 6〜10%（帰無仮説では 5%）。104 週の窓では銘柄固有の感応度はほとんど推定できず、情報の大部分はセクター・業種の違い。
"""


def write_readme(
    dest: Path,
    coverage: pd.DataFrame,
    uni: pd.DataFrame,
    sector: pd.DataFrame,
    names: pd.DataFrame,
) -> Path:
    """alpha グループの ``README.md`` を書く。

    Args:
        dest (Path): 出力先ディレクトリ。
        coverage (pd.DataFrame): :func:`coverage_table` の出力。
        uni (pd.DataFrame): 単変量の出力。
        sector (pd.DataFrame): 月末 × BID のセクター。
        names (pd.DataFrame): :func:`load_names` の出力。

    Returns:
        Path: 書いたファイル。

    Examples:
        >>> write_readme(Path("/tmp/mb"), cov, uni, sector, load_names(Path("data")))  # doctest: +SKIP
    """
    cov = coverage.copy()
    cov.index = [f"`beta_{f}`" for f in cov.index]
    cov_txt = _fmt_table(
        cov.assign(
            start=cov["start"].astype(int).astype(str),
            end=cov["end"].astype(int).astype(str),
            months=cov["months"].astype(int).astype(str),
            n_median=cov["n_median"].astype(int).astype(str),
        ),
        "{:.3f}",
    )
    wt = uni["weight"][list(FACTORS)]
    w = pd.DataFrame(
        {
            "median": wt.median(),
            "p90": wt.quantile(0.9),
            "share_w>0.05": (wt > 0.05).mean(),
        }
    ).T
    dates = uni.index.get_level_values("date")
    n_dates = uni[("nobs", "inr")].groupby(level="date").median()
    full = n_dates[n_dates >= WINDOW_WEEKS - 1].index.min()
    text = README_TEMPLATE.format(
        window=WINDOW_WEEKS,
        min_weeks=MIN_WEEKS,
        zero_pct=int(MAX_ZERO_SHARE * 100),
        coverage=cov_txt,
        lag=GLOBAL_LAG,
        min_sector=MIN_SECTOR_SIZE,
        smooth=PRIOR_SMOOTH_MONTHS,
        weights=_fmt_table(w),
        sectors=_fmt_table(sector_medians(uni, sector), "{:+.3f}"),
        signs=_fmt_table(sign_check_table(uni, names["gics"]), "{:+.3f}"),
        last=dates.max().strftime("%Y-%m"),
        named=_fmt_table(named_table(uni, names), "{:+.3f}"),
        first=dates.min().strftime("%Y-%m"),
        full=full.strftime("%Y-%m") if pd.notna(full) else "-",
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


def build(
    panel_dir: Path,
    macro_path: Path,
    out_dir: Path,
    alpha_dir: Path | None,
    end: int = END_MONTH,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> None:
    """週次系列を作り、全月のベータを推定して書き出す。

    Args:
        panel_dir (Path): 共有パネル（``data/market_panel_px``）。
        macro_path (Path): ``data/macro/daily.pkl``。
        out_dir (Path): ``data/macro_beta``。
        alpha_dir (Path | None): alpha の出力先（``None`` なら書かない）。
        end (int): 最後の月（YYYYMM）。
        data_root (Path): ``data``（README の銘柄名・GICS 8 桁を ``data/universe`` から読む）。

    Examples:
        >>> build(DEFAULT_PANEL_DIR, DEFAULT_MACRO, DEFAULT_OUT_DIR, DEFAULT_ALPHA_DIR)  # doctest: +SKIP
    """
    panel = load_panel(panel_dir, fields=("ret",))
    daily = load_macro(macro_path)
    start = drop_weekend_copies(daily).index.min()
    days = panel.days[panel.days >= start]
    anchor_of = weekly_anchors(days)
    ret_w = winsorize_rows(compound_weekly(panel.daily["ret"], anchor_of))
    mkt_w = compound_weekly(panel.daily_index[[MARKET_INDEX]], anchor_of)[MARKET_INDEX]
    fac_w = weekly_factor_returns(daily, ret_w.index)
    fac_w = fac_w.reindex(ret_w.index)
    logger.info(
        "週次: %s〜%s、%d 週、%d 銘柄",
        ret_w.index[0].date(),
        ret_w.index[-1].date(),
        len(ret_w),
        ret_w.shape[1],
    )
    members = panel.monthly["cap"].notna()
    sector = panel.monthly["sector"]
    ref = last_trading_days(days)
    ref = ref[ref.index <= to_timestamp(end)]
    ref = ref[ref.index.isin(members.index)]
    uni, multi, prior = rolling_betas(ret_w, mkt_w, fac_w, members, sector, ref)
    out_dir.mkdir(parents=True, exist_ok=True)
    factors_out = fac_w.copy()
    factors_out.insert(0, "mkt", mkt_w)
    factors_out.to_pickle(out_dir / "factors_weekly.pkl")
    ret_w.to_pickle(out_dir / "returns_weekly.pkl")
    uni.to_pickle(out_dir / "uni.pkl")
    multi.to_pickle(out_dir / "multi.pkl")
    prior.to_pickle(out_dir / "prior.pkl")
    meta = {
        "panel_dir": str(panel_dir),
        "macro": str(macro_path),
        "market_index": MARKET_INDEX,
        "window_weeks": WINDOW_WEEKS,
        "min_weeks": MIN_WEEKS,
        "global_lag": GLOBAL_LAG,
        "week_end_day": WEEK_END_DAY,
        "winsor_q": WINSOR_Q,
        "max_zero_share": MAX_ZERO_SHARE,
        "min_sector_size": MIN_SECTOR_SIZE,
        "prior_winsor_q": PRIOR_WINSOR_Q,
        "prior_smooth_months": PRIOR_SMOOTH_MONTHS,
        "factors": list(FACTORS),
        "multi_factors": list(MULTI_FACTORS),
        "factor_series": FACTOR_SERIES,
        "first_month": to_int(uni.index.get_level_values("date").min()),
        "last_month": to_int(uni.index.get_level_values("date").max()),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("saved to %s", out_dir)
    if alpha_dir is not None:
        written = write_scores(uni, alpha_dir, end)
        cov = coverage_table(uni, members)
        names = load_names(data_root)
        write_readme(alpha_dir, cov, uni, sector, names)
        logger.info(
            "alpha: %s（%d スコア、各 %d か月）",
            alpha_dir,
            len(written),
            len(written["beta_inr"]),
        )
        logger.info("\n%s", cov.to_string())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``data_root``, ``panel_dir``, ``macro``, ``out_dir``, ``alpha_dir``, ``no_alpha``, ``end``。

    Examples:
        >>> parse_args([]).end
        202607
        >>> parse_args(["--no-alpha"]).no_alpha
        True
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL_DIR)
    p.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--alpha-dir", type=Path, default=DEFAULT_ALPHA_DIR)
    p.add_argument("--no-alpha", action="store_true", help="alpha と README を書かない")
    p.add_argument("--end", type=int, default=END_MONTH)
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
    build(
        args.panel_dir,
        args.macro,
        args.out_dir,
        None if args.no_alpha else args.alpha_dir,
        args.end,
        args.data_root,
    )


if __name__ == "__main__":
    main()
