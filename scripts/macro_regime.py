"""二層モデル（マクロ・ベータ × 状態依存のマクロの方向）の検証用の部品。

PM の設計（``experiments/macro_beta/04_conditional.ipynb``）を、閾値を事前に固定したまま関数にしたもの。

- **1 層目（感応度）**: ``scripts/build_macro_beta.py`` の銘柄別マクロ・ベータ :math:`\\beta_{i,f,t}`（月末 :math:`t`、
  市場を制御した部分ベータ。縮小推定後）。このモジュールではベータを作らず、読むだけ。
- **2 層目（状態）**: 月末 :math:`t` に確定するマクロの状態（方向 = ボラ調整した 6M・12M モメンタムの z、
  ボラ = 3M 実現ボラの拡張窓パーセンタイル）。月 :math:`t+1` のリターンに使う。

状態に使うマクロ系列（インドへの経路。``+`` は表の向き）:

| 名前 | 系列 | 変化の単位 | ``+`` の向き | インドにとって不利な向き |
| --- | --- | --- | --- | --- |
| ``oil`` | ブレント（``co3`` のロール調整済み、``build_macro_beta.roll_adjusted_brent``） | 対数 | 原油高 | ``+``（原油の 8 割超を輸入） |
| ``oil_inr`` | ブレント × USDINR（INR 建てブレント） | 対数 | INR 建て原油高 | ``+``（輸入企業が実際に払う価格） |
| ``us_rate`` | ``usgg10yr``（米国 10 年名目。実質金利の系列は ``data/macro`` に無い） | %pt | 米金利上昇 | ``+``（FPI の流出・INR 安・割引率） |
| ``inr`` | ``usdinr`` | 対数 | INR 安 | ``+``（外貨債務・輸入コスト・FPI の売り） |
| ``in_rate`` | ``gind5yr``（``GIND10YR`` は壊れている） | %pt | インド金利上昇 | ``+``（銀行・NBFC・不動産） |

時点（先読みなし）:

- 日次の系列は :func:`market_states.drop_weekend_copies` で土日のコピー行を除き、前日と同じ値（休場日のコピー）を
  除いた観測日の変化から、ボラ・パーセンタイルを観測日ごとに作る。
- 月末の値は :func:`market_states.month_end_values` で取る。インド時間の系列（``gind*``）は :math:`L_t`
  （月 :math:`t` のインドの最終取引日）以前、海外系列は :math:`L_t` の 1 営業日前以前の最後の値
  （:func:`market_states.macro_month_end` と同じ規則）。
- ボラのパーセンタイルは、その日までの日次の実現ボラの分布の中での順位（拡張窓。将来の値を使わない）。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from build_market_panel import load_panel
        from market_states import load_macro
        import macro_regime as mr
        panel = load_panel("../../data/market_panel_px", fields=("ret",))
        st = mr.build_states(load_macro("../../data/macro/daily.pkl"), panel.days)
        st["dir"]["oil_inr"].tail()  # 方向の z（月末 t に確定）
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from build_macro_beta import roll_adjusted_brent
from market_states import (
    drop_weekend_copies,
    macro_reference_days,
    month_end_values,
)
from scipy.stats import norm

from alphaeval.event import newey_west_t, ols_newey_west
from alphaeval.industry import blom

# ---------------------------------------------------------------------------
# 定数（すべて事前に固定。最適化しない）
# ---------------------------------------------------------------------------

#: 状態を作るマクロ系列の名前（ベータのファクター名と同じ）。
STATE_FACTORS: tuple[str, ...] = ("oil", "oil_inr", "us_rate", "inr", "in_rate")

#: 防御フィルター・傾斜に使う「対外」の 3 本（PM の設計: 金利・原油・INR）。
OVERLAY_FACTORS: tuple[str, ...] = ("oil_inr", "us_rate", "inr")

#: 各系列でインドにとって不利な向き（+1 = 上昇が不利）。
ADVERSE_SIGN: dict[str, float] = {f: 1.0 for f in STATE_FACTORS}

#: 利回り（差分、%pt）で変化を取る系列。それ以外は対数変化。
RATE_STATE_FACTORS: tuple[str, ...] = ("us_rate", "in_rate")

#: インド時間（引けが IST 15:30 より前に確定するとみなす）系列。
INDIA_TIME_STATE_FACTORS: tuple[str, ...] = ("in_rate",)

#: モメンタムの期間（月）。
MOM_HORIZONS: tuple[int, ...] = (6, 12)
#: 1 か月の取引日数（ボラ調整の換算）。
DAYS_PER_MONTH = 21
#: モメンタムを割る日次ボラの窓（観測日）と最低観測数。
SIGMA_WINDOW = 252
SIGMA_MIN_OBS = 126
#: 「ボラ」の状態の実現ボラの窓（約 3 か月）と最低観測数。
RV_WINDOW = 63
RV_MIN_OBS = 50
#: 拡張窓パーセンタイルに必要な日次の実現ボラの観測数（約 1 年）。
PCT_MIN_OBS = 252

#: レジームの閾値（PM の設計。事前に固定）。
Z_ENTER = 0.5
Z_EXIT = 0.3
VOL_ENTER = 0.7
VOL_EXIT = 0.6
#: 傾斜で方向の z を抑える上限（|z| がこれ以上なら同じ強さ）。
DIR_CAP = 2.0
#: オーバーレイを comp_ew の Blom スコアに足すときの上下限。
OVERLAY_CLIP = 3.0

#: 検証するエピソード（**リターンの月**、両端を含む）。2013 年のテーパー・タントラムはベータの推定期間
#: （2014-01〜）より前なので、表には載せるが評価できない。
EPISODES: dict[str, tuple[str, str]] = {
    "2013 テーパー・タントラム": ("2013-05", "2013-09"),
    "2014〜16 原油急落": ("2014-07", "2016-02"),
    "2018 原油高・INR 安・IL&FS": ("2018-04", "2018-10"),
    "2020 コロナ": ("2020-02", "2020-06"),
    "2022 金利ショック": ("2022-01", "2022-10"),
}


# ---------------------------------------------------------------------------
# 日次の系列
# ---------------------------------------------------------------------------


def daily_state_levels(daily: pd.DataFrame) -> pd.DataFrame:
    """状態に使う系列の日次の水準（土日のコピー行は除く）。

    Args:
        daily (pd.DataFrame): :func:`market_states.load_macro` の出力（``co3``, ``cl3``, ``usdinr``,
            ``usgg10yr``, ``gind5yr`` を含む）。

    Returns:
        pd.DataFrame: 日付 × :data:`STATE_FACTORS` の水準（ブレントはロール調整済み、``oil_inr`` = ブレント × USDINR）。

    Examples:
        >>> idx = pd.bdate_range("2017-01-02", periods=5)
        >>> d = pd.DataFrame({"co3": 50.0, "cl3": 48.0, "usdinr": 68.0, "usgg10yr": 2.4,
        ...                   "gind5yr": 6.5}, index=idx)
        >>> lv = daily_state_levels(d)
        >>> list(lv.columns), float(lv["oil_inr"].iloc[0])
        (['oil', 'oil_inr', 'us_rate', 'inr', 'in_rate'], 3400.0)
    """
    daily = drop_weekend_copies(daily)
    out = pd.DataFrame(index=daily.index)
    out["oil"] = roll_adjusted_brent(daily)
    out["oil_inr"] = out["oil"] * daily["usdinr"]
    out["us_rate"] = daily["usgg10yr"]
    out["inr"] = daily["usdinr"]
    out["in_rate"] = daily["gind5yr"]
    return out[list(STATE_FACTORS)]


def observation_changes(level: pd.Series, kind: str) -> pd.Series:
    """観測日ごとの変化（欠損と、前の観測と同じ値 = 休場日のコピーの行は除く）。

    Args:
        level (pd.Series): 日次の水準。
        kind (str): ``"log"``（対数変化）または ``"diff"``（差分）。

    Returns:
        pd.Series: 値が変わった観測日の変化。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
        >>> observation_changes(pd.Series([1.0, 1.0, 1.5, 1.2], index=idx), "diff").round(2).tolist()
        [0.5, -0.3]
    """
    s = level.dropna()
    s = s[s.ne(s.shift(1))]
    if kind == "log":
        return np.log(s).diff().dropna()
    if kind == "diff":
        return s.diff().dropna()
    raise ValueError(f"kind は 'log' か 'diff': {kind!r}")


def expanding_percentile(x: pd.Series, min_obs: int = PCT_MIN_OBS) -> pd.Series:
    """各時点の値の、その時点までの全観測（自分を含む）の中での順位パーセンタイル（拡張窓）。

    将来の値は使わない（:math:`t` の値は :math:`\\le t` の観測だけで決まる）。

    Args:
        x (pd.Series): 時系列（NaN は除いて数える）。
        min_obs (int): パーセンタイルを出すのに必要な観測数。

    Returns:
        pd.Series: 0〜1 のパーセンタイル（観測数が足りない時点は NaN）。

    Examples:
        >>> expanding_percentile(pd.Series([1.0, 3.0, 2.0, 0.5]), min_obs=2).tolist()
        [nan, 1.0, 0.6666666666666666, 0.25]
    """
    s = x.dropna()
    pct = s.expanding(min_periods=min_obs).rank(pct=True)
    return pct.reindex(x.index)


def _month_end(
    daily: pd.DataFrame, ref: pd.Series, global_lag: int = 1
) -> pd.DataFrame:
    """インド時間の列は :math:`L_t`、それ以外は :math:`L_t` の ``global_lag`` 営業日前の値を月末に取る。

    Args:
        daily (pd.DataFrame): 日付 × :data:`STATE_FACTORS` の列。
        ref (pd.Series): 月末 → :math:`L_t`。
        global_lag (int): 海外系列のずらし（営業日）。

    Returns:
        pd.DataFrame: 月末 × 列。
    """
    india = [c for c in daily.columns if c in INDIA_TIME_STATE_FACTORS]
    other = [c for c in daily.columns if c not in INDIA_TIME_STATE_FACTORS]
    parts = []
    if india:
        parts.append(month_end_values(daily[india], 0, ref=ref))
    if other:
        parts.append(month_end_values(daily[other], global_lag, ref=ref))
    return pd.concat(parts, axis=1)[list(daily.columns)]


def build_states(
    daily: pd.DataFrame,
    trading_days: pd.DatetimeIndex | None = None,
    global_lag: int = 1,
    rv_window: int = RV_WINDOW,
    pct_min_obs: int = PCT_MIN_OBS,
) -> dict[str, pd.DataFrame]:
    """月末 :math:`t` に確定するマクロの状態（方向・ボラ）と、月 :math:`t` の実現変化。

    - ``level``: 月末の水準（インド時間は :math:`L_t`、海外は :math:`L_t` − 1 営業日）。
    - ``chg``: 月 :math:`t` の変化（``level`` の前月末からの対数変化、金利は %pt の差）。月 :math:`t+1` の
      リターンと同じ期間の変化は ``chg.shift(-1)``。
    - ``sigma_d``: 直近 :data:`SIGMA_WINDOW` 観測日の日次変化の標準偏差。
    - ``z6`` / ``z12``: :math:`z_k = \\Delta_k \\mathrm{level} / (\\sigma_d \\sqrt{21 k})`（ボラ調整した k か月モメンタム）。
    - ``dir``: :math:`(z_6 + z_{12}) / 2`。
    - ``rv``: 直近 ``rv_window`` 観測日の実現ボラ（年率）。
    - ``vol_pct``: ``rv`` の、その日までの日次の ``rv`` の中での順位（拡張窓パーセンタイル）。

    Args:
        daily (pd.DataFrame): :func:`market_states.load_macro` の出力。
        trading_days (pd.DatetimeIndex | None): インドの営業日（``load_panel(...).days``）。
        global_lag (int): 海外系列を何営業日前の値にするか。
        rv_window (int): 実現ボラの窓（観測日）。
        pct_min_obs (int): パーセンタイルに必要な日次の観測数。

    Returns:
        dict[str, pd.DataFrame]: 上のキー → 月末 × :data:`STATE_FACTORS`。

    Examples:
        >>> st = build_states(load_macro("data/macro/daily.pkl"), panel.days)  # doctest: +SKIP
        >>> st["dir"].loc["2022-06-30"]  # doctest: +SKIP
    """
    clean = drop_weekend_copies(daily)
    ref = macro_reference_days(clean, trading_days)
    lv = daily_state_levels(clean)
    sigma, rv, pct = {}, {}, {}
    for f in STATE_FACTORS:
        kind = "diff" if f in RATE_STATE_FACTORS else "log"
        r = observation_changes(lv[f], kind)
        sigma[f] = r.rolling(SIGMA_WINDOW, min_periods=SIGMA_MIN_OBS).std()
        rv[f] = r.rolling(rv_window, min_periods=RV_MIN_OBS).std() * np.sqrt(252)
        pct[f] = expanding_percentile(rv[f], pct_min_obs)
    level = _month_end(lv, ref, global_lag)
    out: dict[str, pd.DataFrame] = {"level": level}
    chg = pd.DataFrame(index=level.index)
    for f in STATE_FACTORS:
        x = level[f]
        chg[f] = x.diff() if f in RATE_STATE_FACTORS else np.log(x).diff()
    out["chg"] = chg
    for name, d in (("sigma_d", sigma), ("rv", rv), ("vol_pct", pct)):
        out[name] = _month_end(pd.DataFrame(d), ref, global_lag)
    for k in MOM_HORIZONS:
        z = pd.DataFrame(index=level.index)
        for f in STATE_FACTORS:
            x = level[f] if f in RATE_STATE_FACTORS else np.log(level[f])
            z[f] = (x - x.shift(k)) / (out["sigma_d"][f] * np.sqrt(DAYS_PER_MONTH * k))
        out[f"z{k}"] = z
    out["dir"] = sum(out[f"z{k}"] for k in MOM_HORIZONS) / len(MOM_HORIZONS)
    return out


def external_vulnerability(
    states: Mapping[str, pd.DataFrame],
    factors: Sequence[str] = OVERLAY_FACTORS,
    adverse_sign: Mapping[str, float] = ADVERSE_SIGN,
) -> pd.DataFrame:
    """対外脆弱性の合成状態（原油 INR 建て・米金利・INR の「不利な向き」の平均）。

    Args:
        states (Mapping[str, pd.DataFrame]): :func:`build_states` の出力。
        factors (Sequence[str]): 使う系列。
        adverse_sign (Mapping[str, float]): 不利な向き。

    Returns:
        pd.DataFrame: 月末 × (``dir`` = 不利な向きに揃えた方向 z の平均, ``vol_pct`` = パーセンタイルの平均)。
        ``dir`` が正 = インドにとって不利な向きのトレンド。

    Examples:
        >>> me = pd.to_datetime(["2020-01-31"])
        >>> st = {"dir": pd.DataFrame({"a": [1.0], "b": [-0.5]}, index=me),
        ...       "vol_pct": pd.DataFrame({"a": [0.9], "b": [0.5]}, index=me)}
        >>> external_vulnerability(st, ["a", "b"], {"a": 1.0, "b": -1.0}).round(2).iloc[0].tolist()
        [0.75, 0.7]
    """
    d = sum(states["dir"][f] * adverse_sign[f] for f in factors) / len(factors)
    v = sum(states["vol_pct"][f] for f in factors) / len(factors)
    return pd.DataFrame({"dir": d, "vol_pct": v})


# ---------------------------------------------------------------------------
# レジーム（ヒステリシス付き）
# ---------------------------------------------------------------------------


def trend_state(
    z: pd.Series, enter: float = Z_ENTER, exit_: float = Z_EXIT
) -> pd.Series:
    """方向の z からトレンドの状態（+1 / −1 / 0）を決める（ヒステリシス付き）。

    トレンドなし（0）から |z| > ``enter`` で入り、入った向きの z が ``exit_`` を下回るまで続く。
    抜けた月に逆向きの |z| > ``enter`` なら、そのまま逆向きのトレンドに入る。``enter == exit_`` なら
    ヒステリシスなし。z が NaN の月は NaN で、状態は 0 に戻す。

    Args:
        z (pd.Series): 月末の方向 z。
        enter (float): 入る閾値。
        exit_ (float): 抜ける閾値（``enter`` 以下）。

    Returns:
        pd.Series: +1 / −1 / 0（NaN あり）。

    Examples:
        >>> z = pd.Series([0.6, 0.4, 0.2, -0.6, -0.4])
        >>> trend_state(z).tolist()
        [1.0, 1.0, 0.0, -1.0, -1.0]
        >>> trend_state(z, 0.5, 0.5).tolist()
        [1.0, 0.0, 0.0, -1.0, 0.0]
    """
    if exit_ > enter:
        raise ValueError("exit_ は enter 以下にしてください")
    out = np.full(len(z), np.nan)
    state = 0.0
    for i, v in enumerate(z.to_numpy(dtype=float)):
        if not np.isfinite(v):
            state = 0.0
            continue
        if state != 0.0 and v * state < exit_:
            state = 0.0
        if state == 0.0 and abs(v) > enter:
            state = float(np.sign(v))
        out[i] = state
    return pd.Series(out, index=z.index)


def high_vol_state(
    pct: pd.Series, enter: float = VOL_ENTER, exit_: float = VOL_EXIT
) -> pd.Series:
    """ボラのパーセンタイルから高ボラの状態（1 / 0）を決める（ヒステリシス付き）。

    0 から ``pct >= enter`` で 1 に入り、``pct < exit_`` まで 1 が続く。NaN の月は NaN で、状態は 0 に戻す。

    Args:
        pct (pd.Series): 月末のボラのパーセンタイル（0〜1）。
        enter (float): 入る閾値。
        exit_ (float): 抜ける閾値（``enter`` 以下）。

    Returns:
        pd.Series: 1.0 / 0.0（NaN あり）。

    Examples:
        >>> p = pd.Series([0.75, 0.65, 0.55, 0.72])
        >>> high_vol_state(p).tolist()
        [1.0, 1.0, 0.0, 1.0]
        >>> high_vol_state(p, 0.7, 0.7).tolist()
        [1.0, 0.0, 0.0, 1.0]
    """
    if exit_ > enter:
        raise ValueError("exit_ は enter 以下にしてください")
    out = np.full(len(pct), np.nan)
    state = 0.0
    for i, v in enumerate(pct.to_numpy(dtype=float)):
        if not np.isfinite(v):
            state = 0.0
            continue
        if state == 1.0 and v < exit_:
            state = 0.0
        if state == 0.0 and v >= enter:
            state = 1.0
        out[i] = state
    return pd.Series(out, index=pct.index)


def classify_regime(
    direction: pd.Series,
    vol_pct: pd.Series,
    adverse_sign: float = 1.0,
    hysteresis: bool = True,
) -> pd.DataFrame:
    """PM の 3 レジーム（閾値は固定）。

    | レジーム | 条件 | 傾斜 |
    | --- | --- | --- |
    | ``trend`` | トレンドあり（|z| > 0.5）かつ低ボラ（< 70 パーセンタイル） | :math:`S = \\beta \\times Dir` |
    | ``stress`` | 高ボラ（≥ 70 パーセンタイル）かつ不利な向きのトレンド | 防御フィルター |
    | ``none`` | それ以外（|z| ≤ 0.5、または高ボラで有利な向き） | なし |

    高ボラで有利な向きのトレンド（例: 原油の急落）は、PM の表に無いので「傾斜なし」にする（高ボラでは
    トレンドの信頼度が低い、という設計の前提に従う）。ヒステリシスありは、トレンドが |z| > 0.5 で入り
    |z| < 0.3 で抜け、高ボラが 70 で入り 60 で抜ける。なしは入りと抜けが同じ（0.5 / 70）。

    Args:
        direction (pd.Series): 方向 z（月末）。
        vol_pct (pd.Series): ボラのパーセンタイル（月末）。
        adverse_sign (float): インドにとって不利な向き（+1 = 上昇が不利）。
        hysteresis (bool): ヒステリシスを入れるか。

    Returns:
        pd.DataFrame: 月末 × (``regime``（``trend`` / ``stress`` / ``none``、状態が作れない月は NaN）,
        ``trend``（+1 / −1 / 0）, ``high_vol``（1 / 0）)。

    Examples:
        >>> d = pd.Series([0.6, 0.6, -0.6, 0.1])
        >>> v = pd.Series([0.2, 0.8, 0.8, 0.8])
        >>> classify_regime(d, v)["regime"].tolist()
        ['trend', 'stress', 'none', 'none']
    """
    z_exit = Z_EXIT if hysteresis else Z_ENTER
    v_exit = VOL_EXIT if hysteresis else VOL_ENTER
    tr = trend_state(direction, Z_ENTER, z_exit)
    hv = high_vol_state(vol_pct, VOL_ENTER, v_exit)
    ok = tr.notna() & hv.notna()
    reg = pd.Series("none", index=direction.index, dtype=object)
    reg[(hv == 1) & (tr == adverse_sign)] = "stress"
    reg[(hv == 0) & (tr != 0)] = "trend"
    reg[~ok] = np.nan
    return pd.DataFrame({"regime": reg, "trend": tr, "high_vol": hv})


def switches_per_year(labels: pd.Series) -> float:
    """状態ラベルが前月から変わった回数の年率（欠損の月は数えない）。

    Args:
        labels (pd.Series): 月次のラベル。

    Returns:
        float: 年あたりの切り替え回数。

    Examples:
        >>> round(switches_per_year(pd.Series(["a", "a", "b", "a"] * 3)), 3)
        6.545
    """
    s = labels.dropna()
    if len(s) < 2:
        return float("nan")
    n = int((s != s.shift(1)).iloc[1:].sum())
    return n / (len(s) - 1) * 12


# ---------------------------------------------------------------------------
# Fama–MacBeth（1 段目）と予測回帰（2 段目）
# ---------------------------------------------------------------------------


def cross_section_coefs(
    y: pd.DataFrame,
    xs: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame | None = None,
    min_obs: int = 50,
) -> pd.DataFrame:
    """月次の横断面 OLS（Fama–MacBeth の 1 段目）: :math:`y_{i} = a + \\sum_k \\lambda_k x_{k,i} + e_i`。

    説明変数はそのままの単位で入れる（ベータなら :math:`\\lambda` はファクターの変化の単位）。どれかが
    欠損の銘柄は落とす。

    Args:
        y (pd.DataFrame): 日付（スコア月 :math:`t`）× 銘柄の翌月リターン（小数）。
        xs (Mapping[str, pd.DataFrame]): 説明変数（日付 × 銘柄）。
        universe (pd.DataFrame | None): 対象銘柄（非 NaN が対象）。``None`` なら ``y`` のある銘柄すべて。
        min_obs (int): 回帰に必要な最小銘柄数。

    Returns:
        pd.DataFrame: 日付 × (``const`` + 説明変数) の係数。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> b = pd.DataFrame(rng.normal(size=(2, 200)), index=idx)
        >>> y = 0.01 + 0.05 * b
        >>> cross_section_coefs(y, {"b": b}).round(3)["b"].tolist()
        [0.05, 0.05]
    """
    names = list(xs)
    xa = [
        v.reindex(index=y.index, columns=y.columns).to_numpy(float) for v in xs.values()
    ]
    ya = y.to_numpy(float)
    ua = (
        np.ones(ya.shape, bool)
        if universe is None
        else universe.reindex(index=y.index, columns=y.columns).notna().to_numpy()
    )
    out = {}
    for i, d in enumerate(y.index):
        m = ua[i] & np.isfinite(ya[i])
        for x in xa:
            m &= np.isfinite(x[i])
        if m.sum() < max(min_obs, len(names) + 2):
            continue
        X = np.column_stack([np.ones(m.sum())] + [x[i][m] for x in xa])
        out[d] = np.linalg.lstsq(X, ya[i][m], rcond=None)[0]
    return pd.DataFrame(out, index=["const", *names]).T


def interaction_design(direction: pd.Series, vol_pct: pd.Series) -> pd.DataFrame:
    """2 段目の説明変数: ``dir``、``vol`` = パーセンタイル − 0.5、``dir_x_vol``。

    Args:
        direction (pd.Series): 方向 z。
        vol_pct (pd.Series): ボラのパーセンタイル。

    Returns:
        pd.DataFrame: 月末 × (``dir``, ``vol``, ``dir_x_vol``)。

    Examples:
        >>> interaction_design(pd.Series([1.0]), pd.Series([0.9])).round(2).iloc[0].tolist()
        [1.0, 0.4, 0.4]
    """
    v = vol_pct - 0.5
    return pd.DataFrame({"dir": direction, "vol": v, "dir_x_vol": direction * v})


def expanding_oos(y: pd.Series, x: pd.DataFrame, min_train: int = 36) -> pd.DataFrame:
    """拡張窓の OOS 予測（毎月、その時点で既知の組だけで OLS を推定し、当月の ``x`` で予測する）。

    ``y`` はスコア月 :math:`t` で日付を付けた「月 :math:`t+1` に実現する値」。月末 :math:`t` に分かっているのは
    :math:`s \\le t-1` の ``y_s`` なので、:math:`t` の予測は :math:`s < t` の組だけで推定する。

    Args:
        y (pd.Series): 被説明（スコア月の日付）。
        x (pd.DataFrame): 説明変数（同じ日付、月末 :math:`t` に確定）。
        min_train (int): 推定に必要な組の数。

    Returns:
        pd.DataFrame: 日付 × (``actual``, ``model``, ``mean``（過去平均）, ``zero``)。予測できない月は除く。

    Examples:
        >>> rng = np.random.default_rng(1)
        >>> xx = pd.DataFrame({"a": rng.normal(size=120)})
        >>> yy = 0.5 * xx["a"] + rng.normal(scale=0.1, size=120)
        >>> res = expanding_oos(yy, xx, min_train=36)
        >>> len(res), round(oos_r2(res["actual"], res["model"], res["zero"]), 2) > 0.9
        (84, True)
    """
    df = pd.concat([y.rename("__y"), x], axis=1)
    xcols = list(x.columns)
    rows = {}
    for i in range(len(df)):
        xi = df[xcols].iloc[i]
        if xi.isna().any() or not np.isfinite(df["__y"].iloc[i]):
            continue
        train = df.iloc[:i].dropna()
        if len(train) < min_train:
            continue
        X = np.column_stack([np.ones(len(train)), train[xcols].to_numpy(float)])
        b = np.linalg.lstsq(X, train["__y"].to_numpy(float), rcond=None)[0]
        rows[df.index[i]] = {
            "actual": float(df["__y"].iloc[i]),
            "model": float(b[0] + xi.to_numpy(float) @ b[1:]),
            "mean": float(train["__y"].mean()),
            "zero": 0.0,
        }
    return pd.DataFrame(rows).T


def oos_r2(actual: pd.Series, pred: pd.Series, bench: pd.Series) -> float:
    """OOS R² = 1 − Σ(実現 − 予測)² / Σ(実現 − ベンチマーク)²。

    Args:
        actual (pd.Series): 実現値。
        pred (pd.Series): モデルの予測。
        bench (pd.Series): ベンチマークの予測（0 や過去平均）。

    Returns:
        float: OOS R²（正ならベンチマークより誤差が小さい）。

    Examples:
        >>> a = pd.Series([1.0, -1.0]); oos_r2(a, a * 0.5, a * 0.0)
        0.75
    """
    e1 = ((actual - pred) ** 2).sum()
    e0 = ((actual - bench) ** 2).sum()
    return float(1 - e1 / e0) if e0 > 0 else float("nan")


def clark_west(
    actual: pd.Series, pred: pd.Series, bench: pd.Series, lags: int = 6
) -> tuple[float, float]:
    """Clark–West（2007）の入れ子モデルの MSPE 比較（片側、H1 = モデルの方が良い）。

    :math:`f_t = (y - \\hat y_0)^2 - [(y - \\hat y_1)^2 - (\\hat y_0 - \\hat y_1)^2]` の平均の Newey–West t 値。

    Args:
        actual (pd.Series): 実現値。
        pred (pd.Series): 大きいモデルの予測。
        bench (pd.Series): 入れ子の小さいモデル（0・過去平均）の予測。
        lags (int): NW のラグ。

    Returns:
        tuple[float, float]: (t 値, 片側 p 値)。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> a = pd.Series(rng.normal(size=200))
        >>> t, p = clark_west(a, a * 0.8, a * 0.0)
        >>> p < 0.01
        True
    """
    f = (actual - bench) ** 2 - ((actual - pred) ** 2 - (bench - pred) ** 2)
    t = newey_west_t(f, lags)
    return t, float(1 - norm.cdf(t)) if np.isfinite(t) else float("nan")


def hac_regression(y: pd.Series, x: pd.DataFrame, lags: int = 6) -> pd.DataFrame:
    """定数項付き OLS と Newey–West 標準誤差（``alphaeval.event.ols_newey_west`` に R² と観測数を足す）。

    Args:
        y (pd.Series): 被説明。
        x (pd.DataFrame): 説明変数。
        lags (int): NW のラグ。

    Returns:
        pd.DataFrame: 行 = 係数名、列 = ``coef`` / ``se`` / ``t``。``attrs`` に ``r2`` と ``n``。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> xx = pd.DataFrame({"a": rng.normal(size=300)})
        >>> res = hac_regression(2 * xx["a"] + rng.normal(size=300), xx)
        >>> round(res.loc["a", "coef"], 1), res.attrs["n"]
        (2.0, 300)
    """
    res = ols_newey_west(y, x, lags)
    df = pd.concat([y.rename("__y"), x], axis=1).dropna()
    X = np.column_stack([np.ones(len(df)), df[list(x.columns)].to_numpy(float)])
    yy = df["__y"].to_numpy(float)
    e = yy - X @ res["coef"].to_numpy()
    tss = ((yy - yy.mean()) ** 2).sum()
    res.attrs["r2"] = float(1 - (e**2).sum() / tss) if tss > 0 else float("nan")
    res.attrs["n"] = len(df)
    return res


def moreira_muir_scale(rv: pd.Series, cap: float = 1.0, min_obs: int = 12) -> pd.Series:
    """Moreira–Muir 型のボラ・スケール :math:`\\min(\\text{cap}, \\bar\\sigma^2_t / \\sigma^2_t)`。

    :math:`\\bar\\sigma^2_t` は :math:`t` までの月末の実現分散の拡張窓の中央値（先読みなし）。``cap = 1`` なら
    高ボラのときだけ縮める（低ボラで増やさない）。

    Args:
        rv (pd.Series): 月末の実現ボラ。
        cap (float): 上限。
        min_obs (int): 中央値に必要な月数。

    Returns:
        pd.Series: 0〜``cap`` のスケール。

    Examples:
        >>> moreira_muir_scale(pd.Series([1.0, 1.0, 2.0, 0.5]), min_obs=2).tolist()
        [nan, 1.0, 0.25, 1.0]
    """
    var = rv**2
    c = var.expanding(min_periods=min_obs).median()
    return (c / var).clip(upper=cap)


# ---------------------------------------------------------------------------
# 銘柄のシグナル（傾斜・防御フィルター）とオーバーレイ
# ---------------------------------------------------------------------------


def standardize_cs(x: pd.DataFrame) -> pd.DataFrame:
    """各月の横断面の標準偏差で割る（平均は引かない: 部分ベータの 0 = 市場と同じ反応、を保つ）。

    Args:
        x (pd.DataFrame): 日付 × 銘柄。

    Returns:
        pd.DataFrame: 同じ形。

    Examples:
        >>> standardize_cs(pd.DataFrame([[1.0, 3.0]])).round(3).iloc[0].tolist()
        [0.707, 2.121]
    """
    return x.div(x.std(axis=1), axis=0)


def trend_tilt(
    beta_std: pd.DataFrame,
    direction: pd.Series,
    active: pd.Series,
    asymmetric: bool = False,
    cap: float = DIR_CAP,
) -> pd.DataFrame:
    """トレンド局面の傾斜 :math:`S_i = \\beta_i \\times Dir`（|Dir| は ``cap`` で抑え、``cap`` で割る）。

    ``asymmetric`` なら負の部分だけ残す（ロングオンリー: 予想される動きで損をする銘柄だけを減らし、
    得をする銘柄は買い増さない）。

    Args:
        beta_std (pd.DataFrame): 日付 × 銘柄の標準化ベータ（:func:`standardize_cs`）。
        direction (pd.Series): 方向 z。
        active (pd.Series): トレンド局面か（1 / 0）。
        asymmetric (bool): 非対称（負の部分だけ）にするか。
        cap (float): |Dir| の上限。

    Returns:
        pd.DataFrame: 傾斜（局面外は 0、ベータの無い銘柄は NaN）。

    Examples:
        >>> b = pd.DataFrame([[1.0, -1.0]], index=[0])
        >>> trend_tilt(b, pd.Series([1.0]), pd.Series([1.0])).iloc[0].tolist()
        [0.5, -0.5]
        >>> trend_tilt(b, pd.Series([1.0]), pd.Series([1.0]), asymmetric=True).iloc[0].tolist()
        [0.0, -0.5]
    """
    d = direction.reindex(beta_std.index).clip(-cap, cap) / cap
    a = active.reindex(beta_std.index).fillna(0.0)
    s = beta_std.mul((d * a).fillna(0.0), axis=0)
    return s.clip(upper=0.0) if asymmetric else s


def stress_penalty(
    beta_std: pd.DataFrame, active: pd.Series, adverse_sign: float = 1.0
) -> pd.DataFrame:
    """ストレス局面の防御フィルター: 不利な向きの動きで損をする銘柄（:math:`\\beta \\cdot a < 0`）だけに負の値。

    中立・得をする銘柄は 0（動かさない）。

    Args:
        beta_std (pd.DataFrame): 標準化ベータ。
        active (pd.Series): ストレス局面か（1 / 0）。
        adverse_sign (float): 不利な向き（+1 = 上昇が不利）。

    Returns:
        pd.DataFrame: :math:`-\\max(0, -a \\beta)`（局面外は 0）。

    Examples:
        >>> b = pd.DataFrame([[1.0, -2.0, 0.0]], index=[0])
        >>> (stress_penalty(b, pd.Series([1.0])).iloc[0] + 0.0).tolist()
        [0.0, -2.0, 0.0]
    """
    a = active.reindex(beta_std.index).fillna(0.0)
    hurt = (-adverse_sign * beta_std).clip(lower=0.0)
    return -hurt.mul(a, axis=0) + 0.0


def sum_overlays(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """オーバーレイの和（欠損は 0 として足す。全部欠損の銘柄・月は NaN）。

    Args:
        parts (Sequence[pd.DataFrame]): 日付 × 銘柄。

    Returns:
        pd.DataFrame: 和。

    Examples:
        >>> a = pd.DataFrame([[1.0, np.nan]]); b = pd.DataFrame([[1.0, np.nan]])
        >>> sum_overlays([a, b]).iloc[0].tolist()
        [2.0, nan]
    """
    idx = parts[0].index
    cols = parts[0].columns
    for p in parts[1:]:
        idx, cols = idx.union(p.index), cols.union(p.columns)
    al = [p.reindex(index=idx, columns=cols) for p in parts]
    total = sum(p.fillna(0.0) for p in al)
    any_ok = sum(p.notna().astype(int) for p in al) > 0
    return total.where(any_ok)


def apply_overlay(
    base: pd.DataFrame,
    overlay: pd.DataFrame,
    weight: float,
    universe: pd.DataFrame,
    clip: float = OVERLAY_CLIP,
) -> pd.DataFrame:
    """``Blom(base) + weight × clip(overlay)``（オーバーレイの無い銘柄・月は 0 を足す）。

    Args:
        base (pd.DataFrame): 元のスコア（``comp_ew``）。
        overlay (pd.DataFrame): オーバーレイ（標準化ベータの単位）。
        weight (float): 重み（0.11 で概ね 90:10）。
        universe (pd.DataFrame): ユニバース（非 NaN が構成銘柄）。
        clip (float): オーバーレイの上下限。

    Returns:
        pd.DataFrame: 合成スコア（ユニバースの形、``base`` の無い銘柄は NaN）。

    Examples:
        >>> u = pd.DataFrame([[1.0, 1.0, 1.0]], index=[0])
        >>> s = apply_overlay(pd.DataFrame([[1.0, 2.0, 3.0]], index=[0]),
        ...                   pd.DataFrame([[0.0, 0.0, -10.0]], index=[0]), 1.0, u)
        >>> s.round(3).iloc[0].tolist()
        [-0.869, 0.0, -2.131]
    """
    z = blom(
        base.reindex(index=universe.index, columns=universe.columns).where(
            universe.notna()
        )
    )
    o = overlay.reindex(index=z.index, columns=z.columns).fillna(0.0).clip(-clip, clip)
    return (z + weight * o).where(z.notna())


def regime_overlays(
    beta_std: Mapping[str, pd.DataFrame],
    states: Mapping[str, pd.DataFrame],
    trend_factors: Sequence[str],
    stress_factors: Sequence[str],
    hysteresis: bool = True,
    asymmetric: bool = False,
    adverse_sign: Mapping[str, float] = ADVERSE_SIGN,
) -> dict[str, pd.DataFrame]:
    """系列ごとのレジーム（:func:`classify_regime`）から、トレンドの傾斜と防御フィルターを作って足す。

    Args:
        beta_std (Mapping[str, pd.DataFrame]): 系列 → 標準化ベータ（日付 × 銘柄、日付は月末）。
        states (Mapping[str, pd.DataFrame]): :func:`build_states` の出力。
        trend_factors (Sequence[str]): 傾斜に使う系列。
        stress_factors (Sequence[str]): 防御フィルターに使う系列。
        hysteresis (bool): ヒステリシスを入れるか。
        asymmetric (bool): 傾斜を非対称（負の部分だけ）にするか。
        adverse_sign (Mapping[str, float]): 不利な向き。

    Returns:
        dict[str, pd.DataFrame]: ``tilt`` / ``penalty``（日付 × 銘柄）と ``regime``（日付 × 系列のラベル）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> b = {"oil": pd.DataFrame([[1.0, -1.0], [1.0, -1.0]], index=idx)}
        >>> st = {"dir": pd.DataFrame({"oil": [1.0, 1.0]}, index=idx),
        ...       "vol_pct": pd.DataFrame({"oil": [0.2, 0.9]}, index=idx)}
        >>> o = regime_overlays(b, st, ["oil"], ["oil"])
        >>> o["tilt"].iloc[:, 0].tolist(), (o["penalty"].iloc[:, 1] + 0.0).tolist()
        ([0.5, 0.0], [0.0, -1.0])
    """
    idx = next(iter(beta_std.values())).index
    regimes, tilts, pens = {}, [], []
    for f in dict.fromkeys([*trend_factors, *stress_factors]):
        r = classify_regime(
            states["dir"][f], states["vol_pct"][f], adverse_sign[f], hysteresis
        )["regime"].reindex(idx)
        regimes[f] = r
        if f in trend_factors:
            d = states["dir"][f].reindex(idx)
            tilts.append(
                trend_tilt(beta_std[f], d, (r == "trend").astype(float), asymmetric)
            )
        if f in stress_factors:
            pens.append(
                stress_penalty(
                    beta_std[f], (r == "stress").astype(float), adverse_sign[f]
                )
            )
    zero = next(iter(beta_std.values())) * 0.0
    return {
        "tilt": sum_overlays(tilts) if tilts else zero,
        "penalty": sum_overlays(pens) if pens else zero,
        "regime": pd.DataFrame(regimes),
    }


def ev_regime(
    states: Mapping[str, pd.DataFrame],
    factors: Sequence[str] = OVERLAY_FACTORS,
    hysteresis: bool = True,
) -> pd.DataFrame:
    """対外脆弱性の合成状態（:func:`external_vulnerability`）のレジーム。

    合成の ``dir`` は不利な向きに揃えてあるので、``adverse_sign = +1`` で :func:`classify_regime` に渡す。

    Args:
        states (Mapping[str, pd.DataFrame]): :func:`build_states` の出力。
        factors (Sequence[str]): 合成に使う系列。
        hysteresis (bool): ヒステリシスを入れるか。

    Returns:
        pd.DataFrame: :func:`classify_regime` の出力。

    Examples:
        >>> r = ev_regime(st)  # doctest: +SKIP
    """
    ev = external_vulnerability(states, factors)
    return classify_regime(ev["dir"], ev["vol_pct"], 1.0, hysteresis)


def leverage_penalty(
    leverage: pd.DataFrame,
    sector: pd.DataFrame,
    active: pd.Series,
    exclude_sectors: Sequence[int] = (40,),
) -> pd.DataFrame:
    """外貨建て債務の **代理** の防御フィルター: 金融を除く銘柄の負債比率の Blom スコアの正の部分に負の値。

    外貨建て債務（ECB・FCCB）の銘柄別データはこのリポジトリに無いので、総負債 / 総資産（``core/td_ta``）
    で代える（外貨建てかどうかは分からない）。銀行・NBFC（GICS 40）は負債比率の意味が違うので除く。

    Args:
        leverage (pd.DataFrame): 日付 × 銘柄の負債比率。
        sector (pd.DataFrame): 日付 × 銘柄の GICS セクター（2 桁）。
        active (pd.Series): 局面の真偽値（1 / 0）。
        exclude_sectors (Sequence[int]): 除くセクター。

    Returns:
        pd.DataFrame: :math:`-\\max(0, \\mathrm{Blom}(lev))`（局面外・除外セクターは 0）。

    Examples:
        >>> idx = [0]
        >>> lev = pd.DataFrame([[0.1, 0.5, 0.9, 0.9]], index=idx)
        >>> sec = pd.DataFrame([[20, 20, 20, 40]], index=idx)
        >>> (leverage_penalty(lev, sec, pd.Series([1.0], index=idx)).round(3).iloc[0] + 0.0).tolist()
        [0.0, 0.0, -0.869, 0.0]
    """
    keep = ~sector.isin(list(exclude_sectors)) & sector.notna()
    z = blom(leverage.where(keep)).clip(lower=0.0).fillna(0.0)
    a = active.reindex(z.index).fillna(0.0)
    return -z.mul(a, axis=0) + 0.0


def continuous_signal(
    betas: Mapping[str, pd.DataFrame],
    expected: pd.DataFrame,
    scale: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """連続版のシグナル :math:`S_i = \\sum_f \\beta_{i,f} \\, E_t[\\lambda_f] \\, c_{f,t}`（予想リターンの単位）。

    Args:
        betas (Mapping[str, pd.DataFrame]): 系列 → ベータ（ファクターの変化の単位。標準化しない）。
        expected (pd.DataFrame): 月末 × 系列の :math:`E_t[\\lambda_{t+1}]`（OOS 予測）。
        scale (pd.DataFrame | None): 月末 × 系列のボラ・スケール（:func:`moreira_muir_scale`）。``None`` なら 1。

    Returns:
        pd.DataFrame: 日付 × 銘柄。予測の無い系列は足さない。

    Examples:
        >>> idx = [0]
        >>> b = {"a": pd.DataFrame([[1.0, -1.0]], index=idx)}
        >>> continuous_signal(b, pd.DataFrame({"a": [0.02]}, index=idx),
        ...                   pd.DataFrame({"a": [0.5]}, index=idx)).iloc[0].tolist()
        [0.01, -0.01]
    """
    parts = []
    for f, b in betas.items():
        e = expected[f].reindex(b.index)
        c = scale[f].reindex(b.index) if scale is not None else 1.0
        parts.append(b.mul(e * c, axis=0))
    return sum_overlays(parts)


def normalize_by_history(signal: pd.DataFrame, min_obs: int = 12) -> pd.DataFrame:
    """シグナルを「その月までの横断面 SD の中央値」で割る（大きさの時間変化を残したまま単位をそろえる）。

    Args:
        signal (pd.DataFrame): 日付 × 銘柄。
        min_obs (int): 中央値に必要な月数（足りない月は NaN）。

    Returns:
        pd.DataFrame: 同じ形。

    Examples:
        >>> s = pd.DataFrame([[1.0, -1.0], [2.0, -2.0], [1.0, -1.0]])
        >>> normalize_by_history(s, 1).round(3)[0].tolist()
        [0.707, 0.943, 0.707]
    """
    sd = signal.std(axis=1)
    sd = sd.where(sd > 0)
    med = sd.expanding(min_periods=min_obs).median()
    return signal.div(med, axis=0)


# ---------------------------------------------------------------------------
# 評価（左裾・エピソード）
# ---------------------------------------------------------------------------


def cvar(x: pd.Series, q: float = 0.1) -> float:
    """下側 ``q`` の平均（CVaR / 期待ショートフォール、符号はそのまま）。

    Args:
        x (pd.Series): 月次の系列。
        q (float): 下側の割合。

    Returns:
        float: 最悪 ``ceil(q × n)`` か月の平均。

    Examples:
        >>> cvar(pd.Series(np.arange(10.0)), 0.2)
        0.5
    """
    v = np.sort(pd.Series(x).dropna().to_numpy(float))
    if len(v) == 0:
        return float("nan")
    k = max(int(np.ceil(q * len(v))), 1)
    return float(v[:k].mean())


def drawdown_additive(x: pd.Series) -> float:
    """累和（超過リターンの累積）の最大ドローダウン（負の値）。

    Args:
        x (pd.Series): 月次の超過リターン。

    Returns:
        float: 最大ドローダウン。

    Examples:
        >>> round(drawdown_additive(pd.Series([0.1, -0.3, 0.1, -0.1])), 6)
        -0.3
    """
    c = pd.Series(x).fillna(0.0).cumsum()
    c = pd.concat([pd.Series([0.0]), c], ignore_index=True)
    return float((c - c.cummax()).min())


def episode_mask(
    index: pd.DatetimeIndex, start: str, end: str, score_month: bool = True
) -> np.ndarray:
    """エピソード（リターンの月で指定）に入る月の真偽値。

    Args:
        index (pd.DatetimeIndex): 月末の日付。
        start (str): 最初のリターン月（``"YYYY-MM"``）。
        end (str): 最後のリターン月。
        score_month (bool): ``index`` がスコア月（リターン月の 1 か月前）なら ``True``。

    Returns:
        np.ndarray: 真偽値。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-06-30"])
        >>> episode_mask(idx, "2020-02", "2020-06").tolist()
        [True, True, False]
    """
    ret_month = index + pd.offsets.MonthEnd(1) if score_month else index
    p = ret_month.to_period("M")
    return np.asarray((p >= pd.Period(start, "M")) & (p <= pd.Period(end, "M")))


def leave_one_episode_out(
    delta: pd.Series,
    episodes: Mapping[str, tuple[str, str]] = EPISODES,
    score_month: bool = True,
    lags: int = 6,
) -> pd.DataFrame:
    """各エピソードの寄与（Δ の合計に占める比率）と、そのエピソードを除いた平均・NW t。

    Args:
        delta (pd.Series): 月次の差（オーバーレイあり − なし など）。
        episodes (Mapping[str, tuple[str, str]]): 名前 → (最初, 最後) のリターン月。
        score_month (bool): ``delta`` の日付がスコア月か。
        lags (int): NW のラグ。

    Returns:
        pd.DataFrame: 行 = ``全期間`` + エピソード、列 = 月数・合計・寄与率・除いた平均・除いた t。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=24, freq="M")
        >>> d = pd.Series(0.0, index=idx); d.iloc[1:5] = 1.0
        >>> res = leave_one_episode_out(d, {"x": ("2020-03", "2020-06")})
        >>> res.loc["x", "寄与率"]
        1.0
    """
    d = delta.dropna()
    total = float(d.sum())
    rows = {
        "全期間": {
            "月数": len(d),
            "合計": total,
            "寄与率": 1.0,
            "除いた平均": float(d.mean()),
            "除いた t": newey_west_t(d, lags),
        }
    }
    for name, (s, e) in episodes.items():
        m = episode_mask(pd.DatetimeIndex(d.index), s, e, score_month)
        rest = d[~m]
        rows[name] = {
            "月数": int(m.sum()),
            "合計": float(d[m].sum()),
            "寄与率": float(d[m].sum() / total) if total != 0 else float("nan"),
            "除いた平均": float(rest.mean()),
            "除いた t": newey_west_t(rest, lags),
        }
    return pd.DataFrame(rows).T
