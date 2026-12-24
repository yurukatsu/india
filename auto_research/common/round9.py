"""第 9 ラウンドの部品: ニューラルネット、相場の状態、インド固有の出来事の拒否、時価総額の重み、合意の合成。

仕様は ``README.md`` §14.2（走らせる前に書いた）。

- :func:`walkforward_mlp`: 3 層の MLP を t014 と同じ時期・範囲で学び直す（t049）。
- :func:`market_states` / :func:`add_market_states`: 毎月 1 つの値の相場の状態（t050）。
- :func:`upper_lock_days` / :func:`bonus_split_days` / :func:`event_flags` / :func:`event_veto`: 値幅制限の上限の
  張り付き・無償増資 / 株式分割の権利落ちの後の新規の買いの拒否（t052）。
- :func:`cap_weight`: 学習の行の重み = √ 時価総額（t053）。
- :func:`consensus`: リッジと LightGBM の低い方 / 高い方（t054）。
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, ml
from .portfolio import cs_pct

#: 拒否で、スコアのパーセンタイルを抑える上限（t040・t047 と同じ）
VETO_CAP: float = 0.85
#: 値幅制限の帯
BANDS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20)
#: 拒否の窓（営業日）
WINDOW: int = 20
#: 無償増資・株式分割の表
CORP_ACTIONS: Path = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "event_studies"
    / "events"
    / "corporate_actions.csv"
)
#: MLP の隠れ層
MLP_HIDDEN: tuple[int, ...] = (32, 16, 8)


# --------------------------------------------------------------------------------------
# t049: MLP
# --------------------------------------------------------------------------------------


def _fit_mlp(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int
) -> np.ndarray:
    """MLP を 1 つ学んで予測する。

    Args:
        Xtr (np.ndarray): 学習の特徴量（中心化・欠損 0 済み）。
        ytr (np.ndarray): 学習の目的変数（中心化済み）。
        Xte (np.ndarray): 予測の特徴量。
        seed (int): 乱数種。

    Returns:
        np.ndarray: 予測値。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(400, 3)); y = X[:, 0] * 0.1
        >>> _fit_mlp(X, y, X[:5], 0).shape
        (5,)
    """
    from sklearn.neural_network import MLPRegressor

    reg = MLPRegressor(
        hidden_layer_sizes=MLP_HIDDEN,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=512,
        learning_rate_init=1e-3,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        random_state=seed,
    )
    reg.fit(Xtr, ytr)
    return reg.predict(Xte)


def walkforward_mlp(
    X: pd.DataFrame,
    y: pd.Series,
    h: int,
    seeds: tuple[int, ...] = ml.SEEDS,
) -> pd.DataFrame:
    """MLP を毎年末に学び直し、翌年 1〜12 月のスコアを作る（学習の範囲は :func:`ml.walkforward` と同じ）。

    入力はパーセンタイル − 0.5（欠損は 0）、目的変数は 3 か月先のパーセンタイル − 0.5。乱数種ごとの予測を
    月ごとのパーセンタイルにして平均する。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量（パーセンタイル）。
        y (pd.Series): (月, 銘柄) → 目的変数（パーセンタイル）。
        h (int): 目的変数の月数（学習に使える最後の月を決める）。
        seeds (tuple[int, ...]): 乱数種。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア（0〜1）。

    Examples:
        >>> s = walkforward_mlp(X, y, 3)  # doctest: +SKIP
    """
    months = data.score_months()
    month_idx = X.index.get_level_values("month")
    ym = y.index.get_level_values("month")
    preds = []
    for year in sorted(set(months.year)):
        t_sel = pd.Timestamp(f"{year - 1}-12-31")
        last_formation = t_sel - pd.offsets.MonthEnd(h)
        tr = y.loc[(ym >= ml.TRAIN_START) & (ym <= last_formation)].sort_index()
        Xtr = np.nan_to_num(X.reindex(tr.index).to_numpy() - 0.5)
        te_mask = (month_idx.year == year) & month_idx.isin(months)
        Xte_df = X.loc[te_mask]
        if Xte_df.empty:
            continue
        Xte = np.nan_to_num(Xte_df.to_numpy() - 0.5)
        acc = pd.Series(0.0, index=Xte_df.index)
        for seed in seeds:
            p = pd.Series(
                _fit_mlp(Xtr, tr.to_numpy() - 0.5, Xte, seed), index=Xte_df.index
            )
            acc += p.groupby(level="month").rank(pct=True) / len(seeds)
        preds.append(acc)
        print(f"  mlp {year}: train {len(tr):,}", flush=True)
    return pd.concat(preds).unstack("bid")


# --------------------------------------------------------------------------------------
# t050: 相場の状態
# --------------------------------------------------------------------------------------


def _monthly_compound(r: pd.Series) -> pd.Series:
    """日次リターンを月ごとに複利で積む（月末キー）。

    Args:
        r (pd.Series): 日付 → 日次リターン。

    Returns:
        pd.Series: 月末 → 月次リターン。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"])
        >>> _monthly_compound(pd.Series([0.1, 0.1, 0.0], index=idx)).round(2).tolist()
        [0.21, 0.0]
    """
    return np.expm1(np.log1p(r.fillna(0.0)).groupby(data.to_month_end(r.index)).sum())


@lru_cache(maxsize=1)
def market_states() -> pd.DataFrame:
    """毎月 1 つの値の相場の状態 6 本を返す（月 t の値は月 t の末までの情報だけ）。

    - ``mkt_r1`` / ``mkt_r12``: MSCI India（``cw_msci``）の 1・12 か月リターン。
    - ``mkt_vol3``: 同じ指数の直近 63 営業日の日次リターンの標準偏差（年率）。
    - ``disp1``: その月のユニバースの 1 か月リターンの横断面の標準偏差。
    - ``smb6``: ユニバース等ウェイト（``ew_imi``）− MSCI India の 6 か月リターン。
    - ``inr3``: INR/USD の 3 か月の対数差（正はルピー安）。

    Returns:
        pd.DataFrame: 月末 × 6 列。

    Examples:
        >>> list(market_states().columns)  # doctest: +SKIP
        ['mkt_r1', 'mkt_r12', 'mkt_vol3', 'disp1', 'smb6', 'inr3']
    """
    idx = data.daily("index")
    mkt_d = idx["cw_msci"]
    ew_d = idx["ew_imi"]
    m1 = _monthly_compound(mkt_d)
    e1 = _monthly_compound(ew_d)
    lm = np.log1p(m1)
    le = np.log1p(e1)
    vol = mkt_d.rolling(63, min_periods=40).std() * np.sqrt(252)
    vol_m = vol.groupby(data.to_month_end(vol.index)).last()
    r = data.returns("rtn")
    mem = data.members().reindex(index=r.index, columns=r.columns).fillna(False)
    disp = r.where(mem.astype(bool)).std(axis=1)
    fx = data.fx()
    out = pd.DataFrame(
        {
            "mkt_r1": m1,
            "mkt_r12": np.expm1(lm.rolling(12).sum()),
            "mkt_vol3": vol_m,
            "disp1": disp,
            "smb6": np.expm1(le.rolling(6).sum()) - np.expm1(lm.rolling(6).sum()),
            "inr3": np.log(fx).diff(3),
        }
    )
    return out.loc[out.index <= config.last_score_month()]


def add_market_states(X: pd.DataFrame) -> pd.DataFrame:
    """(月, 銘柄) × 特徴量の行列に、:func:`market_states` の 6 列を月で付ける。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。

    Returns:
        pd.DataFrame: 列を 6 本足した行列（行は同じ）。

    Examples:
        >>> add_market_states(X).shape[1] == X.shape[1] + 6  # doctest: +SKIP
        True
    """
    ms = market_states()
    months = X.index.get_level_values("month")
    extra = ms.reindex(months).to_numpy()
    out = X.copy()
    for j, c in enumerate(ms.columns):
        out[c] = extra[:, j]
    return out


# --------------------------------------------------------------------------------------
# t052: インド固有の出来事の拒否
# --------------------------------------------------------------------------------------


def upper_lock_days(
    ret: pd.DataFrame, close: pd.DataFrame, high: pd.DataFrame, tol: float = 0.003
) -> pd.DataFrame:
    """値幅制限の上限に張り付いた日（日次リターンが帯に近く、終値 = 高値）の印を返す。

    Args:
        ret (pd.DataFrame): 日次リターン。
        close (pd.DataFrame): 終値。
        high (pd.DataFrame): 高値。
        tol (float): 帯との差の許容。

    Returns:
        pd.DataFrame: 日付 × 銘柄の真偽。

    Examples:
        >>> i = pd.to_datetime(["2020-01-02", "2020-01-03"])
        >>> r = pd.DataFrame({"a": [0.0999, 0.08]}, index=i)
        >>> c = pd.DataFrame({"a": [110.0, 100.0]}, index=i)
        >>> h = pd.DataFrame({"a": [110.0, 101.0]}, index=i)
        >>> upper_lock_days(r, c, h)["a"].tolist()
        [True, False]
    """
    near = pd.DataFrame(False, index=ret.index, columns=ret.columns)
    for b in BANDS:
        near |= (ret - b).abs() <= tol
    at_high = close >= high * (1 - 1e-6)
    return (ret >= 0.019) & near & at_high & close.notna() & high.notna()


def bonus_split_days(days: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    """無償増資・株式分割の権利落ちの日（その日以降の最初の営業日）の印を返す。

    表は読み込んだ直後に、最終スコア月（封印中は 2021-12）より後の行を捨てる。

    Args:
        days (pd.DatetimeIndex): 営業日。
        columns (pd.Index): 銘柄。

    Returns:
        pd.DataFrame: 日付 × 銘柄の真偽。

    Examples:
        >>> f = bonus_split_days(data.daily("ret").index, data.daily("ret").columns)  # doctest: +SKIP
    """
    ca = pd.read_csv(CORP_ACTIONS, parse_dates=["date"])
    ca = ca.loc[ca["date"] <= config.last_score_month()]
    ca = ca.loc[(ca["kind"] == "bonus_split") & ca["bid"].isin(columns)]
    out = pd.DataFrame(False, index=days, columns=columns)
    pos = days.searchsorted(ca["date"].to_numpy())
    for p, b in zip(pos, ca["bid"], strict=True):
        if p < len(days):
            out.iat[p, out.columns.get_loc(b)] = True
    return out


def _monthly_window_any(flags: pd.DataFrame, window: int) -> pd.DataFrame:
    """各月の最終営業日までの直近 ``window`` 営業日に印があったかを、月末キーで返す。

    Args:
        flags (pd.DataFrame): 日付 × 銘柄の真偽。
        window (int): 営業日の数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の真偽。

    Examples:
        >>> i = pd.bdate_range("2020-01-01", periods=30)
        >>> f = pd.DataFrame({"a": [False] * 30}, index=i); f.iloc[20, 0] = True
        >>> _monthly_window_any(f, 20)["a"].tolist()
        [True, True]
    """
    roll = flags.astype(float).rolling(window, min_periods=1).max()
    return roll.groupby(data.to_month_end(roll.index)).last().astype(bool)


@lru_cache(maxsize=1)
def event_flags() -> dict[str, pd.DataFrame]:
    """月末 × 銘柄の印（直近 20 営業日の上限の張り付き・権利落ち）を返す。

    営業日は日次リターンのある銘柄が 50 以上の日。

    Returns:
        dict[str, pd.DataFrame]: ``lock``（上限の張り付き）、``bonus``（無償・分割の権利落ち）。

    Examples:
        >>> sorted(event_flags())  # doctest: +SKIP
        ['bonus', 'lock']
    """
    ret = data.daily("ret")
    days = ret.index[ret.notna().sum(axis=1) >= 50]
    ret = ret.loc[days]
    close = data.daily("close").reindex(index=days, columns=ret.columns)
    high = data.daily("high").reindex(index=days, columns=ret.columns)
    lock = upper_lock_days(ret, close, high)
    bonus = bonus_split_days(days, ret.columns)
    return {
        "lock": _monthly_window_any(lock, WINDOW),
        "bonus": _monthly_window_any(bonus, WINDOW),
    }


def event_veto(
    score: pd.DataFrame, kinds: tuple[str, ...] = ("lock", "bonus")
) -> pd.DataFrame:
    """直近 20 営業日に出来事のあった銘柄のパーセンタイルを :data:`VETO_CAP` に抑える（t052）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        kinds (tuple[str, ...]): 使う印（``"lock"``・``"bonus"``）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のパーセンタイル（ユニバース内）。

    Examples:
        >>> s = event_veto(score, ("lock",))  # doctest: +SKIP
    """
    pct = cs_pct(score)
    fl = event_flags()
    hit = pd.DataFrame(False, index=pct.index, columns=pct.columns)
    for k in kinds:
        hit |= (
            fl[k]
            .reindex(index=pct.index, columns=pct.columns)
            .fillna(False)
            .astype(bool)
        )
    return pct.where(~hit, np.minimum(pct, VETO_CAP))


# --------------------------------------------------------------------------------------
# t053: 時価総額の重み
# --------------------------------------------------------------------------------------


def cap_weight() -> Callable[[pd.Series], np.ndarray]:
    """学習の行の重み = √（浮動株時価総額）÷ その月の平均（欠損は月の中央値）を返す関数を作る。

    Returns:
        Callable[[pd.Series], np.ndarray]: 学習の目的変数（(月, 銘柄) の縦持ち）→ 行の重み。

    Examples:
        >>> fn = cap_weight()  # doctest: +SKIP
        >>> w = fn(y_train)  # doctest: +SKIP
    """
    cap = data.monthly("cap")

    def fn(tr: pd.Series) -> np.ndarray:
        idx = tr.index
        stacked = cap.stack()
        stacked.index.names = ["month", "bid"]
        c = np.sqrt(stacked.reindex(idx).clip(lower=0.0))
        months = idx.get_level_values("month")
        c = c.groupby(months).transform(lambda v: v.fillna(v.median()))
        c = c.fillna(float(np.nanmedian(c.to_numpy())))
        w = c / c.groupby(months).transform("mean")
        return w.to_numpy()

    return fn


# --------------------------------------------------------------------------------------
# t054: 合意の合成
# --------------------------------------------------------------------------------------


def consensus(
    ridge: pd.DataFrame, lgbm: pd.DataFrame, how: str = "min"
) -> pd.DataFrame:
    """2 つのスコアのパーセンタイルの低い方（``min``）か高い方（``max``）を返す。

    片方しか無い銘柄はその値を使う。

    Args:
        ridge (pd.DataFrame): 月末 × 銘柄のスコア。
        lgbm (pd.DataFrame): 月末 × 銘柄のスコア。
        how (str): ``"min"`` か ``"max"``。

    Returns:
        pd.DataFrame: 月末 × 銘柄のパーセンタイル。

    Raises:
        ValueError: ``how`` が ``"min"`` / ``"max"`` でないとき。

    Examples:
        >>> i = pd.to_datetime(["2020-01-31"])
        >>> a = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]}, index=i)
        >>> b = pd.DataFrame({"x": [3.0], "y": [2.0], "z": [1.0]}, index=i)
        >>> consensus(a, b).iloc[0].tolist()  # doctest: +SKIP
        [0.5, 1.0, 0.5]
    """
    if how not in ("min", "max"):
        raise ValueError(how)
    a, b = cs_pct(ridge), cs_pct(lgbm)
    a, b = a.align(b)
    stacked = np.stack([a.to_numpy(), b.to_numpy()])
    v = np.nanmin(stacked, axis=0) if how == "min" else np.nanmax(stacked, axis=0)
    return cs_pct(pd.DataFrame(v, index=a.index, columns=a.columns))


__all__ = [
    "BANDS",
    "CORP_ACTIONS",
    "MLP_HIDDEN",
    "VETO_CAP",
    "WINDOW",
    "add_market_states",
    "bonus_split_days",
    "cap_weight",
    "consensus",
    "event_flags",
    "event_veto",
    "market_states",
    "upper_lock_days",
    "walkforward_mlp",
]
