"""t028: 学び直しの世代（ビンテージ）を四半期ごとに作り、直近の世代の予測を平均する。

``ml.walkforward``（t014 ほか）は毎年 12 月末に 1 回だけ学び直し、翌年 1〜12 月をそのモデル 1 つで予測する。
このモジュールは、学び直しの暦だけを一般化する（特徴量・目的変数・学習の設定は変えない）。

- **世代** ``t_v``: ``first`` から ``step_months`` か月ごとの月末。封印の境（2021-12-31）以降の世代は作らない。
- **学習**: 形成月 2004-01〜``t_v − h`` か月（目的変数が ``t_v`` までに実現している）。リッジは
  :func:`auto_research.common.ml._ridge_predict`（学習データの中の一個抜き交差検証、欠損は 0.5）、
  LightGBM は ``ml.PARAMS`` と乱数種 0・1・2（乱数種ごとの予測を月ごとのパーセンタイルにして平均）。
- **予測**: 各世代は、スコア月 ``(t_v, t_v + n_vintages × step_months]`` を 1 回の呼び出しで予測し、
  月ごとのパーセンタイルにして（世代, 月, 銘柄）の縦持ちで残す。診断のために、その先の ``extend`` か月も
  **別の呼び出しで**予測できる（本命の予測の呼び出しは ``ml.walkforward`` と同じ形のまま）。
- **平均**: スコア月 ``m`` のスコアは、``t_v`` が ``[m − n_vintages × step_months, m − 1]``（月）に入る世代の
  パーセンタイルの平均。世代は等間隔なので、ちょうど ``n_vintages`` 個（最初の方だけ少ない）。

``step_months=12``（12 月末）・``n_vintages=1`` は ``ml.walkforward`` と同じ計算になる（確認 1）。

6 つの学習スコア（第 3 ラウンドの本命）の特徴量と目的変数も、各トライの ``run.py`` と同じ手順で作る
（:class:`SpecData`）。学習の結果は :func:`auto_research.common.ml.cached` に、このモジュールのソースの
ハッシュを含む名前（:func:`cache_key`）で保存する。

Examples:
    >>> dates = vintage_dates(FIRST, STEP_MONTHS)
    >>> len(dates), str(dates[0].date()), str(dates[-1].date())
    (59, '2007-03-31', '2021-09-30')
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from auto_research.common import config, data, ml
from auto_research.common.portfolio import combine, cs_pct

#: トライ ID（キャッシュの名前の頭）
TRIAL: str = "t028"
#: 本命の最初の世代（四半期末）
FIRST: pd.Timestamp = pd.Timestamp("2007-03-31")
#: 年 1 回（12 月末）の世代の最初（``ml.walkforward`` のスコア年 2008 の学習日）
FIRST_ANNUAL: pd.Timestamp = pd.Timestamp("2007-12-31")
#: 学び直しの間隔（月）
STEP_MONTHS: int = 3
#: 平均する世代の数
N_VINTAGES: int = 4
#: 目的変数の月数（実現済みの判定に使う）
H: int = 3
#: 封印の境。この日以降の世代は作らず、この月より後のスコア月は予測しない
SEAL_END: pd.Timestamp = config.DEV_END
#: 6 つの学習スコア（早期の打ち切りの順）
SPECS: tuple[str, ...] = ("t014", "t021", "t019", "t016", "t018", "t017")
#: スコア → LightGBM を学習するスコア（t021 は t014 の LightGBM を使う）
LGBM_SOURCE: dict[str, str] = {
    "t014": "t014",
    "t016": "t016",
    "t017": "t017",
    "t018": "t018",
    "t019": "t019",
    "t021": "t014",
}
#: t021 のテーマの分け方のハッシュ（``t021.run.scheme_tag``。確認 3 で作り直して確かめる）
T021_SCHEME: str = "c672d604"
#: スコア → 元のキャッシュの名前（リッジ, LightGBM）。``ml.cached`` が封印の状態とコードのハッシュを足す
ORIGINAL: dict[str, tuple[str, str]] = {
    "t014": ("ridge_h3", "regression_h3"),
    "t016": ("ridge_more_full_h3", "lgbm_more_full_h3"),
    "t017": ("ridge_peer_all_h3", "lgbm_peer_all_h3"),
    "t018": ("ridge_chg12_h3", "lgbm_chg12_h3"),
    "t019": ("ridge_t014_z_h3", "lgbm_t014_z_h3"),
    "t021": (f"ridge_bal_base_h3_{T021_SCHEME}", "regression_h3"),
}
#: スコア → 保存済みの本命のフォルダ
FOLDERS: dict[str, str] = {
    "t014": "t014_linear_tree_blend",
    "t016": "t016_more_data",
    "t017": "t017_peer_relative",
    "t018": "t018_feature_changes",
    "t019": "t019_target_shape",
    "t021": "t021_group_balance",
}


def source_tag() -> str:
    """このモジュールのソースの MD5 の先頭 8 桁（学習のキャッシュの名前に入れる）。

    Returns:
        str: 8 桁の 16 進数。ソースを変えると変わり、キャッシュが作り直される。

    Examples:
        >>> len(source_tag())
        8
    """
    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]


def month_number(ts: pd.Timestamp | pd.DatetimeIndex) -> int | pd.Index:
    """月の通し番号（``年 × 12 + 月 − 1``）を返す。月の差を日付に依らずに数えるのに使う。

    Args:
        ts (pd.Timestamp | pd.DatetimeIndex): 日付（1 つ、または並び）。

    Returns:
        int | pd.Index: 通し番号。

    Examples:
        >>> month_number(pd.Timestamp("2021-03-31")) - month_number(pd.Timestamp("2020-12-31"))
        3
    """
    return ts.year * 12 + ts.month - 1


def vintage_dates(
    first: pd.Timestamp, step_months: int, end: pd.Timestamp = SEAL_END
) -> pd.DatetimeIndex:
    """世代の日付（``first`` から ``step_months`` か月ごとの月末で、``end`` より前）を返す。

    Args:
        first (pd.Timestamp): 最初の世代（月末に揃える）。
        step_months (int): 学び直しの間隔（月）。
        end (pd.Timestamp): この日以降の世代は作らない（封印の境）。

    Returns:
        pd.DatetimeIndex: 世代の日付（昇順）。

    Examples:
        >>> list(vintage_dates(pd.Timestamp("2020-03-31"), 3, pd.Timestamp("2020-12-31")).strftime("%Y-%m"))
        ['2020-03', '2020-06', '2020-09']
    """
    if step_months < 1:
        raise ValueError(step_months)
    out = []
    t = pd.Timestamp(first) + pd.offsets.MonthEnd(0)
    while t < end:
        out.append(t)
        t = t + pd.offsets.MonthEnd(step_months)
    return pd.DatetimeIndex(out)


def predict_months(
    t_v: pd.Timestamp, lo: int, hi: int, months: pd.DatetimeIndex
) -> pd.DatetimeIndex:
    """スコア月のうち、``(t_v + lo, t_v + hi]``（月）に入り、封印の境以前の月を返す。

    Args:
        t_v (pd.Timestamp): 世代の日付（月末）。
        lo (int): 窓の始まり（月、含まない）。
        hi (int): 窓の終わり（月、含む）。
        months (pd.DatetimeIndex): スコア月。

    Returns:
        pd.DatetimeIndex: 予測する月。

    Examples:
        >>> m = pd.date_range("2021-01-31", "2022-06-30", freq="M")
        >>> list(predict_months(pd.Timestamp("2021-09-30"), 0, 12, m).strftime("%Y-%m"))
        ['2021-10', '2021-11', '2021-12']
    """
    a = t_v + pd.offsets.MonthEnd(lo)
    b = t_v + pd.offsets.MonthEnd(hi)
    return months[(months > a) & (months <= b) & (months <= SEAL_END)]


def fit_vintages(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.DatetimeIndex,
    horizon: int,
    objective: str,
    h: int = H,
    extend: int = 0,
    seeds: tuple[int, ...] = ml.SEEDS,
    params: dict | None = None,
    months: pd.DatetimeIndex | None = None,
    label: str = "",
) -> tuple[pd.Series, pd.DataFrame]:
    """世代ごとに学習し、予測した月ごとのパーセンタイルを（世代, 月, 銘柄）の縦持ちで返す。

    学習と予測の手順は ``ml.walkforward`` と同じ（学習データの並べ方、リッジの関数、LightGBM の設定と
    乱数種の平均の順）。予測は ``(t_v, t_v + horizon]`` を 1 回の呼び出しで行い、``extend > 0`` なら
    ``(t_v + horizon, t_v + horizon + extend]`` を別の呼び出しで行う。予測する月が無い世代は学習しない。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。月の昇順に並んでいること。
        y (pd.Series): (月, 銘柄) → 目的変数。
        dates (pd.DatetimeIndex): 世代の日付（:func:`vintage_dates`）。
        horizon (int): 本命の予測の窓（月）。平均する世代数 × 間隔。
        objective (str): ``"ridge"``（:func:`ml._ridge_predict`）か ``"regression"``（LightGBM）。
        h (int): 目的変数の月数。形成月 ``t_v − h`` か月までで学習する。
        extend (int): 診断のために、さらに先を予測する月数（0 なら予測しない）。
        seeds (tuple[int, ...]): LightGBM の乱数種。
        params (dict | None): LightGBM のパラメータの上書き（既定は ``ml.PARAMS``）。
        months (pd.DatetimeIndex | None): 予測するスコア月（既定は :func:`data.score_months`）。
        label (str): 表示用の名前。

    Returns:
        tuple[pd.Series, pd.DataFrame]: （世代, 月, 銘柄）→ パーセンタイル（0〜1）と、世代ごとの記録
        （学習の最後の形成月、実際に使った最後の形成月、行数、予測した月の範囲、秒数）。

    Raises:
        ValueError: ``objective`` が不明なとき、または封印の境以降の世代を渡したとき。

    Examples:
        >>> pct, log = fit_vintages(X, y, vintage_dates(FIRST, 3), 12, "ridge")  # doctest: +SKIP
        >>> log["max_train_month"].le(log["last_formation"]).all()  # doctest: +SKIP
        True
    """
    if objective not in ("ridge", "regression"):
        raise ValueError(objective)
    params = {**ml.PARAMS, **(params or {})}
    months = data.score_months() if months is None else pd.DatetimeIndex(months)
    month_idx = X.index.get_level_values("month")
    ym = y.index.get_level_values("month")
    parts: dict[pd.Timestamp, pd.Series] = {}
    logs: list[dict[str, object]] = []
    for t_v in pd.DatetimeIndex(dates):
        if t_v >= SEAL_END:
            raise ValueError(
                f"封印の境 {SEAL_END:%Y-%m-%d} 以降の世代は作らない: {t_v:%Y-%m-%d}"
            )
        windows = [predict_months(t_v, 0, horizon, months)]
        if extend > 0:
            windows.append(predict_months(t_v, horizon, horizon + extend, months))
        blocks = [X.loc[month_idx.isin(w)] for w in windows if len(w)]
        blocks = [b for b in blocks if not b.empty]
        if not blocks:
            continue
        t0 = time.time()
        last_formation = t_v - pd.offsets.MonthEnd(h)
        tr = y.loc[(ym >= ml.TRAIN_START) & (ym <= last_formation)].sort_index()
        Xtr = X.reindex(tr.index).to_numpy()
        out: list[pd.Series] = []
        if objective == "ridge":
            for Xte in blocks:
                p = pd.Series(
                    ml._ridge_predict(Xtr, tr.to_numpy(), Xte.to_numpy()),
                    index=Xte.index,
                )
                out.append(p.groupby(level="month").rank(pct=True))
        else:
            models = []
            for seed in seeds:
                model = lgb.LGBMRegressor(
                    objective=objective, random_state=seed, **params
                )
                model.fit(Xtr, tr.to_numpy(), sample_weight=None)
                models.append(model)
            for Xte in blocks:
                acc = pd.Series(0.0, index=Xte.index)
                for model in models:
                    p = pd.Series(model.predict(Xte.to_numpy()), index=Xte.index)
                    acc += p.groupby(level="month").rank(pct=True) / len(seeds)
                out.append(acc)
        pct = pd.concat(out)
        parts[t_v] = pct
        pm = pct.index.get_level_values("month")
        trm = tr.index.get_level_values("month")
        sec = time.time() - t0
        logs.append(
            {
                "label": label,
                "objective": objective,
                "vintage": t_v,
                "last_formation": last_formation,
                "min_train_month": trm.min(),
                "max_train_month": trm.max(),
                "n_train": len(tr),
                "first_pred": pm.min(),
                "last_pred": pm.max(),
                "n_pred_months": pm.nunique(),
                "n_pred_rows": len(pct),
                "seconds": round(sec, 2),
            }
        )
        print(
            f"  {label} {objective} v{t_v:%Y-%m}: train {len(tr):,} rows "
            f"(≤ {last_formation:%Y-%m}), predict {pm.min():%Y-%m}..{pm.max():%Y-%m} "
            f"({sec:.0f}s)",
            flush=True,
        )
    if not parts:
        raise ValueError("予測する月のある世代がありません")
    pct_all = pd.concat(parts, names=["vintage"])
    return pct_all, pd.DataFrame(logs)


def average_vintages(
    pct: pd.Series, n_vintages: int, step_months: int
) -> tuple[pd.DataFrame, pd.Series]:
    """スコア月ごとに、直近 ``n_vintages`` 世代のパーセンタイルを平均する。

    世代 ``t_v`` の予測を月 ``m`` に使うのは、``1 ≤ m − t_v ≤ n_vintages × step_months``（月）のとき。

    Args:
        pct (pd.Series): :func:`fit_vintages` の（世代, 月, 銘柄）→ パーセンタイル。
        n_vintages (int): 平均する世代の数。
        step_months (int): 世代の間隔（月）。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 月末 × 銘柄のスコアと、月ごとに平均した世代の数。

    Examples:
        >>> idx = pd.MultiIndex.from_tuples(
        ...     [(pd.Timestamp("2020-12-31"), pd.Timestamp("2021-01-31"), "a"),
        ...      (pd.Timestamp("2020-09-30"), pd.Timestamp("2021-01-31"), "a")],
        ...     names=["vintage", "month", "bid"])
        >>> s, n = average_vintages(pd.Series([0.2, 0.6], index=idx), 4, 3)
        >>> round(float(s.iloc[0, 0]), 2), int(n.iloc[0])
        (0.4, 2)
    """
    v = month_number(pct.index.get_level_values("vintage"))
    m = month_number(pct.index.get_level_values("month"))
    age = np.asarray(m) - np.asarray(v)
    sel = pct[(age >= 1) & (age <= n_vintages * step_months)]
    score = sel.groupby(level=["month", "bid"]).mean().unstack("bid")
    pairs = sel.index.droplevel("bid").unique()
    count = pd.Series(1, index=pairs).groupby(level="month").sum()
    return score, count


def walkforward_vintages(
    X: pd.DataFrame,
    y: pd.Series,
    h: int = H,
    objective: str = "ridge",
    step_months: int = STEP_MONTHS,
    n_vintages: int = N_VINTAGES,
    first: pd.Timestamp = FIRST,
    extend: int = 0,
    seeds: tuple[int, ...] = ml.SEEDS,
    params: dict | None = None,
    months: pd.DatetimeIndex | None = None,
    label: str = "",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """世代を学習し、直近 ``n_vintages`` 世代を平均したスコアを返す（計画の ``walkforward_vintages``）。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。
        y (pd.Series): (月, 銘柄) → 目的変数。
        h (int): 目的変数の月数。
        objective (str): ``"ridge"`` か ``"regression"``。
        step_months (int): 学び直しの間隔（月）。
        n_vintages (int): 平均する世代の数。各世代は ``n_vintages × step_months`` か月を予測する。
        first (pd.Timestamp): 最初の世代。
        extend (int): 診断のために、さらに先を別の呼び出しで予測する月数。
        seeds (tuple[int, ...]): LightGBM の乱数種。
        params (dict | None): LightGBM のパラメータの上書き。
        months (pd.DatetimeIndex | None): 予測するスコア月（既定は :func:`data.score_months`）。
        label (str): 表示用の名前。

    Returns:
        tuple[pd.DataFrame, pd.Series, pd.DataFrame]: 月末 × 銘柄のスコア、世代ごとのパーセンタイル
        （診断で使い回す）、世代ごとの記録。

    Examples:
        >>> score, pct, log = walkforward_vintages(X, y, objective="regression")  # doctest: +SKIP
    """
    dates = vintage_dates(first, step_months)
    pct, log = fit_vintages(
        X,
        y,
        dates,
        n_vintages * step_months,
        objective,
        h=h,
        extend=extend,
        seeds=seeds,
        params=params,
        months=months,
        label=label,
    )
    score, _ = average_vintages(pct, n_vintages, step_months)
    return score, pct, log


def cache_key(
    learner: str, spec: str, step_months: int, n_vintages: int, extend: int = 0
) -> str:
    """世代ごとのパーセンタイルのキャッシュの名前（``ml.cached`` が封印の状態とコードのハッシュを足す）。

    Args:
        learner (str): ``"ridge"`` か ``"lgbm"``。
        spec (str): スコア（例 ``"t014"``）。
        step_months (int): 学び直しの間隔（月）。
        n_vintages (int): 平均する世代の数。
        extend (int): 先の予測の月数。

    Returns:
        str: ``t028_{learner}_{spec}_s{step}k{n}[x{extend}]_{ソースのハッシュ}``。

    Examples:
        >>> cache_key("ridge", "t014", 3, 4).startswith("t028_ridge_t014_s3k4_")
        True
    """
    ext = f"x{extend}" if extend else ""
    return f"{TRIAL}_{learner}_{spec}_s{step_months}k{n_vintages}{ext}_{source_tag()}"


def vintage_pct(
    spec: str,
    learner: str,
    xy: Callable[[], tuple[pd.DataFrame, pd.Series]],
    step_months: int = STEP_MONTHS,
    n_vintages: int = N_VINTAGES,
    first: pd.Timestamp = FIRST,
    extend: int = 0,
    log_dir: Path | None = None,
) -> pd.Series:
    """世代ごとのパーセンタイルを、キャッシュから読むか、学習して保存する。

    Args:
        spec (str): スコア（例 ``"t014"``）。
        learner (str): ``"ridge"`` か ``"lgbm"``（LightGBM の回帰）。
        xy (Callable[[], tuple[pd.DataFrame, pd.Series]]): 特徴量と目的変数を返す関数（キャッシュが
            無いときだけ呼ぶ）。
        step_months (int): 学び直しの間隔（月）。
        n_vintages (int): 平均する世代の数（予測の窓 = ``n_vintages × step_months``）。
        first (pd.Timestamp): 最初の世代。
        extend (int): 先の予測の月数。
        log_dir (Path | None): 学習したときに、世代ごとの記録を ``{キャッシュの名前}.csv`` で書く場所。

    Returns:
        pd.Series: （世代, 月, 銘柄）→ パーセンタイル。

    Raises:
        ValueError: ``learner`` が不明なとき。

    Examples:
        >>> pct = vintage_pct("t014", "ridge", lambda: (X, y))  # doctest: +SKIP
    """
    if learner not in ("ridge", "lgbm"):
        raise ValueError(learner)
    key = cache_key(learner, spec, step_months, n_vintages, extend)
    objective = "ridge" if learner == "ridge" else "regression"

    def build() -> pd.DataFrame:
        X, y = xy()
        pct, log = fit_vintages(
            X,
            y,
            vintage_dates(first, step_months),
            n_vintages * step_months,
            objective,
            extend=extend,
            label=spec,
        )
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            log.to_csv(log_dir / f"{key}.csv", index=False)
        return pct.to_frame("pct")

    return ml.cached(key, build)["pct"]


def leak_check(
    pct: pd.Series, log: pd.DataFrame | None, h: int, window: int
) -> dict[str, bool]:
    """世代ごとの予測と学習の記録から、リークが無いことを確かめる（確認 2 の本番での確認）。

    Args:
        pct (pd.Series): （世代, 月, 銘柄）→ パーセンタイル。
        log (pd.DataFrame | None): :func:`fit_vintages` の記録（無ければ学習の確認は省く）。
        h (int): 目的変数の月数。
        window (int): 予測してよい窓（月）。``horizon + extend``。

    Returns:
        dict[str, bool]: 確認の名前 → 満たすか。

    Examples:
        >>> idx = pd.MultiIndex.from_tuples(
        ...     [(pd.Timestamp("2020-12-31"), pd.Timestamp("2021-01-31"), "a")],
        ...     names=["vintage", "month", "bid"])
        >>> all(leak_check(pd.Series([0.5], index=idx), None, 3, 12).values())
        True
    """
    v = pct.index.get_level_values("vintage")
    m = pct.index.get_level_values("month")
    age = np.asarray(month_number(m)) - np.asarray(month_number(v))
    out = {
        "predict_after_vintage": bool((m > v).all()),
        "predict_within_window": bool((age <= window).all()),
        "no_vintage_at_or_after_seal": bool((v < SEAL_END).all()),
        "no_month_after_seal": bool((m <= SEAL_END).all()),
    }
    if log is not None and len(log):
        vin = pd.to_datetime(log["vintage"])
        limit = pd.DatetimeIndex([t - pd.offsets.MonthEnd(h) for t in vin])
        out["train_until_vintage_minus_h"] = bool(
            (
                pd.to_datetime(log["max_train_month"]).to_numpy() <= limit.to_numpy()
            ).all()
        )
        out["log_vintages_before_seal"] = bool((vin < SEAL_END).all())
    return out


def blend(ridge: pd.DataFrame, lgbm: pd.DataFrame) -> pd.DataFrame:
    """リッジと LightGBM のスコアの、ユニバース内パーセンタイルの等ウェイト合成（``ml.blend`` の main）。

    Args:
        ridge (pd.DataFrame): 月末 × 銘柄のリッジのスコア。
        lgbm (pd.DataFrame): 月末 × 銘柄の LightGBM のスコア。

    Returns:
        pd.DataFrame: 合成スコア。

    Examples:
        >>> score = blend(ridge, lgbm)  # doctest: +SKIP
    """
    return combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})


def original_score(key: str) -> pd.DataFrame:
    """元のトライのキャッシュ済みの学習スコアを読む（無ければ作らずに例外）。

    Args:
        key (str): ``ml.cached`` の名前（例 ``"ridge_h3"``）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。

    Raises:
        FileNotFoundError: キャッシュが無いとき（元のスコアを作り直さない）。

    Examples:
        >>> original_score("ridge_h3").index.max()  # doctest: +SKIP
        Timestamp('2021-12-31 00:00:00')
    """

    def missing() -> pd.DataFrame:
        raise FileNotFoundError(f"元のキャッシュ {key} がありません")

    return ml.cached(key, missing)


def saved_weights(spec: str) -> pd.DataFrame:
    """スコアの保存済みの本命のウェイト。

    Args:
        spec (str): スコア（例 ``"t014"``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> saved_weights("t014").shape[0]  # doctest: +SKIP
        168
    """
    return pd.read_pickle(config.AR_DIR / FOLDERS[spec] / "output" / "weights.pkl")


class SpecData:
    """6 つのスコアの特徴量と目的変数を、各トライの ``run.py`` と同じ手順で、必要になったときに 1 回だけ作る。

    - t014: ``design_matrix({**load_signals(), **extra_signals()})``、``target(3)``。
    - t016: ``design_matrix({**signals.base(), **signals.new_full()})``、``target(3)``。
    - t017: ``par = t017.run.parent_signals()``、``design_matrix({**par, **signals.peer(par)})``、``target(3)``。
    - t018: ``par = t018.run.parent_signals()``、
      ``design_matrix({**par, **signals.changes(signals.fundamentals(par), 12)})``、``target(3)``。
    - t019: t014 と同じ特徴量（``design_matrix(t019.run.parent_signals())`` は ``signals.base()`` なので同じ）、
      ``t019.run.target_shaped(3, scale=True)``。
    - t021: ``t021.run.balance(t014 の特徴量)[0]``、``target(3)``（リッジ用）。

    t014・t019・t021 は同じ特徴量の行列を共有する（作り直したものが元と同じことは確認 3 で確かめる）。

    Examples:
        >>> sd = SpecData()
        >>> X, y = sd.xy("t014")  # doctest: +SKIP
    """

    def __init__(self) -> None:
        """空の状態で作る。

        Returns:
            None
        """
        self._memo: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
        self._base: pd.DataFrame | None = None
        self._y3: pd.Series | None = None

    def base_x(self) -> pd.DataFrame:
        """t014 の 195 本の特徴量の行列。

        Returns:
            pd.DataFrame: (月, 銘柄) × 特徴量。
        """
        if self._base is None:
            from auto_research.analysis.a01_signal_scan.scan import load_signals
            from auto_research.t007_ml_walkforward.run import (
                design_matrix,
                extra_signals,
            )

            self._base = design_matrix({**load_signals(), **extra_signals()})
            print(f"  design matrix base: {self._base.shape}", flush=True)
        return self._base

    def target3(self) -> pd.Series:
        """3 か月先リターンのパーセンタイル（t019 以外の目的変数）。

        Returns:
            pd.Series: (月, 銘柄) → パーセンタイル。
        """
        if self._y3 is None:
            from auto_research.t007_ml_walkforward.run import target

            self._y3 = target(3)
        return self._y3

    def xy(self, spec: str) -> tuple[pd.DataFrame, pd.Series]:
        """スコアの特徴量と目的変数。

        Args:
            spec (str): スコア（:data:`SPECS` のどれか）。

        Returns:
            tuple[pd.DataFrame, pd.Series]: 特徴量の行列と目的変数。

        Raises:
            KeyError: 不明なスコアのとき。
        """
        if spec in self._memo:
            return self._memo[spec]
        from auto_research.common import signals
        from auto_research.t007_ml_walkforward.run import design_matrix

        if spec == "t014":
            out = (self.base_x(), self.target3())
        elif spec == "t016":
            X = design_matrix({**signals.base(), **signals.new_full()})
            out = (X, self.target3())
        elif spec == "t017":
            from auto_research.t017_peer_relative.run import parent_signals

            par = parent_signals()
            out = (design_matrix({**par, **signals.peer(par)}), self.target3())
        elif spec == "t018":
            from auto_research.t018_feature_changes.run import parent_signals

            par = parent_signals()
            chg = signals.changes(signals.fundamentals(par), 12)
            out = (design_matrix({**par, **chg}), self.target3())
        elif spec == "t019":
            from auto_research.t019_target_shape.run import target_shaped

            out = (self.base_x(), target_shaped(3, scale=True))
        elif spec == "t021":
            from auto_research.t021_group_balance.run import balance

            out = (balance(self.base_x())[0], self.target3())
        else:
            raise KeyError(spec)
        print(f"  design matrix {spec}: {out[0].shape}, y {len(out[1]):,}", flush=True)
        self._memo[spec] = out
        return out

    def drop(self, spec: str) -> None:
        """スコアの特徴量をメモリから外す（共有の t014 の行列は残す）。

        Args:
            spec (str): スコア。

        Returns:
            None
        """
        self._memo.pop(spec, None)
