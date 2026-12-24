"""多数の LightGBM をまとめて学ぶ部品（第 10 ラウンドの t060・t061・a12）。

:mod:`auto_research.common.round10` から分けてあるのは、学習のキャッシュ名にこのファイルの MD5 を入れるため
（ほかの部品を直しても学び直しにならない）。

- :func:`ensemble_predictions`: t014 と同じ手順（毎年末に学び直す）で、乱数種ごとの予測を残す。学習データの
  抜き出し方は 2 通り。``"row"`` は t014 のまま（行をばらばらに 70%）、``"block"`` は 6 か月の塊を復元抽出する。
- :func:`mean_percentile` / :func:`forecast_stats`: 予測の平均の順位と、モデルの間の散らばり。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, ml

#: バギングで抜き出す塊の月数
BLOCK_MONTHS: int = 6


def block_weights(
    months: pd.Index, rng: np.random.Generator, block: int = BLOCK_MONTHS
) -> pd.Series:
    """月を ``block`` か月ずつの塊に分け、塊を同じ数だけ復元抽出したときの、月ごとの抽出回数を返す。

    Args:
        months (pd.Index): 学習に使う月（昇順、重複なし。並びだけを使う）。
        rng (np.random.Generator): 乱数生成器。
        block (int): 塊の月数。

    Returns:
        pd.Series: 月 → 抽出回数（0 は使わない）。合計は、塊の長さがそろっていれば月数に等しい。

    Examples:
        >>> m = pd.date_range("2010-01-31", periods=12, freq=pd.offsets.MonthEnd())
        >>> w = block_weights(m, np.random.default_rng(0), 6)
        >>> len(w), int(w.sum())
        (12, 12)
    """
    ids = np.arange(len(months)) // block
    n_blocks = int(ids.max()) + 1
    draws = rng.integers(0, n_blocks, size=n_blocks)
    counts = np.bincount(draws, minlength=n_blocks)
    return pd.Series(counts[ids].astype(float), index=months)


def _fit_one(
    X: np.ndarray,
    y: np.ndarray,
    Xte: np.ndarray,
    month_code: np.ndarray,
    n_months: int,
    kind: str,
    seed: int,
    year: int,
) -> np.ndarray:
    """1 年分・1 モデルの学習と予測（並列の 1 単位）。"""
    import lightgbm as lgb

    params = {**ml.PARAMS, "n_jobs": 2}
    reg = lgb.LGBMRegressor(objective="regression", random_state=seed, **params)
    if kind == "block":
        rng = np.random.default_rng([seed, year])
        w = block_weights(pd.RangeIndex(n_months), rng).to_numpy()[month_code]
        use = w > 0
        reg.fit(X[use], y[use], sample_weight=w[use])
    else:
        reg.fit(X, y)
    return reg.predict(Xte).astype(np.float32)


def ensemble_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    h: int,
    kind: str,
    seeds: tuple[int, ...],
    n_workers: int = 5,
) -> pd.DataFrame:
    """毎年末に学び直す LightGBM を ``seeds`` の数だけ作り、モデルごとの予測を返す。

    学び直しの時期・学習データの範囲・パラメータは :func:`ml.walkforward` と同じ。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。
        y (pd.Series): (月, 銘柄) → 目的変数。
        h (int): 目的変数の月数。
        kind (str): ``"row"``（乱数種だけを変える。t014 と同じ学び方）か ``"block"``（月の塊を復元抽出する）。
        seeds (tuple[int, ...]): モデルごとの乱数種。
        n_workers (int): 並列のプロセス数（1 つ 2 スレッド）。

    Returns:
        pd.DataFrame: (月, 銘柄) × 乱数種の予測（学習の目的変数の単位のまま）。

    Raises:
        ValueError: ``kind`` が決めた値でないとき。

    Examples:
        >>> p = ensemble_predictions(X, y, 3, "block", tuple(range(30)))  # doctest: +SKIP
    """
    from joblib import Parallel, delayed

    if kind not in ("row", "block"):
        raise ValueError(kind)
    months = data.score_months()
    month_idx = X.index.get_level_values("month")
    ym = y.index.get_level_values("month")
    parts = []
    with Parallel(n_jobs=n_workers, backend="loky") as pool:
        for year in sorted(set(months.year)):
            last = pd.Timestamp(f"{year - 1}-12-31") - pd.offsets.MonthEnd(h)
            tr = y.loc[(ym >= ml.TRAIN_START) & (ym <= last)].sort_index()
            te = X.loc[(month_idx.year == year) & month_idx.isin(months)]
            if te.empty:
                continue
            Xtr = X.reindex(tr.index).to_numpy(np.float32)
            codes, uniq = pd.factorize(tr.index.get_level_values("month"), sort=True)
            Xte = te.to_numpy(np.float32)
            preds = pool(
                delayed(_fit_one)(
                    Xtr, tr.to_numpy(), Xte, codes, len(uniq), kind, s, year
                )
                for s in seeds
            )
            parts.append(
                pd.DataFrame(np.column_stack(preds), index=te.index, columns=seeds)
            )
            print(f"  {kind} {year}: train {len(tr):,} × {len(seeds)}", flush=True)
    return pd.concat(parts)


def mean_percentile(pred: pd.DataFrame) -> pd.DataFrame:
    """モデルごとに月の中のパーセンタイルにして平均する（t014 の乱数種の平均の仕方と同じ）。

    Args:
        pred (pd.DataFrame): (月, 銘柄) × モデルの予測。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア（0〜1）。

    Examples:
        >>> i = pd.MultiIndex.from_product([[pd.Timestamp("2020-01-31")], ["a", "b"]], names=["month", "bid"])
        >>> mean_percentile(pd.DataFrame({0: [1.0, 2.0], 1: [1.0, 3.0]}, index=i)).iloc[0].tolist()
        [0.5, 1.0]
    """
    r = pred.groupby(level="month").rank(pct=True)
    return r.mean(axis=1).unstack("bid")


def forecast_stats(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """モデルごとに月の中で標準化した予測の、モデルにわたる平均と標準偏差を返す（t061）。

    Args:
        pred (pd.DataFrame): (月, 銘柄) × モデルの予測。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (平均、標準偏差)。どちらも月末 × 銘柄。

    Examples:
        >>> i = pd.MultiIndex.from_product([[pd.Timestamp("2020-01-31")], ["a", "b", "c"]], names=["month", "bid"])
        >>> m, s = forecast_stats(pd.DataFrame({0: [0.0, 1.0, 2.0], 1: [0.0, 1.0, 2.0]}, index=i))
        >>> m.iloc[0].tolist(), s.iloc[0].tolist()
        ([-1.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    """
    g = pred.groupby(level="month")
    z = (pred - g.transform("mean")) / g.transform("std")
    return z.mean(axis=1).unstack("bid"), z.std(axis=1).unstack("bid")
