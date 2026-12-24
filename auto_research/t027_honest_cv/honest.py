"""t027: 学習の複雑さ（リッジの α・LightGBM の木の本数）を、前後 3 か月を空けた年単位の交差検証で選ぶ部品。

毎年 12 月の学び直しで、その年の学習の窓 ``W``（形成月 2004-01〜``(Y−1)-09``、結果が実現済みの行）の中だけで
交差検証する。学習の窓・特徴量・目的変数・乱数種は :func:`auto_research.common.ml.walkforward` と同じ。

- **ブロック**（:func:`purged_folds`）: 形成月の暦年ごとに 1 つ。学習に使うのは、ブロックの最初の月より 3 か月より
  前の月と、最後の月より 3 か月より後の月（3 か月先の目的変数の期間が重なるので、両側を 3 か月ずつ空ける）。
  学習月が 24 か月未満のブロックは使わない。使えるブロックが 2 つ未満の 12 月は t014 の元の設定を使う。
- **基準**（:func:`cv_table`）: テストブロックの各月の、予測と実現した目的変数のスピアマンの順位相関（IC）。
  すべてのブロックの月を集めて単純平均する。予測がすべて同じ月の IC は 0。
- **リッジ**: ``Ridge(α, 切片あり)`` を ``nan_to_num(X − 0.5)`` に当てる。α の候補は 10^0〜10^7 の 15 個。
  月ごとの十分統計量（:func:`month_stats`）から、ブロックごとに中心化した Gram 行列を 1 回だけ固有値分解し、
  15 個の α の予測を一度に出す（:func:`ridge_alpha_path`）。IC 最大の α（同点は大きい方。最大の IC が 0 以下なら
  10^7）で ``W`` 全体を学び直す。
- **LightGBM**: パラメータは :data:`auto_research.common.ml.PARAMS` のまま。交差検証は乱数種 0・400 本で学習し、
  25・50・100・200・400 本目までの予測で IC を測る（:func:`predict_rounds`）。IC 最大の本数 ``r*``（同点は少ない方）。
  最終モデルは乱数種 0・1・2 の ``r*`` 本で、月ごとのパーセンタイルを平均する。最終モデルは 400 本で学習して
  ``r*`` 本目までで予測する（木は 1 本ずつ順に足すので、``r*`` 本で学習したモデルと同じ予測になる）。

ブロックの外の予測（:attr:`HonestResult.oof`）と最終モデルの予測（:attr:`HonestResult.test`）はすべての設定について
残すので、基準を変えた選び直し（:func:`choose`）や、任意の設定でのスコアの組み立て（:func:`assemble`）が学び直し
なしでできる。

Examples:
    >>> months = pd.date_range("2004-01-31", "2007-09-30", freq=pd.offsets.MonthEnd())
    >>> [(f.block, len(f.train), f.valid) for f in purged_folds(months)]
    [(2004, 30, True), (2005, 27, True), (2006, 27, True), (2007, 33, True)]
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from auto_research.common import data, ml

#: ブロックの前後に空ける月数（3 か月先の目的変数の重なりを避ける）
PURGE: int = 3
#: ブロックを使うのに必要な学習月の数
MIN_TRAIN: int = 24
#: 交差検証を使うのに必要な有効ブロックの数（未満なら t014 の元の設定）
MIN_FOLDS: int = 2
#: リッジの正則化の候補（10^0〜10^7 の半桁刻み、15 個）
ALPHAS: np.ndarray = np.logspace(0, 7, 15)
#: t014 の元のリッジ（``RidgeCV`` の一個抜き）の候補（10^0〜10^5 の半桁刻み、11 個。:data:`ALPHAS` に含まれる）
ORIG_ALPHAS: np.ndarray = np.logspace(0, 5, 11)
#: 交差検証の基準の最大値が無選択の水準以下のときの α
FALLBACK_ALPHA: float = 1e7
#: LightGBM の木の本数の候補
ROUNDS: tuple[int, ...] = (25, 50, 100, 200, 400)
#: t014 の元の木の本数
ORIG_ROUNDS: int = 400
#: 交差検証の学習の乱数種
CV_SEED: int = 0
#: 上位の質を測る閾値（予測の中央順位パーセンタイル）: 上位 10%（組入の閾値）、上位 30%（売りの閾値）
TOP_LEVELS: dict[str, float] = {"top10": 0.9, "top30": 0.7}
#: 基準の値の差がこれ以下なら同点とみなす
TIE_TOL: float = 1e-12
#: 学習器の名前
LEARNERS: tuple[str, ...] = ("ridge", "lgbm")
#: リッジの行列計算の BLAS のスレッド数。OpenBLAS の既定（全コア）は、ほかの計算と並ぶと小さな行列の固有値分解が
#: 数十倍遅くなる（400 × 400 で 26 ms → 3.3 s）。1 にすると結果は決まった値になる（LightGBM は OpenMP なので関係しない）
BLAS_THREADS: int = 1


def code_tag() -> str:
    """キャッシュの名前に入れる、このトライの学習のコード（``honest.py`` と ``specs.py``）の MD5 の先頭 8 桁。

    Returns:
        str: 8 桁の 16 進数。コードを変えると変わり、交差検証版のスコアを作り直す。

    Examples:
        >>> len(code_tag())
        8
    """
    here = Path(__file__).resolve().parent
    src = b"".join((here / name).read_bytes() for name in ("honest.py", "specs.py"))
    return hashlib.md5(src).hexdigest()[:8]


def month_number(months: pd.DatetimeIndex | pd.Index | np.ndarray) -> np.ndarray:
    """月を通し番号（``年 × 12 + 月``）にする。月の差がそのまま引き算で出る。

    Args:
        months (pd.DatetimeIndex | pd.Index | np.ndarray): 日付。

    Returns:
        np.ndarray: int64 の通し番号。

    Examples:
        >>> month_number(pd.to_datetime(["2004-01-31", "2005-03-31"])).tolist()
        [24049, 24063]
    """
    m = pd.DatetimeIndex(months)
    return np.asarray(m.year * 12 + m.month, dtype=np.int64)


def last_formation(year: int, h: int) -> pd.Timestamp:
    """スコア年 ``year`` のモデルの学習に使える最後の形成月（``(year−1)-12`` − ``h`` か月）。

    Args:
        year (int): スコア年（予測する年）。
        h (int): 目的変数の月数。

    Returns:
        pd.Timestamp: 月末。

    Examples:
        >>> last_formation(2016, 3)
        Timestamp('2015-09-30 00:00:00')
    """
    return pd.Timestamp(f"{year - 1}-12-31") - pd.offsets.MonthEnd(h)


@dataclass(frozen=True)
class Fold:
    """交差検証の 1 つのブロック。

    Attributes:
        block (int): テストブロックの暦年。
        test (pd.DatetimeIndex): テストブロックの形成月。
        train (pd.DatetimeIndex): 学習に使う形成月（ブロックの前後 :data:`PURGE` か月を除く）。
        valid (bool): 学習月が :data:`MIN_TRAIN` 以上あり、使えるか。
    """

    block: int
    test: pd.DatetimeIndex
    train: pd.DatetimeIndex
    valid: bool


def purged_folds(
    window_months: pd.DatetimeIndex | pd.Index,
    purge: int = PURGE,
    min_train: int = MIN_TRAIN,
) -> list[Fold]:
    """学習の窓の形成月を、暦年ごとのテストブロックに分け、前後を空けた学習月を決める。

    学習月は、ブロックの最初の月より ``purge`` か月より前（差が ``purge`` を超える）か、最後の月より ``purge`` か月より
    後の月。

    Args:
        window_months (pd.DatetimeIndex | pd.Index): 学習の窓の形成月（重複・順序は問わない）。
        purge (int): ブロックの前後に空ける月数。
        min_train (int): ブロックを使うのに必要な学習月の数。

    Returns:
        list[Fold]: 暦年の順のブロック（使えないものも ``valid=False`` で含む）。

    Examples:
        >>> months = pd.date_range("2004-01-31", "2005-12-31", freq=pd.offsets.MonthEnd())
        >>> f = purged_folds(months, min_train=6)
        >>> [(x.block, x.train.min().strftime("%Y-%m"), len(x.train), x.valid) for x in f]
        [(2004, '2005-04', 9, True), (2005, '2004-01', 9, True)]
    """
    months = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(window_months))))
    num = month_number(months)
    years = np.asarray(months.year)
    out = []
    for k in sorted(set(years.tolist())):
        blk = years == k
        first, last = num[blk].min(), num[blk].max()
        trn = (num < first - purge) | (num > last + purge)
        out.append(
            Fold(
                block=int(k),
                test=months[blk],
                train=months[trn],
                valid=bool(trn.sum() >= min_train),
            )
        )
    return out


def check_folds(
    folds: list[Fold],
    window_months: pd.DatetimeIndex | pd.Index,
    last: pd.Timestamp,
    purge: int = PURGE,
) -> None:
    """ブロックの切り方を確かめる（確認 G3）。違反があれば ``AssertionError``。

    - 窓の月はすべて ``last`` 以前。どのブロックの学習月も ``last`` 以前で、窓の中にある。
    - 学習月とテストブロックの月の差は、どれも ``purge`` か月を超える（ブロックの前後 ``purge`` か月以内の月が無い）。
    - テストブロックは窓の月を重複なく覆う。

    Args:
        folds (list[Fold]): :func:`purged_folds` の結果。
        window_months (pd.DatetimeIndex | pd.Index): 学習の窓の形成月。
        last (pd.Timestamp): 学習に使える最後の形成月（:func:`last_formation`）。
        purge (int): 空ける月数。

    Returns:
        None

    Raises:
        AssertionError: 規則に反するとき。

    Examples:
        >>> months = pd.date_range("2004-01-31", "2007-09-30", freq=pd.offsets.MonthEnd())
        >>> check_folds(purged_folds(months), months, pd.Timestamp("2007-09-30"))
    """
    months = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(window_months))))
    if len(months) and months.max() > last:
        raise AssertionError(f"窓に {last:%Y-%m} より後の月がある")
    covered: list[pd.Timestamp] = []
    for f in folds:
        if len(f.train) and f.train.max() > last:
            raise AssertionError(f"ブロック {f.block}: {last:%Y-%m} より後の学習月")
        if not (f.train.isin(months).all() and f.test.isin(months).all()):
            raise AssertionError(f"ブロック {f.block}: 窓の外の月")
        if len(f.train):
            gap = np.abs(
                month_number(f.train)[:, None] - month_number(f.test)[None, :]
            ).min()
            if gap <= purge:
                raise AssertionError(
                    f"ブロック {f.block}: 前後 {purge} か月以内の学習月（差 {gap}）"
                )
        covered.extend(f.test)
    if len(covered) != len(set(covered)) or sorted(covered) != list(months):
        raise AssertionError("テストブロックが窓の月を重複なく覆っていない")


def cv_table(
    pred: np.ndarray, y: np.ndarray, months: pd.DatetimeIndex | pd.Index | np.ndarray
) -> dict[str, np.ndarray]:
    """ブロックの外の予測を、月ごとの IC と上位の質にまとめる（月 × 設定）。

    - ``ic``: 予測と実現した目的変数のスピアマンの順位相関（同順位は平均順位）。予測が月の中で一定なら 0。
    - ``top10`` / ``top30``: 予測の中央順位パーセンタイル ``(順位 − 0.5) / N`` が 0.9 / 0.7 以上の行の、目的変数の
      月の中のパーセンタイル（``順位 / N``）の平均。該当が無い月は無選択の水準（``base``）。
    - ``base``: 目的変数のパーセンタイルの月の平均（無選択の水準、``(N + 1) / 2N``）。

    Args:
        pred (np.ndarray): (行,) または (行, 設定) の予測。
        y (np.ndarray): (行,) の実現した目的変数。
        months (pd.DatetimeIndex | pd.Index | np.ndarray): (行,) の形成月。

    Returns:
        dict[str, np.ndarray]: ``month``（月の通し番号、昇順）、``ic`` / ``top10`` / ``top30``（月 × 設定）、
        ``base``（月）。

    Examples:
        >>> p = np.array([[1.0], [2.0], [3.0], [4.0]])
        >>> t = cv_table(p, np.array([0.1, 0.2, 0.3, 0.4]), pd.to_datetime(["2010-01-31"] * 4))
        >>> float(t["ic"][0, 0]), float(t["top30"][0, 0])
        (1.0, 1.0)
    """
    pred = np.asarray(pred, dtype=float)
    if pred.ndim == 1:
        pred = pred[:, None]
    y = np.asarray(y, dtype=float)
    num = month_number(months)
    uniq, inv = np.unique(num, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    n_m, n_k = len(uniq), pred.shape[1]
    ic = np.zeros((n_m, n_k))
    tops = {key: np.zeros((n_m, n_k)) for key in TOP_LEVELS}
    base = np.zeros(n_m)
    for j in range(n_m):
        idx = order[bounds[j] : bounds[j + 1]]
        n = len(idx)
        ry = rankdata(y[idx])
        rp = rankdata(pred[idx], axis=0)
        ypct = ry / n
        base[j] = ypct.mean()
        cy = ry - ry.mean()
        cp = rp - rp.mean(axis=0)
        den = np.sqrt((cp**2).sum(axis=0) * (cy**2).sum())
        ic[j] = np.divide(
            (cp * cy[:, None]).sum(axis=0), den, out=np.zeros(n_k), where=den > 0
        )
        ppct = (rp - 0.5) / n
        for key, level in TOP_LEVELS.items():
            sel = ppct >= level
            cnt = sel.sum(axis=0)
            tot = (sel * ypct[:, None]).sum(axis=0)
            tops[key][j] = np.where(cnt > 0, tot / np.maximum(cnt, 1), base[j])
    return {"month": uniq, "ic": ic, **tops, "base": base}


def cv_summary(table: dict[str, np.ndarray]) -> dict[str, np.ndarray | float | int]:
    """:func:`cv_table` を、すべてのブロックの月を集めた単純平均にする。

    Args:
        table (dict[str, np.ndarray]): :func:`cv_table` の結果。

    Returns:
        dict[str, np.ndarray | float | int]: ``ic`` / ``top10`` / ``top30``（設定ごとの平均）、``base``（無選択の水準）、
        ``n_months``（月の数）。

    Examples:
        >>> t = {"month": np.array([1, 2]), "ic": np.array([[0.1], [0.3]]),
        ...      "top10": np.array([[0.6], [0.7]]), "top30": np.array([[0.5], [0.6]]),
        ...      "base": np.array([0.5, 0.5])}
        >>> round(float(cv_summary(t)["ic"][0]), 6), cv_summary(t)["n_months"]
        (0.2, 2)
    """
    return {
        "ic": table["ic"].mean(axis=0),
        **{key: table[key].mean(axis=0) for key in TOP_LEVELS},
        "base": float(table["base"].mean()),
        "n_months": len(table["month"]),
    }


def select_alpha(
    scores: np.ndarray,
    alphas: np.ndarray = ALPHAS,
    floor: float = 0.0,
    fallback: float = FALLBACK_ALPHA,
) -> tuple[float, bool]:
    """基準が最大の α を選ぶ（同点は大きい方。最大値が ``floor`` 以下なら ``fallback``）。

    Args:
        scores (np.ndarray): α ごとの基準（大きいほど良い）。
        alphas (np.ndarray): α の候補（昇順）。
        floor (float): 無選択の水準（IC なら 0）。
        fallback (float): 最大値が ``floor`` 以下のときの α。

    Returns:
        tuple[float, bool]: 選んだ α と、``fallback`` を使ったか。

    Examples:
        >>> select_alpha(np.array([0.1, 0.3, 0.3, 0.2]), np.array([1.0, 10.0, 100.0, 1000.0]))
        (100.0, False)
        >>> select_alpha(np.array([-0.1, 0.0]), np.array([1.0, 10.0]))
        (10000000.0, True)
    """
    scores = np.asarray(scores, dtype=float)
    best = float(np.max(scores))
    if best <= floor:
        return float(fallback), True
    cand = np.flatnonzero(scores >= best - TIE_TOL)
    return float(np.asarray(alphas)[cand.max()]), False


def select_rounds(scores: np.ndarray, rounds: tuple[int, ...] = ROUNDS) -> int:
    """基準が最大の木の本数を選ぶ（同点は少ない方）。

    Args:
        scores (np.ndarray): 本数ごとの基準（大きいほど良い）。
        rounds (tuple[int, ...]): 本数の候補（昇順）。

    Returns:
        int: 選んだ本数。

    Examples:
        >>> select_rounds(np.array([0.01, 0.03, 0.03, 0.02, 0.0]))
        50
    """
    scores = np.asarray(scores, dtype=float)
    cand = np.flatnonzero(scores >= float(np.max(scores)) - TIE_TOL)
    return int(rounds[cand.min()])


def ridge_design(X: np.ndarray) -> np.ndarray:
    """リッジの入力 ``nan_to_num(X − 0.5)`` を float64 で返す（引き算は元の型で行う。``ml._ridge_predict`` と同じ値）。

    Args:
        X (np.ndarray): パーセンタイルの特徴量（float32、欠損は NaN）。

    Returns:
        np.ndarray: float64 の行列（欠損は 0 = 中央）。

    Examples:
        >>> ridge_design(np.array([[0.75, np.nan]], dtype=np.float32)).tolist()
        [[0.25, 0.0]]
    """
    return np.nan_to_num(X - 0.5).astype(np.float64, order="C")


@dataclass
class MonthStats:
    """月ごとのリッジの十分統計量。

    Attributes:
        months (pd.DatetimeIndex): 形成月（昇順、M 個）。
        gram (np.ndarray): (M, p, p) の ``Z_m' Z_m``。
        xty (np.ndarray): (M, p) の ``Z_m' y_m``。
        xsum (np.ndarray): (M, p) の列の和。
        n (np.ndarray): (M,) の行数。
        ysum (np.ndarray): (M,) の目的変数の和。
    """

    months: pd.DatetimeIndex
    gram: np.ndarray
    xty: np.ndarray
    xsum: np.ndarray
    n: np.ndarray
    ysum: np.ndarray


def month_stats(
    Z: np.ndarray, y: np.ndarray, row_months: pd.DatetimeIndex | pd.Index
) -> MonthStats:
    """月ごとの十分統計量を作る。

    Args:
        Z (np.ndarray): (行, p) のリッジの入力（:func:`ridge_design`）。
        y (np.ndarray): (行,) の目的変数。
        row_months (pd.DatetimeIndex | pd.Index): (行,) の形成月。

    Returns:
        MonthStats: 月ごとの ``Z'Z``・``Z'y``・列の和・行数・``y`` の和。

    Examples:
        >>> st = month_stats(np.ones((3, 2)), np.ones(3), pd.to_datetime(["2010-01-31"] * 2 + ["2010-02-28"]))
        >>> st.n.tolist(), st.gram[0].tolist()
        ([2.0, 1.0], [[2.0, 2.0], [2.0, 2.0]])
    """
    rm = pd.DatetimeIndex(row_months)
    uniq, inv = np.unique(rm.to_numpy(), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    n_m, p = len(uniq), Z.shape[1]
    gram = np.empty((n_m, p, p))
    xty = np.empty((n_m, p))
    xsum = np.empty((n_m, p))
    n = np.empty(n_m)
    ysum = np.empty(n_m)
    y = np.asarray(y, dtype=np.float64)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        for j in range(n_m):
            idx = order[bounds[j] : bounds[j + 1]]
            zj = Z[idx]
            yj = y[idx]
            gram[j] = zj.T @ zj
            xty[j] = zj.T @ yj
            xsum[j] = zj.sum(axis=0)
            n[j] = len(idx)
            ysum[j] = yj.sum()
    return MonthStats(pd.DatetimeIndex(uniq), gram, xty, xsum, n, ysum)


def ridge_alpha_path(
    stats: MonthStats, mask: np.ndarray, alphas: np.ndarray = ALPHAS
) -> tuple[np.ndarray, np.ndarray]:
    """``mask`` の月で学習した ``Ridge(α, 切片あり)`` の係数と切片を、すべての α について一度に出す。

    中心化した Gram 行列 ``G_c = Σ Z'Z − n μμ'`` を固有値分解（``G_c = V Λ V'``）し、
    ``β(α) = V (Λ + αI)^{-1} V' (Z'y − n μ ȳ)``、切片 ``ȳ − μ'β(α)``。sklearn の ``Ridge(alpha, fit_intercept=True)``
    （X と y を中心化してから解く）と同じ解。

    Args:
        stats (MonthStats): :func:`month_stats` の結果。
        mask (np.ndarray): (M,) の真偽。学習に使う月。
        alphas (np.ndarray): α の候補。

    Returns:
        tuple[np.ndarray, np.ndarray]: (p, K) の係数と (K,) の切片（K = α の数）。

    Raises:
        ValueError: 学習に使う行が無いとき。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.normal(size=(50, 3)); y = Z @ np.array([1.0, 0.0, -1.0]) + 2.0
        >>> st = month_stats(Z, y, pd.to_datetime(["2010-01-31"] * 50))
        >>> coef, b0 = ridge_alpha_path(st, np.array([True]), np.array([1e-9]))
        >>> bool(np.allclose(coef[:, 0], [1.0, 0.0, -1.0])), bool(np.isclose(b0[0], 2.0))
        (True, True)
    """
    w = np.asarray(mask, dtype=bool).astype(np.float64)
    n = float(w @ stats.n)
    if n <= 0:
        raise ValueError("学習に使う行がありません")
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        gram = np.tensordot(w, stats.gram, axes=1)
        xty = w @ stats.xty
        mu = (w @ stats.xsum) / n
        ybar = float(w @ stats.ysum) / n
        gc = gram - n * np.outer(mu, mu)
        gc = 0.5 * (gc + gc.T)
        bc = xty - n * mu * ybar
        lam, vec = np.linalg.eigh(gc)
        proj = vec.T @ bc
        coef = vec @ (proj[:, None] / (lam[:, None] + np.asarray(alphas)[None, :]))
        intercept = ybar - mu @ coef
    return coef, intercept


def original_alpha(Z: np.ndarray, y: np.ndarray) -> float:
    """t014 の元のリッジが選ぶ α（学習データの中の一個抜き、``RidgeCV`` の 11 個の候補）。

    Args:
        Z (np.ndarray): 学習の窓の :func:`ridge_design`。
        y (np.ndarray): 目的変数。

    Returns:
        float: ``RidgeCV(alphas=ORIG_ALPHAS).fit(Z, y).alpha_``。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> original_alpha(rng.normal(size=(200, 3)), rng.normal(size=200)) in ORIG_ALPHAS
        True
    """
    from sklearn.linear_model import RidgeCV

    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        return float(RidgeCV(alphas=ORIG_ALPHAS).fit(Z, y).alpha_)


def lgbm_model(seed: int, n_estimators: int | None = None) -> lgb.LGBMRegressor:
    """t014 と同じ設定の LightGBM 回帰（``ml.PARAMS``、10 スレッド）。

    Args:
        seed (int): 乱数種。
        n_estimators (int | None): 木の本数（``None`` なら ``ml.PARAMS`` の 400 本）。

    Returns:
        lgb.LGBMRegressor: 学習前のモデル。

    Examples:
        >>> lgbm_model(0).get_params()["n_estimators"]
        400
    """
    params = dict(ml.PARAMS)
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    return lgb.LGBMRegressor(objective="regression", random_state=seed, **params)


def predict_rounds(
    model: lgb.LGBMRegressor, X: np.ndarray, rounds: tuple[int, ...] = ROUNDS
) -> np.ndarray:
    """学習済みのモデルで、``rounds`` の各本数目までの木を使って予測する。

    Args:
        model (lgb.LGBMRegressor): 学習済みのモデル。
        X (np.ndarray): (行, 特徴量)。
        rounds (tuple[int, ...]): 使う木の本数。

    Returns:
        np.ndarray: (行, 本数の数) の予測。

    Examples:
        >>> predict_rounds(model, X).shape  # doctest: +SKIP
        (100, 5)
    """
    return np.column_stack([model.predict(X, num_iteration=r) for r in rounds])


def lgbm_test_predictions(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: pd.DataFrame,
    seeds: tuple[int, ...] = ml.SEEDS,
    rounds: tuple[int, ...] = ROUNDS,
) -> pd.DataFrame:
    """最終モデル（乱数種ごとに 400 本）を学習し、各本数目までの予測を返す。

    Args:
        Xtr (np.ndarray): 学習の窓の特徴量（``X.reindex(tr.index).to_numpy()``、``ml.walkforward`` と同じ）。
        ytr (np.ndarray): 目的変数。
        Xte (pd.DataFrame): 予測する行（(月, 銘柄) × 特徴量）。
        seeds (tuple[int, ...]): 乱数種。
        rounds (tuple[int, ...]): 予測に使う木の本数。

    Returns:
        pd.DataFrame: ``Xte`` の行 × (乱数種, 本数の位置) の予測。

    Examples:
        >>> lgbm_test_predictions(Xtr, ytr, Xte).columns.names  # doctest: +SKIP
        FrozenList(['seed', 'k'])
    """
    xv = Xte.to_numpy()
    blocks, cols = [], []
    for seed in seeds:
        model = lgbm_model(seed)
        model.fit(Xtr, ytr)
        blocks.append(predict_rounds(model, xv, rounds))
        cols += [(seed, k) for k in range(len(rounds))]
    return pd.DataFrame(
        np.hstack(blocks),
        index=Xte.index,
        columns=pd.MultiIndex.from_tuples(cols, names=["seed", "k"]),
    )


@dataclass
class HonestResult:
    """:func:`honest_walkforward` の結果。

    Attributes:
        learner (str): ``"ridge"`` か ``"lgbm"``。
        grid (np.ndarray): 設定の候補（α か木の本数）。
        score (pd.DataFrame): 選んだ設定のスコア（月末 × 銘柄の月ごとのパーセンタイル。``ml.walkforward`` と同じ形）。
        choice (dict[int, float]): スコア年 → 選んだ設定。
        orig_choice (dict[int, float]): スコア年 → t014 の元の設定（リッジは ``RidgeCV`` の α、LightGBM は 400）。
        log (list[dict]): 12 月ごとの記録（ブロック、交差検証の曲線、選んだ設定、時間など）。
        oof (pd.DataFrame): ブロックの外の予測。列 ``december``・``month``・``bid``・``fold``・``y`` と設定の位置 0..K−1。
        test (pd.DataFrame): 最終モデルの予測（(月, 銘柄) × 設定の位置。LightGBM は (乱数種, 位置)）。
    """

    learner: str
    grid: np.ndarray
    score: pd.DataFrame
    choice: dict[int, float]
    orig_choice: dict[int, float]
    log: list[dict]
    oof: pd.DataFrame
    test: pd.DataFrame


def grid_position(grid: np.ndarray, value: float) -> int:
    """設定の値の、候補の中での位置。

    Args:
        grid (np.ndarray): 候補。
        value (float): 値。

    Returns:
        int: 位置。

    Raises:
        KeyError: 候補に無いとき。

    Examples:
        >>> grid_position(ALPHAS, 1000.0)
        6
    """
    hit = np.flatnonzero(np.isclose(np.asarray(grid, dtype=float), value, rtol=1e-12))
    if len(hit) != 1:
        raise KeyError(value)
    return int(hit[0])


def assemble(
    test: pd.DataFrame,
    choice: dict[int, float],
    learner: str,
    grid: np.ndarray,
    seeds: tuple[int, ...] = ml.SEEDS,
) -> pd.DataFrame:
    """最終モデルの予測から、年ごとの設定でスコアを組み立てる（``ml.walkforward`` と同じ計算の順）。

    リッジは予測を月ごとのパーセンタイルにする。LightGBM は乱数種ごとのパーセンタイルを順に足して平均する。

    Args:
        test (pd.DataFrame): :attr:`HonestResult.test`。
        choice (dict[int, float]): スコア年 → 設定（α か木の本数）。
        learner (str): ``"ridge"`` か ``"lgbm"``。
        grid (np.ndarray): 設定の候補。
        seeds (tuple[int, ...]): LightGBM の乱数種。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア（0〜1）。

    Examples:
        >>> assemble(res.test, {2016: 100}, "lgbm", np.array(ROUNDS))  # doctest: +SKIP
    """
    years = np.asarray(test.index.get_level_values("month").year)
    preds = []
    for year in sorted(choice):
        k = grid_position(grid, choice[year])
        part = test.loc[years == year]
        if learner == "ridge":
            p = pd.Series(part[k].to_numpy(), index=part.index)
            preds.append(p.groupby(level="month").rank(pct=True))
            continue
        acc = pd.Series(0.0, index=part.index)
        for seed in seeds:
            p = pd.Series(part[(seed, k)].to_numpy(), index=part.index)
            acc += p.groupby(level="month").rank(pct=True) / len(seeds)
        preds.append(acc)
    return pd.concat(preds).unstack("bid")


def _setting_columns(grid: np.ndarray) -> list[int]:
    """設定の位置の列名 0..K−1。"""
    return list(range(len(grid)))


def honest_walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    h: int = 3,
    learner: str = "ridge",
    months: pd.DatetimeIndex | None = None,
    verbose: bool = True,
) -> HonestResult:
    """毎年末に、交差検証で選んだ複雑さで学び直し、翌年 1〜12 月のスコアを作る。

    学習の窓・予測する行・乱数種・パーセンタイルの作り方は ``ml.walkforward`` と同じ。違うのは複雑さの選び方だけ。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量（float32、月の昇順）。
        y (pd.Series): (月, 銘柄) → 目的変数。
        h (int): 目的変数の月数（実現済みの判定とパージに使う）。
        learner (str): ``"ridge"`` か ``"lgbm"``。
        months (pd.DatetimeIndex | None): スコア月（既定は :func:`data.score_months`）。
        verbose (bool): 12 月ごとに進み具合を表示するか。

    Returns:
        HonestResult: スコア・選んだ設定・記録・ブロックの外の予測・最終モデルの予測。

    Raises:
        ValueError: ``learner`` が不明なとき。

    Examples:
        >>> res = honest_walkforward(X, target(3), 3, "ridge")  # doctest: +SKIP
        >>> res.choice[2016]  # doctest: +SKIP
    """
    if learner not in LEARNERS:
        raise ValueError(learner)
    months = data.score_months() if months is None else pd.DatetimeIndex(months)
    grid = ALPHAS if learner == "ridge" else np.array(ROUNDS)
    k_cols = _setting_columns(grid)
    month_idx = X.index.get_level_values("month")
    ym = y.index.get_level_values("month")
    y_all = y.loc[ym >= ml.TRAIN_START].sort_index()
    row_month = y_all.index.get_level_values("month")
    if learner == "ridge":
        z_all = ridge_design(X.reindex(y_all.index).to_numpy())
        stats = month_stats(z_all, y_all.to_numpy(), row_month)
    logs: list[dict] = []
    oofs: list[pd.DataFrame] = []
    tests: list[pd.DataFrame] = []
    choice: dict[int, float] = {}
    orig_choice: dict[int, float] = {}
    for year in sorted(set(months.year)):
        t0 = time.time()
        last = last_formation(year, h)
        te_mask = (month_idx.year == year) & month_idx.isin(months)
        Xte = X.loc[te_mask]
        if Xte.empty:
            continue
        n_win = int(
            np.searchsorted(row_month.to_numpy(), last.to_datetime64(), "right")
        )
        tr = y_all.iloc[:n_win]
        rm = tr.index.get_level_values("month")
        win_months = pd.DatetimeIndex(rm.unique())
        folds = purged_folds(win_months)
        check_folds(folds, win_months, last)
        valid = [f for f in folds if f.valid]
        ytr = tr.to_numpy()
        oof = np.full((n_win, len(grid)), np.nan)
        fold_id = np.full(n_win, -1)
        if learner == "ridge":
            ztr = z_all[:n_win]
            for f in valid:
                coef, b0 = ridge_alpha_path(stats, stats.months.isin(f.train))
                rows = np.asarray(rm.isin(f.test))
                with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
                    oof[rows] = ztr[rows] @ coef + b0
                fold_id[rows] = f.block
            orig = original_alpha(ztr, ytr)
        else:
            xtr = X.reindex(tr.index).to_numpy()
            for f in valid:
                trn = np.asarray(rm.isin(f.train))
                rows = np.asarray(rm.isin(f.test))
                model = lgbm_model(CV_SEED)
                model.fit(xtr[trn], ytr[trn])
                oof[rows] = predict_rounds(model, xtr[rows])
                fold_id[rows] = f.block
            orig = float(ORIG_ROUNDS)
        held = fold_id >= 0
        held_months = set(rm[held])
        expect = {m for f in valid for m in f.test}
        if held_months != expect:
            raise AssertionError(
                f"{year}: ブロックの外の予測の月が、使えるブロックの月と違う"
            )
        fallback = len(valid) < MIN_FOLDS
        if held.any():
            summ = cv_summary(cv_table(oof[held], ytr[held], rm[held]))
        else:
            summ = {
                "ic": np.full(len(grid), np.nan),
                **{key: np.full(len(grid), np.nan) for key in TOP_LEVELS},
                "base": np.nan,
                "n_months": 0,
            }
        nonpos = False
        if fallback:
            chosen = orig
        elif learner == "ridge":
            chosen, nonpos = select_alpha(summ["ic"])
        else:
            chosen = float(select_rounds(summ["ic"]))
        if learner == "ridge":
            coef, b0 = ridge_alpha_path(stats, np.asarray(stats.months <= last))
            with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
                pte = ridge_design(Xte.to_numpy()) @ coef + b0
            tests.append(pd.DataFrame(pte, index=Xte.index, columns=k_cols))
        else:
            tests.append(lgbm_test_predictions(xtr, ytr, Xte))
        choice[year] = chosen
        orig_choice[year] = orig
        oofs.append(
            pd.DataFrame(
                {
                    "december": year - 1,
                    "month": rm[held],
                    "bid": tr.index.get_level_values("bid")[held],
                    "fold": fold_id[held],
                    "y": ytr[held],
                    **{k: oof[held, k] for k in k_cols},
                }
            )
        )
        k_ch = grid_position(grid, chosen)
        k_or = grid_position(grid, orig)
        logs.append(
            {
                "december": year - 1,
                "year": year,
                "last_formation": f"{last:%Y-%m}",
                "n_rows": n_win,
                "n_window_months": len(win_months),
                "folds": [
                    {
                        "block": f.block,
                        "n_test_months": len(f.test),
                        "n_train_months": len(f.train),
                        "valid": f.valid,
                    }
                    for f in folds
                ],
                "n_valid_folds": len(valid),
                "fallback_folds": fallback,
                "nonpos_fallback": nonpos,
                "chosen": chosen,
                "orig": orig,
                "n_cv_months": int(summ["n_months"]),
                "base": float(summ["base"]),
                **{key: [float(v) for v in summ[key]] for key in ("ic", *TOP_LEVELS)},
                **{
                    f"{key}_{tag}": float(summ[key][k])
                    for key in ("ic", *TOP_LEVELS)
                    for tag, k in (("chosen", k_ch), ("orig", k_or))
                },
                "seconds": round(time.time() - t0, 2),
            }
        )
        if verbose:
            print(
                f"  {learner} {year}: rows {n_win:,}, folds {len(valid)}/{len(folds)}, "
                f"chosen {chosen:g} (orig {orig:g}), IC {summ['ic'][k_ch]:.4f} "
                f"(orig {summ['ic'][k_or]:.4f}), {time.time() - t0:.1f}s",
                flush=True,
            )
    test = pd.concat(tests)
    score = assemble(test, choice, learner, grid)
    return HonestResult(
        learner=learner,
        grid=grid,
        score=score,
        choice=choice,
        orig_choice=orig_choice,
        log=logs,
        oof=pd.concat(oofs, ignore_index=True),
        test=test,
    )


def choose(res: HonestResult, criterion: str = "ic") -> dict[int, float]:
    """保存したブロックの外の予測から、基準を指定して設定を選び直す（学び直さない）。

    規則は本命と同じ（リッジは同点なら α の大きい方、最大値が無選択の水準以下なら 10^7。LightGBM は同点なら少ない方）。
    無選択の水準は、``ic`` なら 0、``top10`` / ``top30`` なら目的変数のパーセンタイルの月の平均。

    Args:
        res (HonestResult): :func:`honest_walkforward` の結果。
        criterion (str): ``"ic"``、``"top10"``、``"top30"``。

    Returns:
        dict[int, float]: スコア年 → 設定。

    Examples:
        >>> choose(res, "ic") == res.choice  # doctest: +SKIP
        True
    """
    k_cols = _setting_columns(res.grid)
    out: dict[int, float] = {}
    by_year = {e["year"]: e for e in res.log}
    for year in sorted(res.choice):
        if by_year[year]["fallback_folds"]:
            out[year] = res.orig_choice[year]
            continue
        part = res.oof[res.oof["december"] == year - 1]
        summ = cv_summary(
            cv_table(part[k_cols].to_numpy(), part["y"].to_numpy(), part["month"])
        )
        if res.learner == "ridge":
            floor = 0.0 if criterion == "ic" else float(summ["base"])
            out[year] = select_alpha(summ[criterion], res.grid, floor=floor)[0]
        else:
            out[year] = float(select_rounds(summ[criterion], tuple(res.grid)))
    return out
