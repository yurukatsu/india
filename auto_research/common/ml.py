"""walk-forward 学習の共通部品（t010 以降）。

t007 の手順を一般化したもの。毎年 12 月末に、その時点で結果が実現済みの形成月（``選択日 − 目的変数の月数`` 以前）
だけで学習し直し、翌年 1〜12 月のスコアを作る。特徴量と目的変数の作り方は t007 と同じ
（:func:`auto_research.t007_ml_walkforward.run.design_matrix` / ``target``）。

t007 との違い:

- 目的関数を選べる（回帰、``lambdarank``、``rank_xendcg``）。順位学習では、目的変数のパーセンタイルを
  ``n_bins`` 段階の整数ラベルにし、月をクエリ（グループ）にする。
- 乱数種ごとの予測を月ごとのパーセンタイルにしてから平均する（順位学習のスコアは尺度が決まらないため）。
- 学習スコアを ``cache/ml/`` にキャッシュする。名前に封印の状態とコードのハッシュを入れるので、コードを
  変えると作り直す（t007 で古いキャッシュが残った反省）。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, data
from .fingerprint import input_tag

TRAIN_START = pd.Timestamp("2004-01-31")
SEEDS = (0, 1, 2)
PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.02,
    "num_leaves": 16,
    "min_child_samples": 300,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 5.0,
    "n_jobs": 10,
    "verbose": -1,
}
RANK_OBJECTIVES = ("lambdarank", "rank_xendcg")


def code_hash() -> str:
    """学習スコアのキャッシュ名に付ける、関係するコードと入力データのハッシュ（8 桁）。

    第 10 ラウンドまではコードだけだったので、上流の特徴量が直されても、直す前のデータで学んだスコアを
    使い続けていた（``README.md`` §16）。今は入力データの指紋（:func:`.fingerprint.input_tag`）も入れる。

    Returns:
        str: ``common/{data,features,ml,signals}.py``、t007 の特徴量・目的変数のコード、入力データの指紋の
        MD5 の先頭 8 桁。

    Examples:
        >>> len(code_hash())
        8
    """
    here = Path(__file__).resolve().parent
    files = [
        here / "data.py",
        here / "features.py",
        here / "ml.py",
        here / "signals.py",
    ]
    files.append(here.parent / "t007_ml_walkforward" / "run.py")
    files.append(here.parent / "analysis" / "a01_signal_scan" / "scan.py")
    src = b"".join(f.read_bytes() for f in files) + input_tag().encode()
    return hashlib.md5(src).hexdigest()[:8]


def cached(key: str, build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """学習スコアをキャッシュから読むか、作って保存する。

    Args:
        key (str): 設定を表す名前（例 ``"lambdarank_h3"``）。
        build (Callable[[], pd.DataFrame]): キャッシュが無いときに呼ぶ関数。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。

    Examples:
        >>> score = cached("reg_h3", lambda: walkforward(X, y3, 3))  # doctest: +SKIP
    """
    tag = "unsealed" if config.unsealed() else "sealed"
    path = config.CACHE_DIR / "ml" / f"{key}_{tag}_{code_hash()}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    score = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    score.to_pickle(path)
    return score


def to_labels(y: pd.Series, n_bins: int) -> np.ndarray:
    """パーセンタイル（0〜1）を ``0..n_bins-1`` の整数ラベルにする（大きいほど良い）。

    Args:
        y (pd.Series): パーセンタイル。
        n_bins (int): 段階数。

    Returns:
        np.ndarray: 整数ラベル。

    Examples:
        >>> to_labels(pd.Series([0.05, 0.5, 1.0]), 10).tolist()
        [0, 5, 9]
    """
    return np.minimum((y.to_numpy() * n_bins).astype(int), n_bins - 1)


def _ridge_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """リッジ回帰で学習して予測する（正則化の強さは学習データの中の一個抜き交差検証で選ぶ）。

    特徴量はパーセンタイルなので、欠損を中央の 0.5 で埋めて 0.5 を引く（欠損 = 情報なし）。

    Args:
        Xtr (np.ndarray): 学習の特徴量。
        ytr (np.ndarray): 学習の目的変数。
        Xte (np.ndarray): 予測する特徴量。

    Returns:
        np.ndarray: 予測値。

    Examples:
        >>> _ridge_predict(np.random.rand(100, 3), np.random.rand(100), np.random.rand(5, 3)).shape
        (5,)
    """
    from sklearn.linear_model import RidgeCV

    model = RidgeCV(alphas=np.logspace(0, 5, 11))
    model.fit(np.nan_to_num(Xtr - 0.5), ytr)
    return model.predict(np.nan_to_num(Xte - 0.5))


def walkforward(
    X: pd.DataFrame,
    y: pd.Series,
    h: int,
    objective: str = "regression",
    n_bins: int = 10,
    params: dict | None = None,
    seeds: tuple[int, ...] = SEEDS,
    sample_weight: Callable[[pd.Series], np.ndarray] | None = None,
) -> pd.DataFrame:
    """毎年末に学習し直し、翌年 1〜12 月のスコア（月ごとのパーセンタイル）を作る。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。月の昇順に並んでいること。
        y (pd.Series): (月, 銘柄) → 目的変数（先のリターンのユニバース内パーセンタイル）。
        h (int): 目的変数の月数（実現済みの判定に使う）。
        objective (str): ``"regression"``、``"lambdarank"``、``"rank_xendcg"``、``"ridge"``（線形。
            :func:`_ridge_predict`）。
        n_bins (int): 順位学習のラベルの段階数。
        params (dict | None): LightGBM のパラメータ（既定は :data:`PARAMS`）。
        seeds (tuple[int, ...]): 乱数種（予測はパーセンタイルにして平均）。
        sample_weight (Callable[[pd.Series], np.ndarray] | None): 学習の目的変数から重みを作る関数（回帰のみ）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア（0〜1）。

    Examples:
        >>> score = walkforward(X, target(3), 3, objective="lambdarank")  # doctest: +SKIP
    """
    params = {**PARAMS, **(params or {})}
    months = data.score_months()
    month_idx = X.index.get_level_values("month")
    preds = []
    for year in sorted(set(months.year)):
        t_sel = pd.Timestamp(f"{year - 1}-12-31")
        last_formation = t_sel - pd.offsets.MonthEnd(h)
        ym = y.index.get_level_values("month")
        tr = y.loc[(ym >= TRAIN_START) & (ym <= last_formation)].sort_index()
        Xtr = X.reindex(tr.index).to_numpy()
        te_mask = (month_idx.year == year) & month_idx.isin(months)
        Xte = X.loc[te_mask]
        if Xte.empty:
            continue
        acc = pd.Series(0.0, index=Xte.index)
        if objective == "ridge":
            p = pd.Series(
                _ridge_predict(Xtr, tr.to_numpy(), Xte.to_numpy()), index=Xte.index
            )
            preds.append(p.groupby(level="month").rank(pct=True))
            print(
                f"  ridge h{h} {year}: train {len(tr):,} rows (≤ {last_formation:%Y-%m})",
                flush=True,
            )
            continue
        for seed in seeds:
            if objective in RANK_OBJECTIVES:
                groups = tr.groupby(level="month", sort=False).size().to_numpy()
                model = lgb.LGBMRanker(objective=objective, random_state=seed, **params)
                model.fit(Xtr, to_labels(tr, n_bins), group=groups)
            else:
                model = lgb.LGBMRegressor(
                    objective=objective, random_state=seed, **params
                )
                sw = sample_weight(tr) if sample_weight is not None else None
                model.fit(Xtr, tr.to_numpy(), sample_weight=sw)
            p = pd.Series(model.predict(Xte.to_numpy()), index=Xte.index)
            acc += p.groupby(level="month").rank(pct=True) / len(seeds)
        preds.append(acc)
        print(
            f"  {objective} h{h} {year}: train {len(tr):,} rows (≤ {last_formation:%Y-%m})",
            flush=True,
        )
    return pd.concat(preds).unstack("bid")


def blend(
    name: str,
    build_xy: Callable[[], tuple[pd.DataFrame, pd.Series]],
    h: int = 3,
) -> dict[str, pd.DataFrame]:
    """リッジと LightGBM 回帰の walk-forward スコアと、その等ウェイト合成（t014 の手順）を返す。

    Args:
        name (str): キャッシュの名前に使う設定名（``ridge_{name}`` / ``lgbm_{name}``）。
        build_xy (Callable[[], tuple[pd.DataFrame, pd.Series]]): 特徴量の行列と目的変数を作る関数。
            キャッシュが両方あれば呼ばない。
        h (int): 目的変数の月数（実現済みの判定に使う）。

    Returns:
        dict[str, pd.DataFrame]: ``main``（2 つのパーセンタイルの等ウェイト平均）、``ridge``、``lgbm``。

    Examples:
        >>> sc = blend("more_data", lambda: (X, y3))  # doctest: +SKIP
        >>> sorted(sc)  # doctest: +SKIP
        ['lgbm', 'main', 'ridge']
    """
    from .portfolio import combine, cs_pct

    state: dict[str, object] = {}

    def xy() -> tuple[pd.DataFrame, pd.Series]:
        if not state:
            state["X"], state["y"] = build_xy()
            print(f"  design matrix {name}: {state['X'].shape}", flush=True)
        return state["X"], state["y"]

    ridge = cached(f"ridge_{name}", lambda: walkforward(*xy(), h, objective="ridge"))
    lgbm = cached(f"lgbm_{name}", lambda: walkforward(*xy(), h, objective="regression"))
    return {
        "main": combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)}),
        "ridge": ridge,
        "lgbm": lgbm,
    }
