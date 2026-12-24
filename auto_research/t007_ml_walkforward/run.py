"""t007: LightGBM を walk-forward で学習したスコア（人がシグナルを選ばない）。

t005 で、開発期間全体を見てシグナルを選ぶと成績が大きく上振れすることが分かった。ここでは選択と重み付けを
学習に任せ、各年の学習にはその時点で実現済みのデータだけを使う。

- 特徴量: 各月ユニバース内のパーセンタイル。``main`` は a01 の全シグナル（core 123、自前の価格特徴量 26、
  保有者構成 13、予想改訂、RepRisk）に、株の年齢分布（``holding_age`` 19 本。STCG/LTCG の崖の前後の
  含み益など）と Healthy Compounder（``hc`` 12 本）を加えた 195 本。
- 目的変数: 12 か月先リターンのユニバース内パーセンタイル（外れ値に強く、組み方の長い保有に合わせる）。
- 学習: 毎年 12 月末に、2004-01 から「選択日 − 12 か月」までの形成月（結果が実現済み）で学習し直し、
  翌年 1〜12 月のスコアに使う。ハイパーパラメータは結果を見る前に固定（下の ``PARAMS``）、3 つの乱数種の平均。
- 組み方: t004 と同じ（上位 10% で買い、30% 未満で売る、継続保有はドリフト）。

変種: 特徴量を a01 のシグナルだけにした版（``base_feats``）、目的変数を 3 か月先にした版（``h3``）、
main のスコアを毎月フルリバランスの上位 20% で組んだ版（``full20``）。

実行: ``uv run python -m auto_research.t007_ml_walkforward.run``（数分）
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import (
    forward_returns,
    full_returns,
    load_signals,
)
from auto_research.common import config, data, ml
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import cs_pct, hysteresis_portfolio

TRIAL = "t007"
NAME = "ml_walkforward"
PARENT = "t005"
SUMMARY = (
    "LightGBM（195 特徴量のパーセンタイル → 12 か月先リターンのパーセンタイル）を毎年末に実現済みデータだけで"
    "学習し直したスコア。組み方は t004 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）"
)
OUT = Path(__file__).resolve().parent / "output"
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


def extra_signals() -> dict[str, pd.DataFrame]:
    """a01 に無い特徴量（株の年齢分布、Healthy Compounder）を読む。

    Returns:
        dict[str, pd.DataFrame]: ``{グループ}:{名前}`` → スコア月 × 銘柄（ユニバース外は NaN）。

    Examples:
        >>> sorted(extra_signals())[:2]  # doctest: +SKIP
        ['ha:cgo_all', 'ha:cgo_lt']
    """
    out = {}
    for group, prefix in (("holding_age", "ha"), ("hc", "hc")):
        names = sorted(
            p.name for p in (config.INPUT_DIR / "alpha" / group).iterdir() if p.is_dir()
        )
        for name in names:
            out[f"{prefix}:{name}"] = data.mask_universe(data.alpha(f"{group}/{name}"))
    return out


def design_matrix(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """特徴量をパーセンタイルにして縦持ちの行列にする（行はユニバース構成銘柄 × 月）。

    Args:
        signals (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄。

    Returns:
        pd.DataFrame: (月, 銘柄) × 特徴量（float32、欠損は NaN）。

    Examples:
        >>> X = design_matrix(load_signals())  # doctest: +SKIP
    """
    mem = data.members()
    mem = mem.loc[mem.index >= TRAIN_START]
    idx = mem.stack()
    idx = idx[idx].index
    cols = {}
    for name, panel in signals.items():
        pct = cs_pct(panel.reindex(index=mem.index, columns=mem.columns))
        cols[name] = pct.stack(future_stack=True).reindex(idx).astype("float32")
    X = pd.DataFrame(cols, index=idx)
    X.index.names = ["month", "bid"]
    return X


def target(h: int) -> pd.Series:
    """``h`` か月先リターンのユニバース内パーセンタイル（縦持ち）。

    Args:
        h (int): 月数。

    Returns:
        pd.Series: (月, 銘柄) → パーセンタイル。先のリターンが無ければ含まない。

    Examples:
        >>> target(12).groupby(level=0).mean().round(2).unique()  # doctest: +SKIP
        array([0.5])
    """
    fwd = forward_returns(full_returns(), h)
    mem = (
        data.members()
        .reindex(index=fwd.index, columns=fwd.columns)
        .fillna(False)
        .astype(bool)
    )
    pct = fwd.where(mem).rank(axis=1, pct=True)
    y = pct.stack().dropna()
    y.index.names = ["month", "bid"]
    return y


def walkforward_score(
    X: pd.DataFrame, y: pd.Series, h: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """毎年末に学習し直し、翌年 1〜12 月のスコアを作る。

    Args:
        X (pd.DataFrame): :func:`design_matrix`。
        y (pd.Series): :func:`target`。
        h (int): 目的変数の月数（実現済みの判定に使う）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア（月末 × 銘柄）と、年 × 特徴量の重要度（gain の割合）。

    Examples:
        >>> score, imp = walkforward_score(X, target(12), 12)  # doctest: +SKIP
    """
    months = data.score_months()
    month_idx = X.index.get_level_values("month")
    preds, imps = [], {}
    for year in sorted(set(months.year)):
        t_sel = pd.Timestamp(f"{year - 1}-12-31")
        last_formation = t_sel - pd.offsets.MonthEnd(h)
        tr = y.loc[
            (y.index.get_level_values("month") >= TRAIN_START)
            & (y.index.get_level_values("month") <= last_formation)
        ]
        Xtr = X.reindex(tr.index)
        te_mask = (month_idx.year == year) & month_idx.isin(months)
        Xte = X.loc[te_mask]
        if Xte.empty:
            continue
        p = np.zeros(len(Xte))
        gain = np.zeros(X.shape[1])
        for seed in SEEDS:
            model = lgb.LGBMRegressor(random_state=seed, **PARAMS)
            model.fit(Xtr.to_numpy(), tr.to_numpy())
            p += model.predict(Xte.to_numpy()) / len(SEEDS)
            gain += model.booster_.feature_importance("gain")
        preds.append(pd.Series(p, index=Xte.index))
        imps[year] = pd.Series(gain / gain.sum(), index=X.columns)
        print(
            f"  {year}: train {len(tr):,} rows (≤ {last_formation:%Y-%m}), predict {len(Xte):,}",
            flush=True,
        )
    score = pd.concat(preds).unstack("bid")
    return score, pd.DataFrame(imps).T


def seal_tag() -> str:
    """封印の状態を表す文字列（キャッシュの名前に使う）。"""
    return "unsealed" if config.unsealed() else "sealed"


def score_path(key: str, seal: str | None = None) -> Path:
    """学習スコアのキャッシュの場所。封印の状態・コード・入力データごとに分ける（解除時は封印期間の予測も要るため）。

    Args:
        key (str): 版の名前。
        seal (str | None): ``"sealed"`` か ``"unsealed"``。``None`` なら今の状態。

    Returns:
        Path: ``cache/ml/t007_{key}_{sealed|unsealed}_{ハッシュ}.pkl``（第 10 ラウンドまでは ``output/score_*.pkl``）。

    Examples:
        >>> score_path("main").name.startswith("t007_main_")  # doctest: +SKIP
        True
    """
    name = f"t007_{key}_{seal or seal_tag()}_{ml.code_hash()}.pkl"
    return config.CACHE_DIR / "ml" / name


def main() -> None:
    """学習スコアを作って評価し、記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_signals()
    extra = extra_signals()
    X_all = design_matrix({**base, **extra})
    print(f"design matrix: {X_all.shape}")
    y12, y3 = target(12), target(3)
    runs = {
        "main": (X_all, y12, 12),
        "base_feats": (X_all[list(base)], y12, 12),
        "h3": (X_all, y3, 3),
    }
    scores = {}
    for key, (X, y, h) in runs.items():
        cache = score_path(key)
        if cache.exists():
            scores[key] = pd.read_pickle(cache)
            continue
        print(f"--- {key}")
        scores[key], imp = walkforward_score(X, y, h)
        cache.parent.mkdir(parents=True, exist_ok=True)
        scores[key].to_pickle(cache)
        if key == "main":
            imp.to_csv(OUT / f"importance_main_{seal_tag()}.csv")
            top = imp.mean().sort_values(ascending=False).head(25)
            (OUT / "importance_main.json").write_text(
                json.dumps(top.round(4).to_dict(), indent=1)
            )
            print("top features (main, mean gain share):")
            print(top.round(3).to_string())
    weights = {
        key: hysteresis_portfolio(sc, enter=0.9, exit=0.7, rebalance="drift")
        for key, sc in scores.items()
    }
    weights["full20"] = hysteresis_portfolio(
        scores["main"], enter=0.8, exit=0.8, rebalance="full"
    )
    evals = evaluate_many(weights)
    cols = [
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_pretax_excess",
        "dev_cost_drag",
        "dev_tax_drag",
        "dev_turnover",
        "dev_impact",
        "dev_te",
        "dev_ir_at",
        "dev_n_hold",
        "dev_at_excess_2009_13",
        "dev_at_excess_2014_17",
        "dev_at_excess_2018_21",
    ]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals)[cols].round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
