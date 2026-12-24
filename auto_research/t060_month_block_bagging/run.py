"""t060: LightGBM を、6 か月の塊を復元抽出した 30 個のモデルの平均にする（リッジは t014 のまま）。

:func:`auto_research.common.ensemble.ensemble_predictions` で、乱数種ごとの予測を残して学ぶ。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t060_month_block_bagging.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ensemble, ml
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import _file_tag, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target
from auto_research.t014_linear_tree_blend.run import scores as t014_scores

TRIAL = "t060"
NAME = "month_block_bagging"
SUMMARY = (
    "LightGBM を、学習期間の 6 か月の塊を復元抽出した 30 モデルの平均に替えて、"
    "t014 のリッジと合成する"
)
OUT = Path(__file__).resolve().parent / "output"
SEEDS = tuple(range(30))


def predictions(kind: str) -> pd.DataFrame:
    """乱数種ごとの予測（キャッシュがあれば読む）。

    Args:
        kind (str): ``"block"``（月の塊の復元抽出）か ``"row"``（乱数種だけを変える）。

    Returns:
        pd.DataFrame: (月, 銘柄) × 乱数種の予測。

    Examples:
        >>> predictions("block").shape[1]  # doctest: +SKIP
        30
    """

    def build() -> pd.DataFrame:
        X = design_matrix({**load_signals(), **extra_signals()})
        return ensemble.ensemble_predictions(X, target(3), 3, kind, SEEDS)

    tag = _file_tag(Path(ensemble.__file__))
    return ml.cached(f"ens_{kind}{len(SEEDS)}_{tag}", build)


def scores() -> dict[str, pd.DataFrame]:
    """本命と診断のスコア。

    Returns:
        dict[str, pd.DataFrame]: ``main``（リッジ × 塊のバギング）、``lgbm``（塊のバギング単独）、``seed30``
        （リッジ × 乱数種 30）、``lgbm_seed30``（乱数種 30 単独）、``ridge``。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['lgbm', 'lgbm_seed30', 'main', 'ridge', 'seed30']
    """
    ridge = t014_scores()["ridge"]
    bag = ensemble.mean_percentile(predictions("block"))
    row = ensemble.mean_percentile(predictions("row"))
    r = cs_pct(ridge)
    return {
        "main": combine({"ridge": r, "lgbm": cs_pct(bag)}),
        "lgbm": bag,
        "seed30": combine({"ridge": r, "lgbm": cs_pct(row)}),
        "lgbm_seed30": row,
        "ridge": ridge,
    }


def main() -> None:
    """学び、族 (b) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    sc = scores()
    diags = {k: sc[k] for k in ("seed30", "lgbm", "lgbm_seed30")}
    run_family_b(TRIAL, NAME, SUMMARY, sc, OUT, diags=diags)


if __name__ == "__main__":
    main()
