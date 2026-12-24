"""t040: 負け銘柄（3 か月先リターンが下位 20%）を当てるモデルで、予測の上位 20% を新規の買いから外す。

ロングオンリーでは「悪い銘柄を買わない」ことでしか売り側の情報を使えない（t003 の教訓: IC の多くは売り側）。
t014 のスコアは平均的な順位を当てるが、負け銘柄の左の裾を別に当てれば、上位の中の地雷を避けられるかもしれない。

- 負け銘柄のモデル: 目的変数「3 か月先リターンのユニバース内パーセンタイルが 0.2 以下なら 1」。特徴量・学習の
  手順は t014 と同じ（リッジ + LightGBM 回帰の等ウェイト合成、毎年末に学び直す）。
- 拒否: 毎月、負け銘柄の予測が上位 20% の銘柄のスコアを 0.85 以下に抑える（買いの基準 0.90 に届かない）。
  保有中の銘柄は売りの基準 0.70 を割るまで持つ（売りは急がない。t034 の教訓）。
- 族 (a): 拒否はスコアの変換なので、ほかの 9 スコアにも同じ拒否を当てて確かめる。

仕様・採用の条件・診断は README と ``README.md`` §12.3（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t040_loser_veto.run``
（学習に 5〜10 分）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import model_scores, run_family_a, veto
from auto_research.common.taxbuild import tax_build
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t040"
NAME = "loser_veto"
SUMMARY = (
    "3 か月先リターンが下位 20% になるかを t014 と同じ手順で学び、その予測が上位 20% の銘柄は"
    "新規に買わない（スコアを 0.85 以下に抑える。保有中なら 0.70 を割るまで持つ）"
)
OUT = Path(__file__).resolve().parent / "output"


def xy() -> tuple[pd.DataFrame, pd.Series]:
    """特徴量（t014 の 195 本）と目的変数（3 か月先のパーセンタイルが 0.2 以下なら 1）。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 特徴量の行列と目的変数。
    """
    X = design_matrix({**load_signals(), **extra_signals()})
    return X, (target(3) <= 0.2).astype(float)


def main() -> None:
    """負け銘柄のモデルを学び、10 スコアに拒否を当てて組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    loser = model_scores("loser_q20", xy)["main"]
    OUT.mkdir(parents=True, exist_ok=True)
    loser.to_pickle(OUT / "loser_score.pkl")
    forbid_training()
    builders = {
        "main": lambda s: tax_build(veto(s, loser, 0.2)),
        "diag_q10": lambda s: tax_build(veto(s, loser, 0.1)),
        "diag_q30": lambda s: tax_build(veto(s, loser, 0.3)),
    }
    run_family_a(
        TRIAL, NAME, SUMMARY, builders, OUT, score_fn=lambda s: veto(s, loser, 0.2)
    )


if __name__ == "__main__":
    main()
