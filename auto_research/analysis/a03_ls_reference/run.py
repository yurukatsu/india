"""a03: t001〜t009 の本命スコアについて、ロング・ショートの参考指標を results.csv に足す。

指標は :func:`auto_research.common.evaluate.ls_reference`（5 分位の最上位 − 最下位、等ウェイト、毎月リバランス、
税・コスト控除前、%/年。翌月リターンとの順位 IC）。ロングオンリーの判断には使わない参考値。
t010 以降は ``finish_trial(score=...)`` で自動的に記録する。

組み方だけを変えたトライ（t002、t006、t008）は親とスコアが同じなので、値も同じになる。

実行: ``uv run python -m auto_research.analysis.a03_ls_reference.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import ls_reference, update_columns
from auto_research.t001_textbook_mf.run import build_score as score_t001
from auto_research.t003_slow_themes.run import build_score as score_t003
from auto_research.t004_longonly_themes.run import build_score as score_t004
from auto_research.t005_walkforward_select.run import build_scores as scores_t005
from auto_research.t007_ml_walkforward.run import score_path
from auto_research.t009_blend_approaches.run import blend_scores

OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """各トライの本命スコアの参考指標を計算して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    s1, s4 = score_t001(), score_t004()
    scores = {
        "t001": s1,
        "t002": s1,
        "t003": score_t003(),
        "t004": s4,
        "t005": scores_t005()["main"][0],
        "t006": s4,
        "t007": pd.read_pickle(score_path("main")),
        "t008": s4,
        "t009": blend_scores()["main"],
    }
    rows = {}
    for trial, sc in scores.items():
        rows[trial] = ls_reference(sc)
        update_columns(trial, rows[trial])
    table = pd.DataFrame(rows).T
    table.round(4).to_csv(OUT / "ls_reference.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
