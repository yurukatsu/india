"""t045: 学習で最近の月を重く見る（半減期 60 か月の重み）。

t014 は 2004 年からの学習データをすべて等しく使う。市場が変わる（非定常）なら、最近の月を重く見た方が
よい（Capponi ほか 2025、Nagel の短い窓の議論）。特徴量・目的変数・学び直しの時期は t014 と同じで、学習の
各行に ``0.5^(経過月 / 60)`` の重みを付ける（リッジも LightGBM も。
:func:`auto_research.common.round8.walkforward_custom`）。

仕様・採用の条件・診断は README と ``README.md`` §13.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t045_recency_weight.run``
（学習に 10〜20 分）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml, round8
from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round5 import load_scores, paired
from auto_research.common.round7 import _file_tag, run_family_b
from auto_research.common.taxbuild import tax_build
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t045"
NAME = "recency_weight"
SUMMARY = "t014 と同じ特徴量・目的変数で、学習の各行に半減期 60 か月の重み（最近を重く）を付けて学び直す"
OUT = Path(__file__).resolve().parent / "output"
_STATE: dict[str, object] = {}


def xy() -> tuple[pd.DataFrame, pd.Series]:
    """特徴量（t014 の 195 本）と目的変数（3 か月先のパーセンタイル）。一度だけ作る。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 特徴量の行列と目的変数。
    """
    if not _STATE:
        _STATE["X"] = design_matrix({**load_signals(), **extra_signals()})
        _STATE["y"] = target(3)
    return _STATE["X"], _STATE["y"]  # type: ignore[return-value]


def scores(half_life: float) -> dict[str, pd.DataFrame]:
    """半減期 ``half_life`` の重みで学んだリッジ・LightGBM と、その合成。

    Args:
        half_life (float): 半減期（月）。

    Returns:
        dict[str, pd.DataFrame]: ``main``・``ridge``・``lgbm``。
    """
    tag = f"recency{int(half_life)}_{_file_tag(Path(round8.__file__))}"
    sw = round8.recency_weight(half_life)
    ridge = ml.cached(
        f"ridge_{tag}",
        lambda: round8.walkforward_custom(*xy(), 3, "ridge", sample_weight=sw),
    )
    lgbm = ml.cached(
        f"lgbm_{tag}",
        lambda: round8.walkforward_custom(*xy(), 3, "lgbm", sample_weight=sw),
    )
    main = combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})
    return {"main": main, "ridge": ridge, "lgbm": lgbm}


def diagnostic(half_life: float) -> pd.Series:
    """診断の半減期で学んだ合成を t014 の組み方で組み、t014 との差を返す。

    Args:
        half_life (float): 半減期（月）。

    Returns:
        pd.Series: :func:`round5.paired` の指標と税後超過。
    """
    sc = scores(half_life)["main"]
    base = load_scores()["t014"]
    ws = {"base": tax_build(base)[0], "diag": tax_build(sc)[0]}
    ev = evaluate_many(ws, n_jobs=2)
    out = paired(ev["diag"], ev["base"], ws["diag"], ws["base"])
    out["new_rs"] = ev["diag"].metrics["dev_at_excess_rs"]
    return pd.Series(out, name=f"diag_hl{int(half_life)}")


def main() -> None:
    """学び、族 (b) で判定して記録し、診断（半減期 24 か月）を書き出す。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    run_family_b(TRIAL, NAME, SUMMARY, scores(60.0), OUT)
    d = diagnostic(24.0)
    d.to_frame().T.to_csv(OUT / "diag_half_life.csv", float_format="%.4f")
    print(d.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
