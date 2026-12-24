"""t003: 12 か月先まで効き、順位が持続するテーマの合成スコア（組み方は t002 と同じ）。

``analysis/a01_signal_scan`` で、12 か月先の順位 IC が強く 1 年後も順位が残るシグナルは、文献でも確立した
5 つのテーマにまとまった。テーマの中は等ウェイト、テーマ間も等ウェイトで合成する（個々のシグナルの
重みは調整しない）。

| テーマ | シグナル（向き） |
| --- | --- |
| 低リスク | ``vola60``（−）、``beta_1y``（−）、``ivol_3m``（−） |
| 収益性 | ``roe_act``、``gpa_act``、``ocf_ta``、``roic_act`` |
| 資本規律・還元 | ``doe``、``dp_act``、``csi``（−）、``xfin_bs``（−） |
| 投機の少なさ | ``turn_12m``（−）、``max_1m``（−）、``uc_12m``（−）、``lc_12m``（−） |
| トレンド | ``hi52``、``pos_months``、``mom_12_1`` |

組み方: t002 の採用（上位 10% で買い、30% を下回るまで持つ、継続保有はドリフト）。

変種（``output/variants.csv``）: テーマを 1 つずつ抜いた版と、組み方の感度。

実行: ``uv run python -m auto_research.t003_slow_themes.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.features import price_features
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio

TRIAL = "t003"
NAME = "slow_themes"
PARENT = "t002"
SUMMARY = (
    "スコアを 12 か月先まで効く 5 テーマ（低リスク・収益性・資本規律と還元・投機の少なさ・トレンド）の"
    "等ウェイト合成に替える。組み方は t002 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）"
)
OUT = Path(__file__).resolve().parent / "output"

#: テーマ → (シグナル, 向き)。``core:`` は core ファクター、``px:`` は自前の価格特徴量
THEMES: dict[str, list[tuple[str, int]]] = {
    "low_risk": [("core:vola60", -1), ("px:beta_1y", -1), ("px:ivol_3m", -1)],
    "profitability": [
        ("core:roe_act", 1),
        ("core:gpa_act", 1),
        ("core:ocf_ta", 1),
        ("core:roic_act", 1),
    ],
    "discipline": [
        ("core:doe", 1),
        ("core:dp_act", 1),
        ("core:csi", -1),
        ("core:xfin_bs", -1),
    ],
    "low_speculation": [
        ("px:turn_12m", -1),
        ("px:max_1m", -1),
        ("px:uc_12m", -1),
        ("px:lc_12m", -1),
    ],
    "trend": [("px:hi52", 1), ("px:pos_months", 1), ("px:mom_12_1", 1)],
}


def signal(name: str) -> pd.DataFrame:
    """``core:xxx`` / ``px:xxx`` のシグナルを返す。

    Args:
        name (str): シグナル名。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> signal("core:roe_act").shape[0] > 0  # doctest: +SKIP
        True
    """
    group, key = name.split(":")
    if group == "core":
        return data.core(key)
    if group == "px":
        return price_features()[key]
    raise KeyError(name)


def theme_scores(
    themes: dict[str, list[tuple[str, int]]] = THEMES,
) -> dict[str, pd.DataFrame]:
    """テーマごとのスコア（中のシグナルのパーセンタイルの等ウェイト平均）を返す。

    Args:
        themes (dict[str, list[tuple[str, int]]]): テーマ → (シグナル, 向き)。

    Returns:
        dict[str, pd.DataFrame]: テーマ → 月末 × 銘柄（0〜1）。

    Examples:
        >>> sorted(theme_scores())  # doctest: +SKIP
        ['discipline', 'low_risk', 'low_speculation', 'profitability', 'trend']
    """
    out = {}
    for theme, items in themes.items():
        parts = {name: cs_pct(signal(name)) for name, _ in items}
        out[theme] = combine(parts, {name: float(sign) for name, sign in items})
    return out


def build_score(drop: str | None = None) -> pd.DataFrame:
    """テーマの等ウェイト合成スコアを作る。

    Args:
        drop (str | None): 抜くテーマ（感度分析用）。

    Returns:
        pd.DataFrame: 月末 × 銘柄の合成スコア。

    Examples:
        >>> build_score().loc["2015-06-30"].notna().sum() > 200  # doctest: +SKIP
        True
    """
    th = theme_scores()
    return combine({k: v for k, v in th.items() if k != drop})


def main() -> None:
    """合成スコアを t002 の組み方で評価し、テーマを抜いた版と組み方の感度も比べる。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    score = build_score()
    build = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
    weights = {"main": hysteresis_portfolio(score, **build)}
    for theme in THEMES:
        weights[f"drop_{theme}"] = hysteresis_portfolio(
            build_score(drop=theme), **build
        )
    for enter, exit, rb, band in [
        (0.8, 0.8, "full", 0.0),
        (0.9, 0.6, "drift", 0.0),
        (0.9, 0.5, "drift", 0.0),
        (0.8, 0.6, "drift", 0.0),
        (0.9, 0.7, "band", 0.5),
    ]:
        weights[f"build_e{enter}_x{exit}_{rb}"] = hysteresis_portfolio(
            score, enter=enter, exit=exit, rebalance=rb, band=band
        )
    evals = evaluate_many(weights)
    table = metrics_frame(evals)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
