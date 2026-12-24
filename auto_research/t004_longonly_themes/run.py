"""t004: ロングオンリーの税後で効いたテーマの合成（組み方は t002 と同じ）。

t003 は 12 か月先の IC でテーマを選んだが、低リスク・投機の少なさは IC の大半が「避けるべき下位」から
来ていて、上位を組むと MSCI India に勝てなかった。``analysis/a02_longonly_scan`` でシグナルを単独で
上位を組んで税後で測り直し、上位に来たものをテーマにまとめた。

| テーマ | シグナル | a02 の単独の税後超過（%/年） |
| --- | --- | --- |
| 効率性 | ``ta_to``（総資産回転率）、``sga_ta``（SG&A / 総資産）、``rec_to``（売掛金回転率） | 8.5 / 9.2 / 5.2 |
| 収益性 | ``gpa_act``、``roe_act``、``prof`` | 5.4 / 5.2 / 5.7 |
| 予想改訂 | ``rev3r``、``rev1r``（アナリストの予想改訂） | 8.8 / 5.6 |
| トレンド | ``mom_vs``（ボラで割った 12−1）、``mom12``、``pos_months`` | 4.6 / 4.2 / 3.8 |

テーマの中も間も等ウェイト。開発期間の単独成績で選んだので、開発期間の数字は選択の分だけ良く出る
（t005 で walk-forward の選び方と比べて偏りを測る）。

実行: ``uv run python -m auto_research.t004_longonly_themes.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t003_slow_themes.run import signal

TRIAL = "t004"
NAME = "longonly_themes"
PARENT = "t003"
SUMMARY = (
    "テーマの選び方を IC からロングオンリー単独の税後超過（a02）に替え、効率性（資産回転・SG&A 比率・売掛金回転）・"
    "収益性・予想改訂・トレンドの 4 テーマ等ウェイト合成にした。組み方は t002 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"

THEMES: dict[str, list[tuple[str, int]]] = {
    "efficiency": [("core:ta_to", 1), ("core:sga_ta", 1), ("core:rec_to", 1)],
    "profitability": [("core:gpa_act", 1), ("core:roe_act", 1), ("core:prof", 1)],
    "revision": [("core:rev3r", 1), ("core:rev1r", 1)],
    "trend": [("px:mom_vs", 1), ("core:mom12", 1), ("px:pos_months", 1)],
}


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
        ['efficiency', 'profitability', 'revision', 'trend']
    """
    out = {}
    for theme, items in themes.items():
        parts = {name: cs_pct(signal(name)) for name, _ in items}
        out[theme] = combine(parts, {name: float(sign) for name, sign in items})
    return out


def build_score(
    drop: str | None = None, weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """テーマの合成スコアを作る。

    Args:
        drop (str | None): 抜くテーマ。
        weights (dict[str, float] | None): テーマの重み（既定は等ウェイト）。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> build_score().loc["2015-06-30"].notna().sum() > 200  # doctest: +SKIP
        True
    """
    th = {k: v for k, v in theme_scores().items() if k != drop}
    return combine(th, weights)


def main() -> None:
    """合成スコアを評価し、テーマを抜いた版と組み方の感度を比べる。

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
        (0.8, 0.6, "drift", 0.0),
        (0.9, 0.7, "band", 0.5),
        (0.95, 0.7, "drift", 0.0),
    ]:
        weights[f"build_e{enter}_x{exit}_{rb}"] = hysteresis_portfolio(
            score, enter=enter, exit=exit, rebalance=rb, band=band
        )
    evals = evaluate_many(weights)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals).round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
