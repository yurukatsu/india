"""t001: 教科書どおりのマルチファクター（比較の基準）。

バリュー（B/P・E/P）、クオリティ（ROE・GP/A）、モメンタム（12−1）、低ボラ（60 か月ボラの逆）の 4 スタイルを
ユニバース内の順位パーセンタイルにして等ウェイトで合成し、上位 20% を等ウェイトで毎月組み直す。
税を一切考えない「よくある作り方」で、税・コストにどれだけ削られるかを測る。

実行: ``uv run python -m auto_research.t001_textbook_mf.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.evaluate import finish_trial
from auto_research.common.features import price_features
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio

TRIAL = "t001"
NAME = "textbook_mf"
PARENT = "-"
SUMMARY = "教科書どおりの 4 スタイル（B/P・E/P, ROE・GP/A, 12-1 モメンタム, 低ボラ）等ウェイト合成の上位 20% を等ウェイトで毎月組み直す（基準）"
OUT = Path(__file__).resolve().parent / "output"


def build_score() -> pd.DataFrame:
    """4 スタイルの等ウェイト合成スコアを作る。

    各スタイルの中の指標はパーセンタイルの平均、スタイル間も等ウェイト。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の合成スコア（0〜1、高いほど良い）。

    Examples:
        >>> build_score().loc["2015-06-30"].dropna().between(0, 1).all()  # doctest: +SKIP
        True
    """
    px = price_features()
    value = combine(
        {"bp": cs_pct(data.core("bp_act")), "ep": cs_pct(data.core("ep_act"))}
    )
    quality = combine(
        {"roe": cs_pct(data.core("roe_act")), "gpa": cs_pct(data.core("gpa_act"))}
    )
    momentum = cs_pct(px["mom_12_1"])
    low_vol = 1.0 - cs_pct(data.core("vola60"))
    return combine(
        {"value": value, "quality": quality, "momentum": momentum, "low_vol": low_vol}
    )


def main() -> None:
    """スコアを作り、上位 20% の等ウェイトで評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    score = build_score()
    weights = hysteresis_portfolio(score, enter=0.8, exit=0.8)
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights, OUT)


if __name__ == "__main__":
    main()
