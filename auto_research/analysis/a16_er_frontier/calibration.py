"""a16 の追加: 最適化に入れた期待リターンの数字が、実際のリターンと同じ大きさだったかを確かめる。

t063〜t066 の判定の後に足した診断で、採否には使わない。期待リターンは毎月、その時点までのデータだけで作ったもの
（:func:`round11.er_coefs`）。先のリターン（断面の平均を引いた、年率）を期待リターンにまとめて回帰し、傾きが 1 なら
大きさが合っている。0.5 なら、実際の差は予測の半分しか出ていない。

実行: ``uv run python -m auto_research.analysis.a16_er_frontier.calibration``（1 分ほど）
"""

from __future__ import annotations

import warnings

import pandas as pd

from auto_research.analysis.a15_expected_return.run import calibrate
from auto_research.common import data
from auto_research.common.features import size_bucket
from auto_research.common.round5 import forbid_training, load_scores
from auto_research.common.round10 import psu_flag
from auto_research.common.round11 import er_coefs, expected_return, z_panel

from .run import OUT

#: 確かめ始めるスコア月
STARTS: dict[str, str] = {"2009-01 から": "2009-01-31", "2014-01 から": "2014-01-31"}
#: 先の月数
HORIZONS: dict[str, tuple[int, ...]] = {
    "1 か月先": (1,),
    "1〜12 か月先": tuple(range(1, 13)),
}


def er_panel(score: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
    """毎月の期待リターン（年率、小数）を、月末 × 銘柄の表にする。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        **kwargs (object): :func:`round11.er_coefs` に渡す設定。

    Returns:
        pd.DataFrame: 月末 × 銘柄（スコアの無い銘柄は欠損）。

    Examples:
        >>> er_panel(score).loc["2021-12-31"].std()  # doctest: +SKIP
    """
    coef = er_coefs(score, **kwargs)  # type: ignore[arg-type]
    z = z_panel(score)
    small = data.mask_universe(size_bucket()) == 3
    psu = psu_flag()
    rows = {}
    for t in coef.index.intersection(z.index):
        x = z.loc[t].dropna()
        rows[t] = expected_return(x, small.loc[t], psu.loc[t], coef.loc[t])
    return pd.DataFrame(rows).T.reindex(columns=z.columns)


def main() -> None:
    """作り方 × 銘柄の範囲 × 先の月数 × 始まりで、傾きを表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    score = load_scores()["t014"]
    size = data.mask_universe(size_bucket())
    full = er_panel(score)
    size = size.reindex(index=full.index, columns=full.columns)
    mus = {
        "本命の式|全銘柄": full,
        "本命の式|大型・中型だけ": full.where(size <= 2),
        "本命の式|小型だけ": full.where(size == 3),
        "国有企業の項なし|全銘柄": er_panel(score, psu=False),
        "規模別に分けない|全銘柄": er_panel(score, by_size=False),
        "事前値 36 か月|全銘柄": er_panel(score, prior_months=36.0),
    }
    rows = {}
    for name, mu in mus.items():
        for h, ks in HORIZONS.items():
            for s, start in STARTS.items():
                # 大型・中型は 1 か月に 60〜100 銘柄ほどしか無いので、要る銘柄数を下げる
                rows[(*name.split("|"), h, s)] = calibrate(
                    mu, ks, pd.Timestamp(start), min_n=40
                )
    out = pd.DataFrame(rows).T
    out.index.names = ["formula", "names", "horizon", "start"]
    out.to_csv(OUT / "er_calibration.csv", float_format="%.4f")
    print(out.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
