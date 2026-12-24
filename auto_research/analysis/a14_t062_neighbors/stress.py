"""a14 の耐久テスト: t062 の t032 への差は、数える期間と運用額の仮定を変えても残るか。

t062 が採用された後に決めた確認で、採否には使わない。比べる相手は 2 つ。

- ``t032``: t062 の親。TE は t062 より高い（9.5 と 6.2）。
- ``diluted``: 資本の 2/3 を t032 に、1/3 を BM（MSCI India）に置いた版。TE が t062 とほぼ同じ（6.6）。

比べる値は「税後超過（切り捨てた台帳）− インパクト」（%/年）。条件は次の組み合わせ。

- **期間**: 全期間 / 2009 年 3 月から / 2012 年から / 差の大きい 3 か月か 6 か月を除く。
- **運用額**: 2.5 億ドルで一定 / ユニバースの売買代金の中央値に比例（開発期間の平均か 2021 年に
  2.5 億ドルになるように合わせる）。インパクトは、その月の運用額で計算し直す。

``--panel`` を付けると、9 スコアの差の系列どうしの相関（「9 スコアで 8 勝」が独立な何回分に当たるか）と、
最適化の袖を資本の 3 分の 1（8,300 万ドル）で解き直した版も計算する（3〜5 分）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m
auto_research.analysis.a14_t062_neighbors.stress --panel``
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.analysis.a14_t062_neighbors.run import (
    evaluate_unchecked,
    index_weights,
)
from auto_research.common import config, data
from auto_research.common.evaluate import drifted_weights, impact_series, liquidity
from auto_research.common.round5 import PANEL, forbid_training, load_scores
from auto_research.common.round10 import (
    ImpactSpec,
    build_many,
    impact_build,
    net_monthly,
)
from auto_research.common.taxbuild import combine_sleeves, sleeve_build

OUT = Path(__file__).resolve().parent / "output"
AUM = 250e6


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの保存済みのウェイトを読む。

    Args:
        trial (str): トライの番号（``"t062"`` など）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> saved_weights("t062").sum(axis=1).round(6).unique()  # doctest: +SKIP
        array([1.])
    """
    return pd.read_pickle(min(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl")))


def median_adv_usd() -> pd.Series:
    """ユニバースの銘柄の売買代金（ADV、USD）の、月ごとの中央値を返す。

    Returns:
        pd.Series: 月末 → 中央値（USD）。

    Examples:
        >>> median_adv_usd().loc["2021"].mean() > 0  # doctest: +SKIP
        True
    """
    adv = liquidity()["adv"]
    usd = adv.div(data.fx().reindex(adv.index, method="ffill"), axis=0)
    mem = data.members().reindex(index=usd.index, columns=usd.columns)
    return usd.where(mem.fillna(False).astype(bool)).median(axis=1)


def impact_at(weights: pd.DataFrame, aum: pd.Series) -> pd.Series:
    """月ごとに違う運用額で、インパクト（純資産比）を計算し直す。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後のウェイト。
        aum (pd.Series): スコア月 → 運用額（USD）。

    Returns:
        pd.Series: スコア月 → インパクト。

    Examples:
        >>> impact_at(w, pd.Series(250e6, index=w.index)).mean() * 1200  # doctest: +SKIP
    """
    pre = drifted_weights(weights, data.returns())
    rows = {
        t: float(impact_series(weights.loc[[t]], pre.loc[[t]], a)["impact"].iloc[0])
        for t, a in aum.reindex(weights.index).items()
    }
    return pd.Series(rows)


def summarize(diff: pd.Series) -> dict[str, float]:
    """差の月次系列を、数える期間を変えて要約する。

    Args:
        diff (pd.Series): スコア月 → 差（月次）。

    Returns:
        dict[str, float]: 期間ごとの平均（%/年）と Newey–West t、3 期間のうち正の数。

    Examples:
        >>> i = pd.date_range("2009-01-31", "2021-12-31", freq=pd.offsets.MonthEnd())
        >>> d = pd.Series(0.001, index=i) + 0.0001 * np.sin(np.arange(len(i)))
        >>> round(summarize(d)["all"], 1), summarize(d)["wins"]
        (1.2, 3)
    """
    d = diff.loc[config.EVAL_START : config.DEV_END].dropna()
    ranked = d.sort_values(ascending=False).index
    cuts = {
        "all": d,
        "from_2009_03": d.loc["2009-03-01":],
        "from_2012": d.loc["2012-01-01":],
        "drop_best3": d.drop(ranked[:3]),
        "drop_best6": d.drop(ranked[:6]),
    }
    out: dict[str, float] = {}
    for k, x in cuts.items():
        out[k] = float(x.mean() * 1200)
        out[f"{k}_t"] = float(newey_west_t(x, config.NW_LAGS))
    out["wins"] = sum(
        int(d.loc[a:b].mean() > 0) for a, b in config.SUB_PERIODS.values()
    )
    out["cum_points"] = float(d.sum() * 100)
    out["cum_points_2009_01_02"] = float(d.loc[:"2009-02-28"].sum() * 100)
    return out


def period_table() -> pd.DataFrame:
    """期間と運用額の仮定を変えた、t062 と 2 つの相手の差の表を作る。

    Returns:
        pd.DataFrame: 行 = 運用額の仮定 × 相手、列 = :func:`summarize`。

    Examples:
        >>> period_table().loc[("constant", "diluted"), "all"]  # doctest: +SKIP
        2.26
    """
    ws = {"t032": saved_weights("t032"), "t062": saved_weights("t062")}
    ws["diluted"] = combine_sleeves([ws["t032"], ws["t032"], index_weights()])
    ev = evaluate_unchecked(ws)
    med = median_adv_usd()
    dev = med.loc[config.EVAL_START : config.DEV_END]
    aums = {
        "constant": pd.Series(AUM, index=med.index),
        "adv_dev_average": AUM * med / dev.mean(),
        "adv_2021": AUM * med / med.loc["2021"].mean(),
    }
    rows = {}
    for label, aum in aums.items():
        net = {
            k: ev[k].monthly["at_excess_rs"] - impact_at(w, aum) for k, w in ws.items()
        }
        for base in ("t032", "diluted"):
            rows[(label, base)] = summarize(net["t062"] - net[base])
    gross = {k: e.monthly["at_excess_rs"] for k, e in ev.items()}
    saving = {k: e.monthly["impact"] for k, e in ev.items()}
    for base in ("t032", "diluted"):
        rows[("before_impact", base)] = summarize(gross["t062"] - gross[base])
        rows[("impact_saving", base)] = summarize(saving[base] - saving["t062"])
    return pd.DataFrame(rows).T


def panel_checks() -> pd.DataFrame:
    """9 スコアの差の系列（t062 の組み方 − t032 の組み方）と、最適化を 1/3 の資本で解いた版を作る。

    Returns:
        pd.DataFrame: スコア月 × 版（``t014``、9 スコア、``opt_third``）の控除後の差（月次）。

    Examples:
        >>> panel_checks().corr().shape  # doctest: +SKIP
        (11, 11)
    """
    scores = load_scores()
    coffee = saved_weights("t059")
    tasks = {}
    for k in ("t014", *PANEL):
        tasks[f"{k}|S"] = ((lambda s: sleeve_build(s, 3)), scores[k])
        tasks[f"{k}|O"] = (impact_build, scores[k])
    third = ImpactSpec(aum=AUM / 3)
    tasks["third|O"] = ((lambda s: impact_build(s, third)), scores["t014"])
    p = {k: w for k, (w, _) in build_many(tasks).items()}
    ws = {}
    for k in ("t014", *PANEL):
        ws[f"{k}|base"] = p[f"{k}|S"]
        ws[f"{k}|new"] = combine_sleeves([p[f"{k}|S"], p[f"{k}|O"], coffee])
    ws["opt_third|new"] = combine_sleeves([p["t014|S"], p["third|O"], coffee])
    net = {
        k: net_monthly(e)["at_excess_net"] for k, e in evaluate_unchecked(ws).items()
    }
    diffs = {k: net[f"{k}|new"] - net[f"{k}|base"] for k in ("t014", *PANEL)}
    diffs["opt_third"] = net["opt_third|new"] - net["t014|base"]
    return pd.DataFrame(diffs).loc[config.EVAL_START : config.DEV_END]


def effective_tests(diffs: pd.DataFrame) -> tuple[float, float]:
    """差の系列どうしの相関の平均と、独立な試行の数（固有値の参加比）を返す。

    Args:
        diffs (pd.DataFrame): 月 × スコアの差。

    Returns:
        tuple[float, float]: (相関の平均, 参加比)。参加比は、相関が 0 なら列の数、1 なら 1。

    Examples:
        >>> x = pd.DataFrame({"a": [1.0, 2.0, 0.0], "b": [2.0, 4.0, 0.0]})
        >>> tuple(round(v, 6) for v in effective_tests(x))
        (1.0, 1.0)
    """
    c = diffs.corr().to_numpy()
    e = np.linalg.eigvalsh(c)
    off = c[np.triu_indices(len(c), 1)]
    return float(off.mean()), float(e.sum() ** 2 / (e**2).sum())


def main() -> None:
    """期間と運用額の仮定を変えた表を書き、``--panel`` ならスコアどうしの重なりも調べる。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    table = period_table()
    table.to_csv(OUT / "stress.csv", float_format="%.4f")
    print(table.round(2).T.to_string(), flush=True)
    if not args.panel:
        return
    diffs = panel_checks()
    diffs.to_csv(OUT / "panel_monthly_diffs.csv", float_format="%.8f")
    mean_corr, eff = effective_tests(diffs.drop(columns="opt_third"))
    print(pd.DataFrame({k: summarize(diffs[k]) for k in diffs}).T.round(2).to_string())
    print(f"差の系列どうしの相関の平均 {mean_corr:.2f}、独立な試行の数 {eff:.1f}")


if __name__ == "__main__":
    main()
