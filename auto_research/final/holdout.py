"""封印期間（スコア月 2022-01〜2026-06）で最終候補を評価する。

最終候補は封印を解く前に決めた（``README.md`` に記載）。

- ``t009``（推奨）: t002 のスコア × t007 の学習スコア h3 の合成。
- ``t004``: 開発期間で最良（シグナルを開発期間全体で選んだので、選択の偏りがある）。
- ``t002``: 理論だけで決めたスコアの基準。

解釈のための参考として、t007 h3 単独（t009 の構成要素）とユニバース等ウェイトも評価する。

手順:

1. ``AUTO_RESEARCH_UNSEAL=1`` で全期間のデータを読む。
2. 各候補のウェイトを同じコードで作り直す。学習スコアは walk-forward のまま、2021-12〜2025-12 の学習を加える。
3. 開発期間の指標と学習スコアが封印中のものと一致することを確かめる（リークが無いことの確認）。
4. ``results.csv`` の該当行に ``h_*`` 列を書く。全指標・年別の超過・累積の図を ``output/`` に保存する。

実行: ``uv run python -m auto_research.final.holdout``（5 分ほど）
"""

from __future__ import annotations

import os

os.environ["AUTO_RESEARCH_UNSEAL"] = "1"

import warnings
from pathlib import Path

import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import config
from auto_research.common.evaluate import (
    evaluate_many,
    metrics_frame,
    record,
)
from auto_research.common.portfolio import (
    combine,
    cs_pct,
    hysteresis_portfolio,
    run_builder,
)
from auto_research.t001_textbook_mf.run import build_score as score_t002
from auto_research.t004_longonly_themes.run import (
    build_score as score_t004,
)
from auto_research.t007_ml_walkforward import run as t007

OUT = Path(__file__).resolve().parent / "output"
CANDIDATES = {"t009": "main", "t004": "main", "t002": "main"}
KEYS = [
    "at_excess",
    "at_excess_t",
    "pretax_excess",
    "cost_drag",
    "tax_drag",
    "at_excess_hist",
    "at_excess_liq",
    "impact",
    "te",
    "ir_at",
    "turnover",
    "short_ratio",
    "n_hold",
    "maxdd_at",
    "ann_ret_at",
    "bm_ret",
]


def h3_score() -> pd.DataFrame:
    """封印を解いた状態の学習スコア h3 を作る（キャッシュがあれば読む）。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> h3_score().index.max()  # doctest: +SKIP
        Timestamp('2026-06-30 00:00:00')
    """
    path = t007.score_path("h3")
    if path.exists():
        return pd.read_pickle(path)
    X = t007.design_matrix({**load_signals(), **t007.extra_signals()})
    score, _ = t007.walkforward_score(X, t007.target(3), 3)
    score.to_pickle(path)
    return score


def check_no_leak(h3: pd.DataFrame, evals: dict) -> pd.DataFrame:
    """開発期間の学習スコアと指標が封印中のものと一致するかを確かめる。

    Args:
        h3 (pd.DataFrame): 封印を解いた状態の学習スコア h3。
        evals (dict): 名前 → 評価（封印解除後）。

    Returns:
        pd.DataFrame: 候補 × (封印中, 解除後, 差) の開発期間の税後超過。

    Examples:
        >>> check_no_leak(h3, evals)  # doctest: +SKIP
    """
    sealed = pd.read_pickle(t007.score_path("h3", "sealed"))
    dev = h3.loc[: config.DEV_END].reindex_like(sealed)
    diff = float((dev - sealed).abs().max().max())
    print(f"学習スコア h3 の開発期間の差（最大絶対値）: {diff:.2e}")
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    v7 = pd.read_csv(t007.OUT / "variants.csv", index_col=0)
    before = {k: res.loc[k, "dev_at_excess"] for k in CANDIDATES}
    before["t007_h3"] = v7.loc["h3", "dev_at_excess"]
    rows = {
        k: {"sealed": b, "unsealed": round(evals[k].metrics["dev_at_excess"], 4)}
        for k, b in before.items()
    }
    tab = pd.DataFrame(rows).T
    tab["diff"] = tab["unsealed"] - tab["sealed"]
    print(tab.to_string())
    return tab


def yearly_excess(evals: dict) -> pd.DataFrame:
    """暦年ごとの税後超過（月次の合計、%）。

    Args:
        evals (dict): 名前 → 評価。

    Returns:
        pd.DataFrame: 年 × 名前。

    Examples:
        >>> yearly_excess(evals).loc[2022]  # doctest: +SKIP
    """
    ex = pd.DataFrame({k: ev.monthly["at_excess"] for k, ev in evals.items()})
    ex = ex.loc[ex.index >= config.EVAL_START]
    return ex.groupby(ex.index.year).sum() * 100


def plot(evals: dict, path: Path) -> None:
    """税後超過の累積（%、単利）を描き、封印期間に色を付ける。

    Args:
        evals (dict): 名前 → 評価。
        path (Path): 保存先。

    Returns:
        None
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, ev in evals.items():
        x = ev.monthly["at_excess"]
        x = x.loc[x.index >= config.EVAL_START]
        ax.plot(x.index, x.cumsum() * 100, label=k, lw=2.0 if k == "t009" else 1.2)
    ax.axvspan(
        config.HOLDOUT_START,
        config.HOLDOUT_END,
        color="0.9",
        zorder=0,
        label="封印期間",
    )
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_ylabel("税後の BM 超過の累積（%、単利）")
    ax.set_title(
        "最終候補の税後 BM 超過（現行税率、2.5 億ドル想定のインパクトは含まない）"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """最終候補を封印期間で評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    assert config.unsealed()
    OUT.mkdir(parents=True, exist_ok=True)
    s2, s4, h3 = score_t002(), score_t004(), h3_score()
    s9 = combine({"t002": cs_pct(s2), "h3": cs_pct(h3)})
    build = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
    weights = {
        "t009": hysteresis_portfolio(s9, **build),
        "t004": hysteresis_portfolio(s4, **build),
        "t002": hysteresis_portfolio(s2, **build),
        "t007_h3": hysteresis_portfolio(h3, **build),
        "universe_ew": run_builder(lambda s: pd.Series(1.0, index=s.members)),
    }
    evals = evaluate_many(weights)
    leak = check_no_leak(h3, evals)
    leak.to_csv(OUT / "leak_check.csv")
    if (leak["diff"].abs() > 1e-6).any():
        raise RuntimeError(
            "開発期間の指標が封印中と一致しない（リークの疑い）。記録しない。"
        )
    keys = [f"dev_{k}" for k in KEYS] + [f"h_{k}" for k in KEYS]
    table = metrics_frame(evals, keys)
    table.round(4).to_csv(OUT / "holdout.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table[[f"h_{k}" for k in KEYS]].round(2).to_string())
    yearly = yearly_excess(evals).round(2)
    yearly.to_csv(OUT / "yearly_at_excess.csv")
    print(yearly.loc[yearly.index >= 2018].to_string())
    plot(evals, OUT / "cumulative.png")
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    for trial in CANDIDATES:
        r = res.loc[trial]
        record(trial, r["name"], r["parent"], r["summary"], evals[trial])
    print("results.csv の h_* 列を更新:", ", ".join(CANDIDATES))


if __name__ == "__main__":
    main()
