"""auto_research_india の最終候補（i003 の本命）を封印期間で評価する（封印期間を見るのは 3 回目）。

候補は封印を解く前に、開発期間の結果だけで決めた（``final/README.md`` の事前の宣言）。比較の相手は既に見た t014 と
ユニバース等ウェイト。全期間で作り直し、開発期間の税後超過が封印中の値と一致することを確かめてから記録する。

実行: ``uv run python -m auto_research_india.final.holdout``（t014 の学習の作り直しで 10 分ほど）。封印を解くのは、
このように直接実行したときだけ（import しただけでは解かない。実行の後に、doctest などで import しても封印期間の
データを読まないよう直した。計算は同じ）。
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config
from auto_research.common.evaluate import (
    compare_monthly,
    evaluate_many,
    ls_reference,
    metrics_frame,
    record,
)
from auto_research.common.portfolio import (
    hysteresis_portfolio,
    run_builder,
)
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common.record import RESULTS_CSV, trial_monthly
from auto_research_india.common.structure import ownership_signals
from auto_research_india.i003_psu_substitute.run import (
    substitute_portfolio,
)

OUT = Path(__file__).resolve().parent / "output"
#: 封印中に記録した開発期間の税後超過（一致の確認に使う）
SEALED_DEV = {"t014": 7.7423, "i003": 8.6185}


def diff_stats(
    a: pd.Series, b: pd.Series, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    """同じ月どうしの差 ``a − b`` の平均（%/年）と NW t。

    Args:
        a (pd.Series): 月次の税後超過。
        b (pd.Series): 比べる相手の月次の税後超過。
        start (pd.Timestamp): 最初のスコア月。
        end (pd.Timestamp): 最後のスコア月。

    Returns:
        dict[str, float]: ``diff``・``diff_t``。

    Examples:
        >>> diff_stats(a, b, config.HOLDOUT_START, config.HOLDOUT_END)  # doctest: +SKIP
    """
    d = (a - b).loc[start:end].dropna()
    return {
        "diff": float(d.mean() * 1200),
        "diff_t": float(newey_west_t(d, config.NW_LAGS)),
    }


def main() -> None:
    """i003 を封印期間で評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    assert config.unsealed()
    # auto_research の封印期間の評価の部品。import すると封印が解ける（その副作用があるので、ここで読む）
    from auto_research.final.holdout import KEYS, yearly_excess

    OUT.mkdir(parents=True, exist_ok=True)
    base = t014_scores()["main"]
    psu = (ownership_signals()["own:psu"] == 1).reindex_like(base).fillna(False)
    w_i003, log = substitute_portfolio(base, psu)
    weights = {
        "t014": hysteresis_portfolio(base, enter=0.9, exit=0.7, rebalance="drift"),
        "i003": w_i003,
        "universe_ew": run_builder(lambda s: pd.Series(1.0, index=s.members)),
    }
    evals = evaluate_many(weights)
    gap = {k: evals[k].metrics["dev_at_excess"] - v for k, v in SEALED_DEV.items()}
    print(f"開発期間の税後超過の差（解除後 − 封印中）: {gap}")
    if any(abs(v) > 1e-3 for v in gap.values()):
        raise RuntimeError("開発期間が封印中と一致しない（リークの疑い）。記録しない。")
    keys = [f"dev_{k}" for k in KEYS] + [f"h_{k}" for k in KEYS]
    table = metrics_frame(evals, keys)
    table.round(4).to_csv(OUT / "holdout.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table[[f"h_{k}" for k in KEYS]].round(2).to_string())
    yearly = yearly_excess(evals).round(2)
    yearly.to_csv(OUT / "yearly_at_excess.csv")
    print(yearly.to_string())
    a, b = evals["i003"].monthly["at_excess"], evals["t014"].monthly["at_excess"]
    stats = {
        "dev": diff_stats(a, b, config.EVAL_START, config.DEV_END),
        "holdout": diff_stats(a, b, config.HOLDOUT_START, config.HOLDOUT_END),
    }
    pd.DataFrame(stats).T.round(4).to_csv(OUT / "diff_vs_t014.csv")
    print(pd.DataFrame(stats).T.round(2).to_string())
    log.to_csv(OUT / "substitutions_full.csv", index=False)
    h = log[log["month"] >= config.HOLDOUT_START]
    print(f"封印期間の置き換え {len(h)} 回（rbics {int((h['how'] == 'rbics').sum())}）")
    ev = evals["i003"]
    ev.metrics.update(ls_reference(base))
    ev.metrics.update(compare_monthly(ev.monthly, trial_monthly("t014")))
    res = pd.read_csv(RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    r = res.loc["i003"]
    record("i003", r["name"], r["parent"], r["summary"], ev)
    print("results.csv の i003 に h_* 列を記録")


if __name__ == "__main__":
    # 封印を解くのは、このファイルを直接実行したときだけ（import しただけでは解かない）
    os.environ["AUTO_RESEARCH_UNSEAL"] = "1"
    main()
