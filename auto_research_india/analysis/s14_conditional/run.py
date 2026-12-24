"""s14: 構造が効く場所（ファンダメンタルズの効き方を、構造で分けた部分集合の間で比べる。第 3 ラウンド）。

計画（[PLAN_round3.md](../../PLAN_round3.md) の s14）。:mod:`auto_research_india.common.conditional` の 6 つの分け方 ×
2 本のファンダメンタルズ（予想改訂 ``rev``・財務規律 ``disc``）で、部分集合の中の（上位 20% − 部分集合の等ウェイト）を
遅い側・速い側で比べる。

「条件付けが効く」の基準（事前）: 差（遅い − 速い）の NW t ≥ 2.0、3 サブ期間のうち 2 つ以上で正、遅い側の t ≥ 2.0。

出力（``output/``）:

- ``conditional.csv``: 分け方 × シグナルごとの遅い側・速い側・差の平均（%/年）と t、サブ期間の差、判定
- ``conditional_monthly.pkl``: 月次の系列（キー ``(split, signal)`` → 列 ``slow``・``fast``・``diff``）
- ``subset_size.csv``: 分け方ごとの、開発期間の各側の平均銘柄数

実行: ``uv run python -m auto_research_india.analysis.s14_conditional.run``
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config
from auto_research_india.common import conditional as cd

OUT = Path(__file__).resolve().parent / "output"


def _stat(x: pd.Series) -> tuple[float, float]:
    """開発期間の平均（%/年）と NW t。"""
    x = x.loc[config.EVAL_START : config.DEV_END].dropna()
    if len(x) < 24:
        return np.nan, np.nan
    return float(x.mean() * 1200), float(newey_west_t(x, config.NW_LAGS))


def evaluate() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """全ての比較を計算する。

    Returns:
        tuple[pd.DataFrame, dict, pd.DataFrame]: (表, 月次系列, 部分集合の大きさ)。
    """
    sp = cd.splits()
    rows, monthly, sizes = [], {}, []
    for split, (slow, fast) in sp.items():
        dev = slice(config.EVAL_START, config.DEV_END)
        sizes.append(
            {
                "split": split,
                "n_slow": float(slow.loc[dev].sum(axis=1).mean()),
                "n_fast": float(fast.loc[dev].sum(axis=1).mean()),
            }
        )
        for sig in cd.FUNDAMENTALS:
            score = cd.fundamental(sig)
            s = cd.within_spread(score, slow)
            f = cd.within_spread(score, fast)
            d = (s - f).where(s.notna() & f.notna())
            monthly[(split, sig)] = pd.DataFrame({"slow": s, "fast": f, "diff": d})
            row: dict[str, object] = {"split": split, "signal": sig}
            for k, x in (("slow", s), ("fast", f), ("diff", d)):
                row[k], row[f"{k}_t"] = _stat(x)
            row["n_months"] = float(
                d.loc[config.EVAL_START : config.DEV_END].notna().sum()
            )
            wins = 0
            for label, (a, b) in config.SUB_PERIODS.items():
                x = d.loc[pd.Timestamp(a) : pd.Timestamp(b)].dropna()
                row[f"diff_{label}"] = float(x.mean() * 1200) if len(x) else np.nan
                wins += int(len(x) >= 24 and x.mean() > 0)
            row["wins"] = float(wins)
            ok = (row["diff_t"] >= 2.0) and wins >= 2 and (row["slow_t"] >= 2.0)
            row["verdict"] = "works" if ok else "no"
            rows.append(row)
    return pd.DataFrame(rows), monthly, pd.DataFrame(sizes)


def main() -> None:
    """比較を計算して ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table, monthly, sizes = evaluate()
    table.to_csv(OUT / "conditional.csv", index=False)
    sizes.to_csv(OUT / "subset_size.csv", index=False)
    with open(OUT / "conditional_monthly.pkl", "wb") as fh:
        pickle.dump(monthly, fh)
    print(sizes.round(1).to_string(index=False))
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
