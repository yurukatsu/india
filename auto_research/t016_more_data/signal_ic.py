"""t016 の補足: 加えたデータを 1 本ずつ見る（開発期間の順位 IC と上位 10% の超過）。

学習に入れる前に、新しいデータがそれぞれ単独でどれくらい効くかを記録する（判断には使わない）。

- ``ic3``: 3 か月先リターンとの順位 IC の平均（スコア月 2009-01〜2021-12、構成銘柄が 20 以上の月）。
- ``ic3_t``: その Newey–West t 値（ラグ 6）。
- ``top10_3m``: スコア上位 10% の 3 か月先リターンの平均 − ユニバース平均（%/年に換算、等ウェイト、税・コスト前）。
- ``months``: IC を計算できた月数。

実行: ``uv run python -m auto_research.t016_more_data.signal_ic``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.analysis.a01_signal_scan.scan import (
    forward_returns,
    full_returns,
    rank_ic,
)
from auto_research.common import config, data, signals
from auto_research.common.portfolio import cs_pct

OUT = Path(__file__).resolve().parent / "output"


def scan(sig: dict[str, pd.DataFrame], fwd: pd.DataFrame) -> pd.DataFrame:
    """シグナルごとの IC と上位 10% の超過。

    Args:
        sig (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄。
        fwd (pd.DataFrame): スコア月 × 銘柄の 3 か月先リターン。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = ``ic3``、``ic3_t``、``top10_3m``、``months``。

    Examples:
        >>> scan({"cgo:cgo_12m": data.alpha("cgo/cgo_12m")}, fwd)  # doctest: +SKIP
    """
    months = data.score_months(config.EVAL_START)
    f = fwd.reindex(index=months)
    f = f.where(data.members().reindex(index=months).fillna(False).astype(bool))
    rows = {}
    for name, panel in sig.items():
        s = panel.reindex(index=months, columns=f.columns)
        ic = rank_ic(s, f).dropna()
        ic = ic.loc[ic.index <= config.DEV_END]
        pct = cs_pct(s)
        top = f.where(pct >= 0.9).mean(axis=1) - f.where(pct.notna()).mean(axis=1)
        top = top.loc[top.index <= config.DEV_END].dropna()
        rows[name] = {
            "ic3": ic.mean() if len(ic) else np.nan,
            "ic3_t": newey_west_t(ic, config.NW_LAGS) if len(ic) > 12 else np.nan,
            "top10_3m": top.mean() * 4 * 100 if len(top) else np.nan,
            "months": len(ic),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """新しいデータの IC 表を保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    fwd = forward_returns(full_returns(), 3)
    sig = {**signals.new_full(), **signals.new_late()}
    table = scan(sig, fwd)
    table["group"] = [k.split(":")[0] for k in table.index]
    table.round(4).to_csv(OUT / "signal_ic.csv")
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(table.sort_values("ic3_t").round(3).to_string())
        print(
            table.groupby("group")[["ic3", "top10_3m"]]
            .agg(["mean", "max", "min"])
            .round(3)
        )


if __name__ == "__main__":
    main()
