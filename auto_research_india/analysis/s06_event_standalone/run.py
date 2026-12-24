"""s06: インド固有のイベントのシグナルを、それぞれ単独のロングオンリーとして評価する（第 2 ラウンド）。

シグナルは :mod:`auto_research_india.common.sig_events`（``PLAN_round2.md`` の s06 の表 + 探索的 2 本）、
評価は :mod:`auto_research_india.common.standalone` の :func:`scan`。

出力（``output/``）:

- ``standalone.csv``: 1 行 1 シグナルの指標と判定（:data:`auto_research_india.common.standalone.MAIN_COLS` の順）
- ``standalone_monthly.pkl``: シグナルごとの月次系列（git 管理外）
- ``coverage.csv``: 開発期間（スコア月 2009-01〜2021-12）の広さ。フラグは構成銘柄のうちフラグの立った銘柄数、
  ``ev:results_pead`` は値のある銘柄数（60 未満の月は評価で無効）

実行: ``uv run python -m auto_research_india.analysis.s06_event_standalone.run``（他の走査と同時で 15 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research_india.common import sig_events
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 並列数（ほかの走査と同時に走るので 2 にとどめる）
N_JOBS = 2


def coverage(specs: list[sa.Spec]) -> pd.DataFrame:
    """開発期間の各シグナルの広さ（構成銘柄に絞った後）を返す。

    Args:
        specs (list[sa.Spec]): シグナル。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = ``kind``・``months_any``（フラグ銘柄が 1 つ以上 / 有効な銘柄が 60 以上の月数）・
        ``mean_n``（全月の平均銘柄数）・``mean_n_active``（その月だけの平均）・``max_n``・``min_n``。

    Examples:
        >>> cov = coverage(sig_events.specs())  # doctest: +SKIP
        >>> cov.loc["ev:results_pead", "min_n"] >= 0  # doctest: +SKIP
        True
    """
    mem = data.members().loc[config.EVAL_START : config.DEV_END]
    rows: dict[str, dict[str, object]] = {}
    for s in specs:
        p = s.panel.copy()
        p.index = data.to_month_end(p.index)
        p = p.reindex(index=mem.index, columns=mem.columns)
        if s.kind == "flag":
            n = (p.fillna(False).astype(bool) & mem).sum(axis=1)
            active = n > 0
        else:
            n = p.where(mem).notna().sum(axis=1)
            active = n >= sa.MIN_VALID
        rows[s.name] = {
            "kind": s.kind,
            "months_any": int(active.sum()),
            "mean_n": float(n.mean()),
            "mean_n_active": float(n[active].mean()) if active.any() else np.nan,
            "max_n": int(n.max()),
            "min_n": int(n.min()),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """シグナルを作って走査し、``output/`` に書いて主な列を表示する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    specs = sig_events.specs()
    cov = coverage(specs)
    cov.round(2).to_csv(OUT / "coverage.csv")
    table, monthly = sa.scan(specs, n_jobs=N_JOBS)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    with pd.option_context(
        "display.width", 250, "display.max_columns", 60, "display.max_rows", 100
    ):
        print(cov.round(1))
        print(table[cols].round(2).T)
        print(table["verdict"].value_counts())


if __name__ == "__main__":
    main()
