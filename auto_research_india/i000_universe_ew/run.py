"""i000: ユニバース等ウェイト（第 2 ラウンドの比べる相手）。

第 2 ラウンドは、構造のシグナルを「それだけで組んだロングオンリーのポートフォリオ」として評価する
（:mod:`auto_research_india.common.standalone`）。その比べる相手として、ユニバース（MSCI India IMI プロキシ）の
全銘柄を毎月等ウェイトに組み直すポートフォリオを、同じ税後の規約で評価して記録する。

第 2 ラウンドのトライは ``parent = "i000"`` とし、``dev_diff_parent`` 列は「税後の Q5 − ユニバース等ウェイト」
（同じ月どうしの差、Newey–West t、正のサブ期間の数）になる。

実行: ``uv run python -m auto_research_india.i000_universe_ew.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.portfolio import BuildState, run_builder
from auto_research_india.common.record import finish

TRIAL = "i000"
NAME = "universe_ew"
PARENT = "-"
SUMMARY = "ユニバースの全銘柄を毎月等ウェイトに組み直す（第 2 ラウンドの比べる相手。構造のシグナルの単独の強さは、これとの差で測る）"
OUT = Path(__file__).resolve().parent / "output"


def build() -> pd.DataFrame:
    """ユニバース等ウェイトのウェイトを作る。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> w = build()  # doctest: +SKIP
        >>> bool((w.sum(axis=1).round(6) == 1).all())  # doctest: +SKIP
        True
    """

    def decide(s: BuildState) -> pd.Series:
        return pd.Series(1.0, index=s.members)

    return run_builder(decide)


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    finish(TRIAL, NAME, PARENT, SUMMARY, build(), OUT)


if __name__ == "__main__":
    main()
