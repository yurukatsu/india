"""s08: 企業グループのシグナルの単独の強さ（第 2 ラウンド）。

計画（[PLAN_round2.md](../../PLAN_round2.md) の s08）のシグナルを :mod:`auto_research_india.common.sig_groups` で作り、
:func:`auto_research_india.common.standalone.scan` で 1 本ずつ、それだけで組んだロングオンリーとして評価する。
グループの一覧（リターンを見る前に銘柄名だけで作ったもの）と、月ごとの所属の数も書き出す。

出力（``output/``）:

- ``standalone.csv`` / ``standalone_monthly.pkl``: 評価の表と月次系列
- ``group_members.csv``: グループごとの、所属した銘柄名と期間（リターンは使わない）
- ``group_mapping.md``: 同じものを README 用の Markdown の表に
- ``group_coverage.csv``: 月ごとの、2 社以上のグループの数・所属銘柄の数・各シグナルの有効な銘柄の数

実行: ``uv run python -m auto_research_india.analysis.s08_group_standalone.run``（キャッシュがあれば 1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import config
from auto_research_india.common import sig_groups as sg
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """グループの一覧と所属の数を書き、シグナルを単独で評価して ``output/standalone.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    known = set(sg.universe_names()["name"])
    missing = sorted(n for n in sg.explicit_names() if n not in known)
    if missing:
        print("一覧の銘柄名でユニバースのファイルに無いもの:", missing)
    members = sg.mapping_table()
    members.to_csv(OUT / "group_members.csv", index=False)
    (OUT / "group_mapping.md").write_text(sg.mapping_markdown(members) + "\n")
    cov = sg.coverage()
    cov.to_csv(OUT / "group_coverage.csv")
    print("開発期間の月ごとの数（平均・最小・最大）:")
    dev = cov.loc[config.EVAL_START : config.DEV_END]
    print(dev.agg(["mean", "min", "max"]).round(1).to_string())
    table, monthly = sa.scan(sg.specs(), n_jobs=2)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    print(table[cols].round(2).to_string())


if __name__ == "__main__":
    main()
