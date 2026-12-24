"""s07: 個人投資家・市場の仕組み・税のシグナルを、単独のロングオンリーのポートフォリオとして評価する（第 2 ラウンド）。

シグナルの定義は :mod:`auto_research_india.common.sig_retail`、評価と判定の規約は
:mod:`auto_research_india.common.standalone` と [PLAN_round2.md](../../PLAN_round2.md)（結果を見る前に書いた）。

出力（``output/``）:

- ``standalone.csv``: 1 行 1 シグナルの指標と判定（:func:`~auto_research_india.common.standalone.save_scan`）
- ``standalone_monthly.pkl``: シグナルごとの月次系列（git 管理外）
- ``ties.csv``: 同順位の確認（フラグにするかの根拠。リターンは見ない、:func:`~auto_research_india.common.sig_retail.tie_report`）
- ``table.md``: README の結果の表（``standalone.csv`` から作るので、数字は CSV と一致する）
- ``corr.csv``: 順位のシグナルどうしの、向きをそろえた横断面の順位相関の開発期間の平均（重なりの確認）

実行: ``uv run python -m auto_research_india.analysis.s07_retail_standalone.run``（10〜20 分）
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research_india.common import sig_retail as sr
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 並列の数（ほかの走査と同時に動かすので 2 に抑える）
N_JOBS = 2
#: 表の並び（判定）
VERDICT_ORDER: dict[str, int] = {
    "strong": 0,
    "pass": 1,
    "fail": 2,
    "n/a": 3,
    "error": 4,
}


def _f(x: object, nd: int = 1) -> str:
    """数値を表の文字列にする（欠損は ``–``、負号は ``−``）。

    Args:
        x (object): 値。
        nd (int): 小数の桁数。

    Returns:
        str: 文字列。

    Examples:
        >>> _f(-1.234), _f(np.nan), _f(2.0, 2)
        ('−1.2', '–', '2.00')
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(v):
        return "–"
    return f"{v:.{nd}f}".replace("-", "−")


def _vt(t: pd.Series, col: str) -> str:
    """「値（t）」の形の文字列。

    Args:
        t (pd.Series): 表の 1 行。
        col (str): 列名（``{col}_t`` が t 値）。

    Returns:
        str: 例 ``"3.2（2.1）"``。
    """
    return f"{_f(t.get(col))}（{_f(t.get(col + '_t'))}）"


def markdown_table(csv: Path) -> str:
    """``standalone.csv`` から README の結果の表（Markdown）を作る。

    行は判定（strong → pass → fail → n/a）、同じ判定の中は ``dev_q5_ew_t`` の高い順。数値は CSV の値を丸めたもの。

    Args:
        csv (Path): :func:`~auto_research_india.common.standalone.save_scan` の CSV。

    Returns:
        str: Markdown の表。

    Examples:
        >>> print(markdown_table(OUT / "standalone.csv"))  # doctest: +SKIP
    """
    t = pd.read_csv(csv, index_col=0)
    t["_o"] = t["verdict"].map(VERDICT_ORDER).fillna(9)
    t = t.sort_values(["_o", "dev_q5_ew_t"], ascending=[True, False])
    head = (
        "| シグナル | 種類 | 向き | 判定 | Q5−EW（t） | セクター内（t） | 規模内（t） | 勝ち | 税後 vs EW | "
        "ヒステリシス vs EW | 回転率 | alpha_ref（t） | corr_b | n | 満たさなかった条件 |"
    )
    lines = [head, "| " + " | ".join(["---"] * 15) + " |"]
    for name, r in t.iterrows():
        n = r.get("dev_n_flag") if r["kind"] == "flag" else r.get("dev_n_q5")
        wins = f"{_f(r.get('dev_wins'), 0)}/{_f(r.get('dev_n_sub'), 0)}"
        verdict = str(r["verdict"])
        if verdict in ("strong", "pass"):
            verdict = f"**{verdict}**"
        reasons = r.get("reasons")
        reasons = "" if not isinstance(reasons, str) else reasons
        sign = "+1" if int(r["sign"]) > 0 else "−1"
        cells = [
            f"`{name}`",
            str(r["kind"]),
            sign,
            verdict,
            _vt(r, "dev_q5_ew"),
            _vt(r, "dev_q5_ew_sec"),
            _vt(r, "dev_q5_ew_size"),
            wins,
            _f(r.get("dev_lo_vs_ew"), 2),
            _f(r.get("dev_hy_vs_ew"), 2),
            _f(r.get("dev_lo_turnover"), 1),
            _vt(r, "dev_alpha_ref"),
            _f(r.get("dev_corr_b"), 2),
            _f(n, 0),
            reasons,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def signal_corr(specs: list[sa.Spec], min_common: int = 60) -> pd.DataFrame:
    """順位のシグナルどうしの、向きをそろえた横断面の順位相関の開発期間の平均。

    各スコア月に、両方の値がある構成銘柄で ``sign × 値`` の順位相関を取り、開発期間（2009-01〜2021-12）で平均する。
    共通の銘柄が ``min_common`` 未満の月は除く。フラグは除く。

    Args:
        specs (list[sa.Spec]): シグナル。
        min_common (int): 共通の有効な銘柄数の下限。

    Returns:
        pd.DataFrame: シグナル × シグナルの平均相関（対角は 1）。

    Examples:
        >>> c = signal_corr(sr.specs())  # doctest: +SKIP
        >>> c.loc["ret:vol_12m", "ret:ivol_3m"]  # doctest: +SKIP
    """
    mem = data.members().reindex(index=data.score_months()).fillna(False).astype(bool)
    mem = mem.loc[config.EVAL_START : config.DEV_END]
    ranks = {}
    for s in specs:
        if s.kind != "rank":
            continue
        p = s.panel.reindex(index=mem.index, columns=mem.columns).astype(float)
        ranks[s.name] = (p * s.sign).where(mem)
    names = list(ranks)
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ok = ranks[a].notna() & ranks[b].notna()
            ra = ranks[a].where(ok).rank(axis=1)
            rb = ranks[b].where(ok).rank(axis=1)
            c = ra.corrwith(rb, axis=1)[ok.sum(axis=1) >= min_common]
            out.loc[a, b] = out.loc[b, a] = float(c.mean()) if len(c) else np.nan
    return out


def save_corr() -> pd.DataFrame:
    """:func:`signal_corr` を ``output/corr.csv`` に保存する（走査とは別に単独でも動かせる）。

    Returns:
        pd.DataFrame: 平均相関。

    Examples:
        >>> save_corr()  # doctest: +SKIP
    """
    OUT.mkdir(parents=True, exist_ok=True)
    corr = signal_corr(sr.specs(lo=False))
    corr.round(4).to_csv(OUT / "corr.csv")
    return corr


def main() -> None:
    """同順位の確認、重なりの確認、走査、保存、表の出力をする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    t0 = time.time()
    ties = sr.tie_report()
    ties.to_csv(OUT / "ties.csv")
    print(ties.to_string(), flush=True)
    specs = sr.specs()
    signal_corr(specs).round(4).to_csv(OUT / "corr.csv")
    print(f"{len(specs)} 本を評価する（n_jobs={N_JOBS}）", flush=True)
    table, monthly = sa.scan(specs, n_jobs=N_JOBS)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    print(table[cols].round(2).to_string())
    print(table["verdict"].value_counts().to_string())
    md = markdown_table(OUT / "standalone.csv")
    (OUT / "table.md").write_text(md + "\n")
    print(md)
    print(f"{time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
