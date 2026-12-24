"""s04: 保有者構成・ガバナンスのシグナルの単独の強さ（第 2 ラウンド）。

[PLAN_round2.md](../../PLAN_round2.md) の s04 の 22 本と探索的な 3 本（:mod:`auto_research_india.common.sig_ownership`）を、
それぞれ単独のロングオンリーのポートフォリオとして評価する（:mod:`auto_research_india.common.standalone` の
:func:`~auto_research_india.common.standalone.scan`。判定の基準は事前に決めたもの）。

出力（``output/``）:

- ``standalone.csv``: 1 行 1 シグナルの指標と判定
- ``standalone_monthly.pkl``: 月次系列（git 管理外）
- ``rank_ties.csv``: 連続値のシグナルの同順位の診断（Q5 の平均銘柄数・Q5 が空の月数・最上位の同順位の割合）
- ``yearly_q5_ew.csv``: ``q5_ew`` の暦年ごとの平均（%/年）
- ``sector_mix.csv``: フラグ銘柄の GICS セクターの構成比（開発期間の銘柄月。最後の行はユニバース）

実行: ``uv run python -m auto_research_india.analysis.s04_own_standalone.run``（10 分ほど）
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config
from auto_research_india.common import sig_ownership as so
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 並列のプロセス数（ほかの走査と同時に動かすので 2 にとどめる）
N_JOBS: int = 2
#: 判定の並び（表の並べ替えに使う）
VERDICT_ORDER: dict[str, int] = {
    "strong": 0,
    "pass": 1,
    "fail": 2,
    "n/a": 3,
    "error": 4,
}


def rank_ties(specs: list[sa.Spec]) -> pd.DataFrame:
    """連続値のシグナルの同順位を診断する（開発期間で有効な銘柄が 60 以上の月）。

    Q5 は中央順位パーセンタイル 0.8 以上の銘柄なので、最上位の値に 40% 超の銘柄が並ぶ月は Q5 が空になる
    （その月は評価から落ちる）。

    Args:
        specs (list[sa.Spec]): シグナル（``kind == "rank"`` だけを見る）。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = ``months``（有効な月数）・``n_valid``・``n_q5``（平均）・
        ``q5_empty``（Q5 が空の月数）・``top_tie``（向きをそろえた値が最上位の銘柄の割合の平均）。

    Examples:
        >>> ties = rank_ties(so.specs())  # doctest: +SKIP
        >>> int(ties.loc["gov:reprisk", "q5_empty"])  # doctest: +SKIP
        156
    """
    rows: dict[str, dict[str, float]] = {}
    for s in specs:
        if s.kind != "rank":
            continue
        p = sa._signed_panel(s).loc[config.EVAL_START : config.DEV_END]
        f = sa.rank_frame(p).loc[p.index]
        ok = f["n_valid"] >= sa.MIN_VALID
        top = p.eq(p.max(axis=1), axis=0).sum(axis=1) / p.notna().sum(axis=1)
        rows[s.name] = {
            "months": float(ok.sum()),
            "n_valid": float(f.loc[ok, "n_valid"].mean()),
            "n_q5": float(f.loc[ok, "n_q5"].mean()),
            "q5_empty": float((f.loc[ok, "n_q5"] == 0).sum()),
            "top_tie": float(top[ok].mean()),
        }
    return pd.DataFrame(rows).T


def sector_mix(specs: list[sa.Spec]) -> pd.DataFrame:
    """フラグ銘柄の GICS セクターの構成比（開発期間の銘柄月で数える。最後の行はユニバース）。

    Args:
        specs (list[sa.Spec]): シグナル（``kind == "flag"`` だけを見る）。

    Returns:
        pd.DataFrame: 行 = シグナル（と ``universe``）、列 = GICS セクター（2 桁）、値 = 割合（行の合計 1）。

    Examples:
        >>> mix = sector_mix(so.specs())  # doctest: +SKIP
        >>> round(mix.loc["own:psu_xfin", 10.0], 2)  # doctest: +SKIP
        0.33
    """
    mem, _ = sa._base()
    sec = sa.sector_groups().loc[config.EVAL_START : config.DEV_END]
    rows = {}
    for s in specs:
        if s.kind != "flag":
            continue
        f = sa._signed_panel(s).loc[sec.index]
        rows[s.name] = sec.where(f).stack().value_counts(normalize=True)
    rows["universe"] = (
        sec.where(mem.loc[sec.index]).stack().value_counts(normalize=True)
    )
    out = pd.DataFrame(rows).T.fillna(0.0)
    return out[sorted(out.columns)]


def yearly_q5_ew(monthly: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``q5_ew`` の暦年ごとの平均（%/年、開発期間の有効な月だけ）。

    Args:
        monthly (dict[str, pd.DataFrame]): :func:`standalone.scan` の月次系列（名前 → ``q5_ew`` などの列）。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = 年（スコア月の年）。有効な月が無い年は NaN。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2016-01-31"])
        >>> m = {"x": pd.DataFrame({"q5_ew": [0.01, 0.03, np.nan]}, index=idx)}
        >>> yearly_q5_ew(m).round(2).to_dict()
        {2015: {'x': 24.0}}
    """
    rows = {}
    for name, m in monthly.items():
        if "q5_ew" not in m:
            continue
        s = m["q5_ew"].loc[config.EVAL_START : config.DEV_END].dropna()
        rows[name] = s.groupby(s.index.year).mean() * 1200
    return pd.DataFrame(rows).T


def _num(v: object, digits: int = 2) -> str:
    """数値を README 用の文字列にする（欠損は「–」）。

    Args:
        v (object): 値。
        digits (int): 小数の桁数。

    Returns:
        str: 文字列。

    Examples:
        >>> _num(1.234), _num(float("nan")), _num(-0.5, 1)
        ('1.23', '–', '-0.5')
    """
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–"
    return "–" if not np.isfinite(x) else f"{x:.{digits}f}"


def _with_t(row: pd.Series, col: str) -> str:
    """``値（t）`` の形の文字列。

    Args:
        row (pd.Series): 表の 1 行。
        col (str): 列名（``{col}_t`` に t がある）。

    Returns:
        str: 例 ``"3.21（2.45）"``。値が無ければ「–」。

    Examples:
        >>> _with_t(pd.Series({"x": 1.0, "x_t": 2.0}), "x")
        '1.00（2.00）'
    """
    v = _num(row.get(col))
    return v if v == "–" else f"{v}（{_num(row.get(f'{col}_t'))}）"


def results_markdown(table: pd.DataFrame) -> str:
    """README の結果の表（``output/standalone.csv`` の値を 2 桁に丸めたもの）を作る。

    判定（strong → pass → fail → n/a）、Q5 − EW の t の高い順に並べる。``n`` はフラグならフラグ銘柄の平均数、
    連続値なら Q5 の平均銘柄数。

    Args:
        table (pd.DataFrame): ``standalone.csv`` の表（インデックスはシグナル名）。

    Returns:
        str: Markdown の表。

    Examples:
        >>> print(results_markdown(pd.read_csv(OUT / "standalone.csv", index_col=0)))  # doctest: +SKIP
    """
    t = table.copy()
    t["_v"] = t["verdict"].map(VERDICT_ORDER).fillna(9)
    t = t.sort_values(["_v", "dev_q5_ew_t"], ascending=[True, False])
    head = (
        "| シグナル | 種類 | 向き | 判定 | Q5 − EW（t） | セクター内（t） | 規模内（t） | 勝ち | 税後 vs EW（t） "
        "| HY vs EW | 回転 | alpha_ref（t） | corr_b | n |"
    )
    lines = [head, "| " + " | ".join(["---"] * 14) + " |"]
    for name, r in t.iterrows():
        label = f"`{name}`" + (
            "（探索的）"
            if str(r.get("hypothesis", "")).startswith(so.EXPLORATORY)
            else ""
        )
        n = r.get("dev_n_flag") if r.get("kind") == "flag" else r.get("dev_n_q5")
        cells = [
            label,
            str(r.get("kind")),
            f"{int(r.get('sign')):+d}",
            str(r.get("verdict")),
            _with_t(r, "dev_q5_ew"),
            _with_t(r, "dev_q5_ew_sec"),
            _with_t(r, "dev_q5_ew_size"),
            _num(r.get("dev_wins"), 0),
            _with_t(r, "dev_lo_vs_ew"),
            _num(r.get("dev_hy_vs_ew")),
            _num(r.get("dev_lo_turnover")),
            _with_t(r, "dev_alpha_ref"),
            _num(r.get("dev_corr_b")),
            _num(n, 1),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_table(path: Path | None = None) -> pd.DataFrame:
    """保存した表を読む（判定の文字列 ``"n/a"`` を欠損にしない）。

    ``pd.read_csv`` の既定では ``"n/a"`` が欠損になり、判定の数え方がずれる。空のセルだけを欠損にする。

    Args:
        path (Path | None): ``standalone.csv`` のパス（既定は ``OUT / "standalone.csv"``）。

    Returns:
        pd.DataFrame: インデックスはシグナル名。

    Examples:
        >>> load_table()["verdict"].value_counts()  # doctest: +SKIP
    """
    path = OUT / "standalone.csv" if path is None else path
    return pd.read_csv(path, index_col=0, keep_default_na=False, na_values=[""])


def report(saved: pd.DataFrame, ties: pd.DataFrame) -> None:
    """主な列・判定の理由・同順位の診断・判定の数・README の表を表示する。

    Args:
        saved (pd.DataFrame): :func:`load_table` の表。
        ties (pd.DataFrame): :func:`rank_ties` の診断。

    Returns:
        None
    """
    cols = [c for c in sa.MAIN_COLS if c in saved.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(saved[cols].drop(columns=["family", "reasons"]).round(2).to_string())
        print()
        print(saved["reasons"].to_string())
        print()
        print("同順位の診断（連続値）:")
        print(ties.round(2).to_string())
    print()
    print(saved["verdict"].value_counts().to_string())
    print()
    print(results_markdown(saved))


def main() -> None:
    """s04 のシグナルを単独で評価し、``output/`` に書いて主な列を表示する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    t0 = time.time()
    specs = so.specs()
    table, monthly = sa.scan(specs, n_jobs=N_JOBS)
    sa.save_scan(table, monthly, OUT)
    ties = rank_ties(specs)
    ties.round(4).to_csv(OUT / "rank_ties.csv")
    yearly_q5_ew(monthly).round(2).to_csv(OUT / "yearly_q5_ew.csv")
    sector_mix(specs).round(4).to_csv(OUT / "sector_mix.csv")
    report(load_table(), ties)
    print(f"\n{time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
