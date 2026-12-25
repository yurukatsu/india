"""s05: 事業階層・セグメントのシグナルの単独の強さ（第 2 ラウンド、``PLAN_round2.md`` の s05）。

:mod:`auto_research_india.common.sig_hier` の 30 本（計画書の 29 本 + 探索的 1 本）を、
:func:`auto_research_india.common.standalone.scan` でそれぞれ単独のロングオンリーとして評価する
（開発期間のみ、封印は解かない）。

出力（``output/``）:

- ``standalone.csv``: 1 行 1 シグナルの指標と判定（:func:`standalone.save_scan`）
- ``standalone_monthly.pkl``: 月次系列（git 管理外）
- ``coverage.csv``: 値の分布の診断（有効な月・銘柄数・有利な側の端の同順位・フラグの数。リターンは使わない）
- ``same_period.csv``: hierarchy の同業の版と GICS の同業の版を、前者の有効な月だけで比べた ``q5_ew``
- ``checks.csv``（検証で追加、判定には使わない）: ``q5_ew`` を「値のある銘柄の EW − ユニバース EW」（被覆の効果）と
  「値のある銘柄の中での選択」に分けたもの、1 か月古いシグナルの ``q5_ew``（:func:`coverage_checks`）
- ``freshness.csv``（同上）: ``hier:peer_rev`` の効果が、同業の予想改訂と事業構成のどちらの新しさから来るか
  （:func:`freshness_split`）

実行: ``uv run python -m auto_research_india.analysis.s05_hier_standalone.run``（他の走査と並行で 17 分ほど）。
``--post`` を付けると評価をやり直さず、保存済みの出力から表示と ``same_period.csv``・``checks.csv``・
``freshness.csv`` だけを作り直す（シグナルの素の値は読み直す。1 分ほど）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research_india.common import sig_hier, structure
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 同じ月で比べる組（hierarchy の同業の版, GICS の同業の版）
SAME_PERIOD_PAIRS: list[tuple[str, str]] = [
    ("hier:peer_rev", "hier:gics_rev"),
    ("hier:peer_mom12", "hier:gics_mom12"),
    ("x:psu_rival_rbics", "x:psu_rival_gics"),
]
#: 判定の並び順
VERDICT_ORDER: dict[str, int] = {
    "strong": 0,
    "pass": 1,
    "fail": 2,
    "n/a": 3,
    "error": 4,
}
#: README の結果の表の列（列名, 見出し, 小数の桁）
README_COLS: list[tuple[str, str, int]] = [
    ("dev_q5_ew", "Q5−EW", 2),
    ("dev_q5_ew_t", "t", 2),
    ("dev_q5_ew_sec", "セクター内", 2),
    ("dev_q5_ew_sec_t", "t", 2),
    ("dev_q5_ew_size", "規模内", 2),
    ("dev_q5_ew_size_t", "t", 2),
    ("dev_wins", "勝ち/判定", 0),
    ("dev_lo_at_excess", "税後BM超過", 2),
    ("dev_lo_vs_ew", "lo_vs_ew", 2),
    ("dev_hy_vs_ew", "hy_vs_ew", 2),
    ("dev_lo_turnover", "回転率", 2),
    ("dev_alpha_ref", "alpha_ref", 2),
    ("dev_alpha_ref_t", "t", 2),
    ("dev_corr_b", "corr_b", 2),
    ("dev_n_months", "月数", 0),
]


def sort_table(table: pd.DataFrame) -> pd.DataFrame:
    """判定（strong・pass が先）、次に ``dev_q5_ew_t`` の大きい順に並べる。

    Args:
        table (pd.DataFrame): :func:`standalone.scan` の表。

    Returns:
        pd.DataFrame: 並べ替えた表。

    Examples:
        >>> t = pd.DataFrame({"verdict": ["fail", "pass"], "dev_q5_ew_t": [3.0, 2.1]}, index=["a", "b"])
        >>> sort_table(t).index.tolist()
        ['b', 'a']
    """
    key = table["verdict"].map(VERDICT_ORDER).fillna(9)
    t = pd.to_numeric(table.get("dev_q5_ew_t"), errors="coerce").fillna(-np.inf)
    order = pd.DataFrame({"k": key, "t": -t}).sort_values(["k", "t"]).index
    return table.loc[order]


def _fmt(v: object, digits: int) -> str:
    """表の 1 セルを文字列にする（欠損は ``–``）。

    Args:
        v (object): 値。
        digits (int): 小数の桁。

    Returns:
        str: 文字列（負号は ``−``）。

    Examples:
        >>> _fmt(-1.234, 2), _fmt(np.nan, 2), _fmt(3.0, 0)
        ('−1.23', '–', '3')
    """
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(x):
        return "–"
    s = f"{x:.{digits}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "−")


def readme_table(table: pd.DataFrame) -> str:
    """README の結果の表（Markdown）を作る（値は ``standalone.csv`` と同じ数を丸めたもの）。

    Args:
        table (pd.DataFrame): :func:`standalone.scan` の表（``save_scan`` と同じく小数 4 桁に丸めたもの）。

    Returns:
        str: Markdown の表。

    Examples:
        >>> print(readme_table(table))  # doctest: +SKIP
    """
    head = (
        ["シグナル", "種類", "判定"] + [h for _, h, _ in README_COLS] + ["Q5 の銘柄数"]
    )
    lines = [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join(["---"] * len(head)) + " |",
    ]
    for name, r in sort_table(table).iterrows():
        cells = [f"`{name}`", str(r.get("kind", "")), f"**{r['verdict']}**"]
        for col, _, d in README_COLS:
            if col == "dev_wins":
                cells.append(f"{_fmt(r.get(col), 0)}/{_fmt(r.get('dev_n_sub'), 0)}")
            else:
                cells.append(_fmt(r.get(col), d))
        nq = r.get("dev_n_flag") if r.get("kind") == "flag" else r.get("dev_n_q5")
        cells.append(_fmt(nq, 0))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def same_period(
    monthly: dict[str, pd.DataFrame],
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """hierarchy の同業で作ったシグナルと GICS の同業の版を、前者の有効な月だけで比べる。

    GICS の版は全期間あるので、結果の表では期間が違う。同じ月にそろえて、事業構成で同業を決める意味があったかを見る
    （新しいシグナルではなく、保存した月次系列の集計）。

    Args:
        monthly (dict[str, pd.DataFrame]): :func:`standalone.scan` の月次系列（名前 → 列 ``q5_ew`` など）。
        pairs (list[tuple[str, str]] | None): （基準のシグナル, 同じ月で比べるシグナル）の組。
            None なら :data:`SAME_PERIOD_PAIRS`。

    Returns:
        pd.DataFrame: 行 = （組, シグナル）、列 ``n_months`` と ``q5_ew``・``q5_ew_sec``・``q5_ew_size``・
        ``ls``（参考の Q5 − Q1）の平均（%/年）と Newey–West t（ラグ ``config.NW_LAGS``）。小数 4 桁に丸める。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"])
        >>> f = pd.DataFrame({"q5_ew": [0.01, 0.02, np.nan, 0.0], "q5_ew_sec": [0.01, 0.0, 0.02, 0.01],
        ...                   "q5_ew_size": [0.0, 0.01, 0.0, 0.02], "ls": [0.02, 0.0, 0.01, 0.01]}, index=idx)
        >>> g = f.assign(q5_ew=[0.03, 0.01, 0.02, 0.01])
        >>> out = same_period({"a": f, "b": g}, pairs=[("a", "b")])
        >>> out["n_months"].tolist(), out["q5_ew"].round(2).tolist()
        ([3, 3], [12.0, 20.0])
    """
    pairs = SAME_PERIOD_PAIRS if pairs is None else pairs
    rows = []
    for a, b in pairs:
        idx = monthly[a]["q5_ew"].loc[config.EVAL_START : config.DEV_END].dropna().index
        for name in (a, b):
            row: dict[str, object] = {"pair": a, "name": name, "n_months": len(idx)}
            for col in ("q5_ew", "q5_ew_sec", "q5_ew_size", "ls"):
                x = monthly[name][col].reindex(idx).dropna()
                row[col] = float(x.mean() * 1200) if len(x) else np.nan
                row[f"{col}_t"] = (
                    float(newey_west_t(x, config.NW_LAGS)) if len(x) > 2 else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows).set_index(["pair", "name"]).round(4)


#: :func:`freshness_split` の版（名前 → (事業構成の類似度を何か月古くするか, 予想改訂を何か月古くするか)）
FRESHNESS_VARIANTS: dict[str, tuple[int, int]] = {
    "S(t)·rev(t)": (0, 0),
    "S(t)·rev(t−1)": (0, 1),
    "S(t−1)·rev(t)": (1, 0),
}


def _mean_t(x: pd.Series) -> tuple[float, float]:
    """月次の系列の平均（%/年）と Newey–West t（ラグ ``config.NW_LAGS``）を返す（欠損は除く）。

    Args:
        x (pd.Series): 月次の系列（小数）。

    Returns:
        tuple[float, float]: ``(平均 × 1200, t)``。値が無ければ両方 NaN、3 か月未満なら t は NaN。

    Examples:
        >>> _mean_t(pd.Series([0.01, 0.01, np.nan]))[0]
        12.0
    """
    x = x.dropna()
    if len(x) == 0:
        return np.nan, np.nan
    t = float(newey_west_t(x, config.NW_LAGS)) if len(x) > 2 else np.nan
    return float(x.mean() * 1200), t


def covered_minus_ew(valid: pd.DataFrame) -> pd.Series:
    """値のある銘柄の等ウェイト − ユニバース等ウェイト（翌月のリターン）をスコア月ごとに返す。

    ハーネスと同じく、翌月のリターンの欠損は 0 とみなし、構成銘柄だけを使う（:func:`standalone.rank_frame` の ``ew``）。

    Args:
        valid (pd.DataFrame): スコア月 × 銘柄の真偽（シグナルの値がある銘柄）。

    Returns:
        pd.Series: スコア月（:func:`standalone._base` の月）→ 差（小数）。値のある銘柄が無い月は NaN。

    Examples:
        >>> s = covered_minus_ew(sig_hier.raw_panels()["hier:peer_rev"].notna())  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    r0 = np.nan_to_num(nxt.to_numpy(dtype=float))
    m = mem.to_numpy()
    v = valid.reindex_like(mem).fillna(False).astype(bool).to_numpy() & m
    return pd.Series(sa._group_mean(r0, v) - sa._group_mean(r0, m), index=mem.index)


def coverage_checks(
    raw: dict[str, pd.DataFrame], monthly: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """検証用（判定には使わない）: ``q5_ew`` を被覆の効果と被覆の中の選択に分け、1 か月古いシグナルの ``q5_ew`` も出す。

    ハーネスの ``q5_ew`` はユニバース全体の等ウェイトと比べるので、値のある銘柄が一部だけのシグナル（事業構成のある
    銘柄は構成銘柄の 6〜8 割）には、「値のある銘柄の EW − ユニバース EW」（``cov_ew``、被覆の効果）が混ざる。

    - ``q5_cov`` = ``q5_ew`` − ``cov_ew``（フラグは ``q5_ew`` − sign × ``cov_ew``）: 値のある銘柄の中での選択力。
    - ``stale_q5_ew``: スコア月 t−1 の値で t に組んだ ``q5_ew``（連続値のみ。:func:`standalone.rank_frame`）。
      1 か月古い値でも効くか（効果の持続）を見る。

    ``q5_ew``・``cov_ew``・``q5_cov`` は ``q5_ew`` と同じ開発期間の有効な月で、``stale_q5_ew`` は自分の有効な月で平均する。

    Args:
        raw (dict[str, pd.DataFrame]): :func:`sig_hier.raw_panels` の結果（構成外は NaN）。
        monthly (dict[str, pd.DataFrame]): :func:`standalone.scan` の月次系列（``q5_ew`` 列）。

    Returns:
        pd.DataFrame: 行 = シグナル、列 ``n_months``・``q5_ew``・``cov_ew``・``q5_cov``・``stale_q5_ew``（%/年）と
        各 ``_t``（Newey–West）。小数 4 桁に丸める。

    Examples:
        >>> chk = coverage_checks(sig_hier.raw_panels(), monthly)  # doctest: +SKIP
        >>> chk.loc["hier:peer_rev", ["q5_ew", "cov_ew", "q5_cov"]]  # doctest: +SKIP
    """
    rows: dict[str, dict[str, float]] = {}
    for d in sig_hier.SIGNALS:
        q = monthly[d.name]["q5_ew"].loc[config.EVAL_START : config.DEV_END].dropna()
        cov = covered_minus_ew(raw[d.name].notna()).reindex(q.index)
        s = 1 if d.kind == "rank" else d.sign
        row: dict[str, float] = {"n_months": float(len(q))}
        for col, x in (("q5_ew", q), ("cov_ew", cov), ("q5_cov", q - s * cov)):
            row[col], row[f"{col}_t"] = _mean_t(x)
        if d.kind == "rank":
            stale = sa.Spec(d.name, sig_hier.FAMILY, raw[d.name].shift(1), sign=d.sign)
            f = sa.rank_frame(sa._signed_panel(stale))
            row["stale_q5_ew"], row["stale_q5_ew_t"] = _mean_t(
                f["q5_ew"].loc[config.EVAL_START : config.DEV_END]
            )
        rows[d.name] = row
    return pd.DataFrame(rows).T.round(4)


def freshness_split() -> pd.DataFrame:
    """検証用（判定には使わない）: ``hier:peer_rev`` の効果が、どちらの新しさから来るかを分ける。

    ``hier:peer_rev`` = Σ_j S_ij(t) rev_j(t) / Σ_j S_ij(t)（:func:`structure.hierarchy_signals`。S は事業構成の
    類似度、rev は ``revision_ntm``）。予想改訂だけを 1 か月古くした版（S(t)·rev(t−1)）と、類似度だけを 1 か月古く
    した版（S(t−1)·rev(t)。月 t の構成銘柄どうしの、月 t−1 の事業構成の類似度）を作り、ハーネスの
    :func:`standalone.rank_frame` で ``q5_ew`` を測る。S(t)·rev(t) は ``hier:peer_rev`` そのもの。

    比べる相手として、自社の予想改訂（``自社 rev(t)``）と、それを 1 か月古くしたもの（``自社 rev(t−1)``）の ``q5_ew``
    も、S(t)·rev(t) の有効な月だけで出す（予想改訂のデータに月末より後の情報が混ざっていれば、自社の改訂の効果は
    最新の月に偏るはず、という確認）。

    Returns:
        pd.DataFrame: 行 = 版（:data:`FRESHNESS_VARIANTS` と ``自社 rev(t)``・``自社 rev(t−1)``）、列 ``n_months``・
        ``q5_ew``・``q5_ew_t``（開発期間の有効な月、%/年）。小数 4 桁に丸める。

    Examples:
        >>> freshness_split().loc["S(t)·rev(t)", "q5_ew"]  # doctest: +SKIP
        6.8218
    """
    mem = data.members()
    rev = data.alpha("revision/revision_ntm").reindex(
        index=mem.index, columns=mem.columns
    )
    comp_months = set(structure.composition()["month"].unique())
    out: dict[str, dict[pd.Timestamp, pd.Series]] = {k: {} for k in FRESHNESS_VARIANTS}
    for t in mem.index:
        if t < config.EVAL_START or t > config.DEV_END or t not in comp_months:
            continue
        names = mem.columns[mem.loc[t].to_numpy()]
        sims = {
            lag: structure.similarity(t - pd.offsets.MonthEnd(lag), names)
            for lag in {ls for ls, _ in FRESHNESS_VARIANTS.values()}
        }
        for k, (ls, lr) in FRESHNESS_VARIANTS.items():
            x = rev.loc[t - pd.offsets.MonthEnd(lr), names]
            out[k][t] = structure._peer_average(sims[ls], x)
    panels = {
        k: pd.DataFrame(d).T.reindex(index=mem.index, columns=mem.columns)
        for k, d in out.items()
    }
    panels["自社 rev(t)"] = rev.where(mem)
    panels["自社 rev(t−1)"] = rev.where(mem).shift(1)
    base_months: pd.Index | None = None
    rows: dict[str, dict[str, float]] = {}
    for k, p in panels.items():
        f = sa.rank_frame(
            sa._signed_panel(sa.Spec(k, sig_hier.FAMILY, p.astype(float)))
        )
        x = f["q5_ew"].loc[config.EVAL_START : config.DEV_END].dropna()
        if base_months is None:
            base_months = x.index  # S(t)·rev(t) の有効な月
        elif k.startswith("自社"):
            x = x.reindex(base_months).dropna()
        m, tt = _mean_t(x)
        rows[k] = {"n_months": float(len(x)), "q5_ew": m, "q5_ew_t": tt}
    return pd.DataFrame(rows).T.round(4)


def report(
    diag: pd.DataFrame,
    monthly: dict[str, pd.DataFrame],
    raw: dict[str, pd.DataFrame],
) -> None:
    """同じ月の比較と検証用の表を保存し、保存した表を読み直して主な列と README 用の表を表示する。

    Args:
        diag (pd.DataFrame): :func:`sig_hier.diagnostics` の結果。
        monthly (dict[str, pd.DataFrame]): :func:`standalone.scan` の月次系列。
        raw (dict[str, pd.DataFrame]): :func:`sig_hier.raw_panels` の結果（:func:`coverage_checks` に使う）。

    Returns:
        None
    """
    sp = same_period(monthly)
    sp.to_csv(OUT / "same_period.csv")
    chk = coverage_checks(raw, monthly)
    chk.to_csv(OUT / "checks.csv")
    fresh = freshness_split()
    fresh.to_csv(OUT / "freshness.csv")
    # README と同じ丸め（save_scan は数値を小数 4 桁に丸めて書く）
    saved = pd.read_csv(OUT / "standalone.csv", index_col=0)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    cols = [c for c in sa.MAIN_COLS if c in saved.columns]
    print(sort_table(saved)[cols].to_string())
    print()
    print(saved["verdict"].value_counts().to_string())
    print()
    print(diag.to_string())
    print()
    print(sp.to_string())
    print()
    print(chk.to_string())
    print()
    print(fresh.to_string())
    print()
    print(readme_table(saved))


def main(post_only: bool = False) -> None:
    """シグナルを作り、単独で評価して ``output/`` に保存し、主な列を表示する。

    Args:
        post_only (bool): True なら評価をやり直さず、保存済みの ``output/`` から表示と ``same_period.csv``・
            ``checks.csv``・``freshness.csv`` だけを作り直す。

    Returns:
        None
    """
    if post_only:
        diag = pd.read_csv(OUT / "coverage.csv", index_col=0)
        monthly = pd.read_pickle(OUT / "standalone_monthly.pkl")
        report(diag, monthly, sig_hier.raw_panels())
        return
    raw = sig_hier.raw_panels()
    diag = sig_hier.diagnostics(raw)
    specs = sig_hier.specs(raw)
    del raw
    table, monthly = sa.scan(specs, n_jobs=2)
    sa.save_scan(table, monthly, OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    diag.to_csv(OUT / "coverage.csv")
    report(diag, monthly, sig_hier.raw_panels())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--post",
        action="store_true",
        help="評価をやり直さず、保存済みの出力から表示だけ",
    )
    main(post_only=ap.parse_args().post)
