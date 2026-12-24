"""共有資料の 7 本目（``india`` の最適化の結果と、競合ファンドの比較）の表と図を作る。

競合は eVestment のインド株ファンド 14 本（``data/funds/*.xlsx``、実運用）。``india``・``india-old`` は最終の設定
（:mod:`.bax` の ``FINAL_SETTING``）の最適化のバックテストで、月次の超過は ``bax_export/output/elem_monthly.csv`` を使う。
計算部品は ``scripts/peer_funds.py``（``experiments/peer_comparison`` と共通）。

比べ方:

- 尺度はすべて MSCI India-ND（配当課税後、USD）に対する超過。bax の BM は配当課税前で ND より年 0.4% 高いので、
  ``india`` のリターンは「ND + bax の超過」とする。
- 超過は、期間の複利の年率リターンの差（eVestment の表示と同じ）。資料 6 の「月平均 × 12」とは少し違う。
- 税後を主に見る。競合のリターンは、ファンドの中で払ったインドの譲渡益税を引いた後と考えられるため。
- 期間は、税後の値がそろう 2014-01 から 2026-07 まで。

**eVestment のデータは契約で配布が制限されている**ので、競合の月次リターンは保存せず、集計した値だけを書き出す。

出力:

- ``docs/share/data/``: ``peers_meta.csv``（ファンドの一覧）、``peers_windows.csv``（期間（直近 N 年を含む）× ファンドの指標）、``peers_summary.csv``
  （期間 × 版の順位と、競合の分布）、``peers_yearly.csv``（暦年の超過）、``peers_rolling.csv``
  （36 か月の超過と、競合の四分位）、``peers_style.csv``・``peers_style_contrib.csv``（スタイル回帰）、``peers_corr.csv``
  （超過の相関）、``peers_sensitivity.csv``（費用・税率・手数料の前提を変えた順位）、``peers_leave_out.csv``（1 年ずつ除いた順位）、``peers_spread.csv``（競合の平均との差と t）
- ``docs/share/fig/``: ``peers_*.png``

実行: ``uv run python -m auto_research_india.share.peers``（30 秒ほど。``data/funds``・``bax/output``・``data/factor_timing/ret.pkl`` が必要）
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research_india.bax_export.eval_bax import NW_LAG, OUT, ROOT
from auto_research_india.bax_export.eval_elements import SUFFIX
from auto_research_india.share.bax import line_ends, mark_2022
from auto_research_india.share.build import OUT_DIR
from auto_research_india.share.figures import COLORS, GRID, INK, SUB, read, save, signed
from scripts.peer_funds import (
    calendar_excess,
    comp_ew_series,
    load_peers,
    style_regression,
    window_table,
)

START, END = "2014-01-31", "2026-07-31"
#: 比べる期間（資料 6 と同じ区切り。税後の値がそろう 2014-01 から）
WINDOWS: dict[str, tuple[str, str]] = {
    "all": (START, END),
    "dev": (START, "2022-01-31"),
    "holdout": ("2022-02-28", END),
}
TRAILING: tuple[int, ...] = (1, 3, 5, 7, 10)
#: 資料での名前 → （スコア、``elem_monthly.csv`` の列）
OURS: dict[str, tuple[str, str]] = {
    "india": ("two_axis_s_r3", "after_tax"),
    "india-old": ("comp_ew", "after_tax"),
    "india (pre-tax)": ("two_axis_s_r3", "net"),
    "india-old (pre-tax)": ("comp_ew", "net"),
}
STYLES: tuple[str, ...] = (
    "Size",
    "Stock Value",
    "Momentum",
    "Profitability",
    "Volatility",
)
ROLLING = 36
PEER_GREY = "#a6a6a6"
MAIN: tuple[str, str] = ("india", "india-old")
#: 散布図で、名前を点の右に置くと重なるもの（期間, 名前）→ 置く側
LABEL_SIDES: dict[tuple[str, str], str] = {
    ("all", "GSAM"): "left",
    ("all", "UTI"): "above",
    ("all", "Q"): "left",
    ("all", "Fidelity"): "below",
    ("all", "Amundi"): "above",
    ("holdout", "BNP"): "left",
    ("holdout", "Wellington"): "above",
}
#: 感応度: バックテストに入っていない費用（年率）
DRAGS: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02)
#: 手数料控除後（net）のファンドに足し戻す手数料の仮定（年率）
NET_FEE = 0.01


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """競合と自分のリターンをそろえる。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.Series]: ``(リターン月 × 名前（競合と :data:`OURS`）, ファンドの一覧, ND)``。

    Examples:
        >>> r, meta, nd = load()  # doctest: +SKIP
        >>> r.shape  # doctest: +SKIP
        (151, 18)
    """
    ret, meta, nd = load_peers(ROOT / "data" / "funds")
    m = pd.read_csv(
        OUT / "elem_monthly.csv", header=[0, 1], index_col=0, parse_dates=True
    )
    ret, nd = ret.loc[START:END], nd.loc[START:END]
    ours = pd.DataFrame({n: nd + m[c].reindex(nd.index) for n, c in OURS.items()})
    if ours.isna().any(axis=None):
        raise ValueError("india の月次に欠けがある")
    return ret.join(ours), meta, nd


def rank_among(value: float, peers: pd.Series) -> tuple[int, int]:
    """競合の中に 1 本を加えたときの順位（1 = 最良）。

    Args:
        value (float): 自分の値（大きいほど良い）。
        peers (pd.Series): 競合の値（欠損は除く）。

    Returns:
        tuple[int, int]: ``(順位, 自分を含めた本数)``。

    Examples:
        >>> rank_among(0.03, pd.Series([0.05, 0.01, np.nan]))
        (2, 3)
    """
    p = peers.dropna()
    return 1 + int((p > value).sum()), len(p) + 1


def peer_names(r: pd.DataFrame) -> list[str]:
    """競合の列だけを返す。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。

    Returns:
        list[str]: 競合の名前。

    Examples:
        >>> peer_names(pd.DataFrame(columns=["A", "india", "B"]))
        ['A', 'B']
    """
    return [c for c in r.columns if c not in OURS]


def spans() -> dict[str, tuple[str, str]]:
    """:data:`WINDOWS` と、直近 :data:`TRAILING` 年の期間。

    Returns:
        dict[str, tuple[str, str]]: 期間の名前 → （最初の月末、最後の月末）。

    Examples:
        >>> spans()["1y"]
        ('2025-08-31', '2026-07-31')
    """
    end = pd.Timestamp(END)
    last = {
        f"{y}y": (str((end - pd.offsets.MonthEnd(12 * y - 1)).date()), END)
        for y in TRAILING
    }
    return {**WINDOWS, **last}


def summary(windows: pd.DataFrame) -> pd.DataFrame:
    """期間ごとに、自分の超過と IR の順位、競合の分布をまとめる。

    Args:
        windows (pd.DataFrame): ``period``・``name`` と、``window_table`` の指標。

    Returns:
        pd.DataFrame: 1 行 = 期間 × 自分の版。

    Examples:
        >>> w = pd.DataFrame({"period": "all", "name": ["A", "B", "india"], "excess": [0.01, 0.03, 0.02], "ir": [0.1, 0.5, 0.6]})
        >>> summary(w)[["rank", "rank_ir", "n"]].to_numpy().tolist()
        [[2, 1, 3]]
    """
    rows = []
    for period, w in windows.groupby("period", sort=False):
        x = w.set_index("name")
        p = x.loc[[n for n in x.index if n not in OURS]]
        for name in (n for n in OURS if n in x.index):
            rank, n = rank_among(x.loc[name, "excess"], p["excess"])
            rows.append(
                {
                    "period": period,
                    "name": name,
                    "excess": x.loc[name, "excess"],
                    "ir": x.loc[name, "ir"],
                    "rank": rank,
                    "rank_ir": rank_among(x.loc[name, "ir"], p["ir"])[0],
                    "n": n,
                    "peer_q75": p["excess"].quantile(0.75),
                    "peer_median": p["excess"].median(),
                    "peer_q25": p["excess"].quantile(0.25),
                    "peer_ir_median": p["ir"].median(),
                }
            )
    return pd.DataFrame(rows)


def spread_to_peers(r: pd.DataFrame) -> pd.DataFrame:
    """競合の平均（各月、期間を通して値のあるファンドの等ウェイト）との差と t。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。

    Returns:
        pd.DataFrame: 期間 × 版の、年率の差（%、月平均 × 12）と Newey–West の t。

    Examples:
        >>> spread_to_peers(load()[0]).head()  # doctest: +SKIP
    """
    rows = []
    for period, (a, b) in WINDOWS.items():
        x = r.loc[a:b]
        mean = x[peer_names(r)].dropna(axis=1).mean(axis=1)
        for n in OURS:
            d = x[n] - mean
            rows.append(
                {
                    "period": period,
                    "name": n,
                    "diff": d.mean() * 1200,
                    "t": newey_west_t(d, NW_LAG),
                }
            )
    return pd.DataFrame(rows)


def rolling_band(r: pd.DataFrame, nd: pd.Series) -> pd.DataFrame:
    """直近 :data:`ROLLING` か月の年率の超過（複利の差）と、競合の四分位。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。
        nd (pd.Series): ND。

    Returns:
        pd.DataFrame: 月 × 自分の版・``peer_q25``・``peer_median``・``peer_q75``・``n_peers`` と、``pct_*``
        （競合に対するパーセンタイル。0 = 最良）。

    Examples:
        >>> rolling_band(*load()[::2]).columns  # doctest: +SKIP
    """

    def ann(x: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        return np.expm1(np.log1p(x).rolling(ROLLING).sum() * 12 / ROLLING)

    ex = ann(r).sub(ann(nd), axis=0).dropna(how="all")
    p = ex[peer_names(r)]
    out = ex[list(OURS)].copy()
    for q, c in ((0.25, "peer_q25"), (0.5, "peer_median"), (0.75, "peer_q75")):
        out[c] = p.quantile(q, axis=1)
    out["n_peers"] = p.notna().sum(axis=1)
    for n in OURS:
        out[f"pct_{n}"] = p.gt(ex[n], axis=0).sum(axis=1) / out["n_peers"]
    return out


def style_tables(r: pd.DataFrame, nd: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """超過を、市場とインドのスタイル（等ウェイトの Q5 − Q1）5 本に回帰する。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。
        nd (pd.Series): ND。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(係数と t と当てはまり, 係数 × スタイルの平均リターンの寄与（%/年）)``。

    Examples:
        >>> style_tables(*load()[::2])[0].head()  # doctest: +SKIP
    """
    st = pd.read_pickle(ROOT / "data" / "factor_timing" / "ret.pkl")
    st = st[[f"style/{s}" for s in STYLES]].rename(columns=lambda c: c[6:])
    ex = r.sub(nd, axis=0)
    coefs, contribs = [], []
    for period, (a, b) in WINDOWS.items():
        s, m = st.loc[a:b], nd.loc[a:b]
        res = style_regression(ex.loc[a:b].dropna(axis=1), m, s, lags=NW_LAG)
        c = res["coef"].join(res["t"].add_suffix("_t")).join(res["fit"])
        coefs.append(c.rename_axis("name").reset_index().assign(period=period))
        mean = pd.concat([m.rename("market"), s], axis=1).mean() * 1200
        k = res["coef"].drop(columns="alpha") * mean
        k["alpha"] = res["coef"]["alpha"] * 100
        contribs.append(k.rename_axis("name").reset_index().assign(period=period))
    return pd.concat(coefs, ignore_index=True), pd.concat(contribs, ignore_index=True)


def sensitivity(r: pd.DataFrame, meta: pd.DataFrame, nd: pd.Series) -> pd.DataFrame:
    """前提（入っていない費用、税率の区分、net のファンドの手数料）を変えたときの、``india`` の超過と順位。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。
        meta (pd.DataFrame): ファンドの一覧。
        nd (pd.Series): ND。

    Returns:
        pd.DataFrame: 1 行 = 期間 × 版 × 前提。

    Examples:
        >>> sensitivity(*load()).head()  # doctest: +SKIP
    """
    cases: dict[str, dict[str, pd.Series]] = {n: {} for n in ("india", "india-old")}
    for n in cases:
        for d in DRAGS:
            cases[n][f"drag {d:.1%}"] = r[n] - d / 12
        folder = f"{OURS[n][0]}{SUFFIX}"
        co = comp_ew_series(
            ROOT / "bax" / "output" / folder,
            ROOT / "input" / "msci_india_imi",
            nd,
            fpi_type="company",
        )
        cases[n]["company tax"] = co["after_tax"].reindex(r.index)
    grossed = r[peer_names(r)].copy()
    for f in meta.index[meta["fee_basis"] == "net"]:
        grossed[f] += NET_FEE / 12
    rows = []
    for period, (a, b) in WINDOWS.items():
        for n, versions in cases.items():
            for case, x in {**versions, "net funds + fee": r[n]}.items():
                peers = grossed if case == "net funds + fee" else r[peer_names(r)]
                t = window_table(peers.assign(x=x), nd, a, b)["excess"]
                rank, count = rank_among(t["x"], t.drop("x"))
                rows.append(
                    {
                        "period": period,
                        "name": n,
                        "case": case,
                        "excess": t["x"],
                        "rank": rank,
                        "n": count,
                    }
                )
    return pd.DataFrame(rows)


def leave_one_year_out(r: pd.DataFrame, nd: pd.Series) -> pd.DataFrame:
    """1 年ずつ除いたときの、超過（月平均 × 12、%）と順位。特定の年だけで順位が決まっていないかを見る。

    ``own_best`` は、どのファンドも自分の最も良かった暦年を除いた場合（``india`` の良い年だけを
    除くより公平な比べ方）。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。
        nd (pd.Series): ND。

    Returns:
        pd.DataFrame: 1 行 = 期間 × 除いた年（``none`` は除かない、``own_best`` は各自の最良の年）× 版。

    Examples:
        >>> i = pd.date_range(START, END, freq="M")
        >>> x = pd.DataFrame({"A": 0.01, "india": np.where(i.year == 2023, 0.05, 0.0)}, index=i)
        >>> out = leave_one_year_out(x, pd.Series(0.0, index=i)).query("period == 'holdout'").set_index("dropped")["rank"]
        >>> int(out["none"]), int(out["2023"])
        (1, 2)
    """
    ex = r.sub(nd, axis=0)
    rows = []
    for period, (a, b) in WINDOWS.items():
        x = ex.loc[a:b].dropna(axis=1)
        y = x.index.year.astype(str)
        means = {k: x[y != k].mean() * 1200 for k in ("none", *sorted(set(y)))}
        best = x.groupby(y).sum().idxmax()
        means["own_best"] = pd.Series({n: means[best[n]][n] for n in x.columns})
        for year, m in means.items():
            for n in (n for n in OURS if n in m.index):
                rank, count = rank_among(m[n], m[peer_names(x)])
                rows.append(
                    {
                        "period": period,
                        "dropped": year,
                        "name": n,
                        "excess": m[n],
                        "peer_median": m[peer_names(x)].median(),
                        "rank": rank,
                        "n": count,
                    }
                )
    return pd.DataFrame(rows)


def tables() -> dict[str, pd.DataFrame]:
    """資料に使う表をまとめる。

    Returns:
        dict[str, pd.DataFrame]: ファイル名（拡張子なし）→ 表。

    Examples:
        >>> tables()["peers_summary"]  # doctest: +SKIP
    """
    r, meta, nd = load()
    w = pd.concat(
        {p: window_table(r, nd, a, b) for p, (a, b) in spans().items()},
        names=["period", "name"],
    ).drop(columns=["rank_excess", "rank_ir", "pct_excess"])
    w = w.reset_index()
    ex = r.sub(nd, axis=0)
    corr = pd.concat(
        {p: ex.loc[a:b].dropna(axis=1).corr() for p, (a, b) in WINDOWS.items()},
        names=["period", "name"],
    )
    style, contrib = style_tables(r, nd)
    cols = ["firm", "product", "fee_basis", "benchmark", "start", "aum_latest"]
    return {
        "peers_meta": meta[cols].rename_axis("name").reset_index(),
        "peers_windows": w,
        "peers_summary": summary(w),
        "peers_spread": spread_to_peers(r),
        "peers_yearly": calendar_excess(r, nd, min_months=7) * 100,
        "peers_rolling": rolling_band(r, nd),
        "peers_style": style,
        "peers_style_contrib": contrib,
        "peers_corr": corr.reset_index(),
        "peers_sensitivity": sensitivity(r, meta, nd),
        "peers_leave_out": leave_one_year_out(r, nd),
    }


def strip(
    ax: plt.Axes, x: float, peers: pd.Series, ours: dict[str, float], width: float = 0.3
) -> None:
    """1 列分の分布を描く。灰色の点が競合、帯が四分位の範囲、横線が中央値、ひし形が自分。

    Args:
        ax (plt.Axes): 描く先。
        x (float): 横の位置。
        peers (pd.Series): 競合の値。
        ours (dict[str, float]): :data:`MAIN` の名前 → 値。
        width (float): 帯の幅の半分。
    """
    p = peers.dropna()
    lo, mid, hi = p.quantile([0.25, 0.5, 0.75])
    ax.add_patch(
        plt.Rectangle((x - width, lo), 2 * width, hi - lo, color="#ececec", zorder=1)
    )
    ax.plot([x - width, x + width], [mid, mid], color=SUB, linewidth=1.4, zorder=2)
    ax.scatter(np.full(len(p), x), p, s=20, color=PEER_GREY, zorder=3, linewidths=0)
    for n in reversed(MAIN):
        ax.scatter(
            x, ours[n], s=74, marker="D", color=COLORS[n], zorder=4, ec="white", lw=1
        )


def strip_legend(fig: plt.Figure) -> None:
    """:func:`strip` の凡例を、図の上に置く。

    Args:
        fig (plt.Figure): 図。
    """
    dot = {"linestyle": "", "markeredgecolor": "white"}
    handles = [
        plt.Line2D([], [], marker="D", markersize=9, color=COLORS[n], label=n, **dot)
        for n in MAIN
    ]
    handles += [
        plt.Line2D(
            [], [], marker="o", markersize=6, color=PEER_GREY, label="Peers", **dot
        ),
        plt.Rectangle((0, 0), 1, 1, color="#ececec", label="Peers, middle 50%"),
        plt.Line2D([], [], color=SUB, linewidth=1.4, label="Peer median"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5)


def line_style(name: str) -> dict[str, object]:
    """時系列の線の描き方。色が版、実線が税後、破線が税引き前。

    Args:
        name (str): :data:`OURS` の名前か ``Peer average``。

    Returns:
        dict[str, object]: :meth:`~matplotlib.axes.Axes.plot` の引数。

    Examples:
        >>> line_style("india")["linestyle"], line_style("india (pre-tax)")["linestyle"]
        ('-', '--')
        >>> line_style("india")["color"] == line_style("india (pre-tax)")["color"]
        True
    """
    pre = name.endswith(" (pre-tax)")
    return {
        "color": COLORS.get(name.removesuffix(" (pre-tax)"), INK),
        "linestyle": "--" if pre else "-",
        "linewidth": 1.4 if pre else 2.0,
    }


def fig_cum(r: pd.DataFrame, nd: pd.Series) -> None:
    """累積の超過（毎月の超過の単純な合計）。実線が税後、破線が税引き前。全期間の値がある競合だけを描く。

    Args:
        r (pd.DataFrame): :func:`load` のリターン。
        nd (pd.Series): ND。
    """
    ex = r.sub(nd, axis=0) * 100
    p = ex[peer_names(r)].dropna(axis=1)
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    ax.plot(p.index, p.cumsum(), color="#d2d2d2", linewidth=1.0)
    c = ex[list(OURS)].assign(**{"Peer average": p.mean(axis=1)}).cumsum()
    for n in ("Peer average", *reversed(list(OURS))):
        ax.plot(c.index, c[n], label=n, **line_style(n))
    ax.plot([], [], color="#d2d2d2", label=f"Peers ({p.shape[1]} funds)")
    ax.axhline(0, color=SUB, linewidth=0.8)
    mark_2022(ax)
    line_ends(ax, c, 5)
    ax.set_ylabel("Cumulative excess vs MSCI India-ND (%)")
    ax.grid(axis="x", visible=False)
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1], strict=True))
    names = [*OURS, "Peer average", f"Peers ({p.shape[1]} funds)"]
    ax.legend([handles[n] for n in names], names, loc="upper left")
    save(fig, "peers_cum")


def fig_windows() -> None:
    """期間ごとの年率の超過の分布と、順位。"""
    w, s = read("peers_windows"), read("peers_summary")
    labels = {
        "all": "2014-01 to\n2026-07",
        "dev": "2014-01 to\n2022-01",
        "holdout": "2022-02 to\n2026-07",
        **{f"{y}y": f"Last {y}y" for y in sorted(TRAILING, reverse=True)},
    }
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    at = [0, 1, 2, 3.5, 4.5, 5.5, 6.5, 7.5]
    for x, period in zip(at, labels, strict=True):
        v = w[w["period"] == period].set_index("name")["excess"] * 100
        strip(ax, x, v.drop(list(OURS), errors="ignore"), v[list(MAIN)].to_dict())
        k = s[(s["period"] == period) & (s["name"] == "india")].iloc[0]
        ax.annotate(
            f"{signed(v['india'])}\n#{k['rank']} of {k['n']}",
            (x, v["india"]),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.axvline(2.75, color=GRID, linewidth=1.2)
    ax.set_xticks(at, list(labels.values()))
    ax.set_xlim(-0.5, 8.2)
    ax.set_ylabel("Excess vs MSCI India-ND (%/yr)")
    ax.grid(axis="x", visible=False)
    strip_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "peers_windows")


def fig_yearly() -> None:
    """暦年の超過の分布。数字は ``india``。"""
    y = read("peers_yearly", index_col=0)
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    for x, (_, v) in enumerate(y.iterrows()):
        strip(ax, x, v[peer_names(y)], v[list(MAIN)].to_dict())
        ax.annotate(
            signed(v["india"]),
            (x, v["india"]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    ax.axhline(0, color=SUB, linewidth=0.8)
    names = [str(k) if k != 2026 else "2026\n(to Jul)" for k in y.index]
    ax.set_xticks(range(len(y)), names)
    ax.set_ylabel("Excess vs MSCI India-ND (%)")
    ax.grid(axis="x", visible=False)
    strip_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "peers_yearly")


def fig_risk() -> None:
    """実現 TE と年率の超過の散布図。"""
    w = read("peers_windows")
    titles = {"all": "2014-01 to 2026-07", "holdout": "2022-02 to 2026-07"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    for ax, (period, title) in zip(axes, titles.items(), strict=True):
        v = w[w["period"] == period].set_index("name")[["te", "excess"]] * 100
        for n in v.index:
            if n in OURS and n not in MAIN:
                continue
            own = n in MAIN
            ax.scatter(
                v["te"][n],
                v["excess"][n],
                s=80 if own else 34,
                marker="D" if own else "o",
                color=COLORS[n] if own else PEER_GREY,
                ec="white",
                zorder=3,
            )
            side = LABEL_SIDES.get((period, n), "right")
            dx, dy, ha, va = {
                "right": (7, 0, "left", "center"),
                "left": (-7, 0, "right", "center"),
                "above": (0, 6, "center", "bottom"),
                "below": (0, -6, "center", "top"),
            }[side]
            ax.annotate(
                n.replace("_", " "),
                (v["te"][n], v["excess"][n]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=9.5 if own else 8.2,
                fontweight="bold" if own else None,
                color=INK if own else SUB,
            )
        ax.axhline(0, color=SUB, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Tracking error (%/yr)")
        ax.margins(x=0.16, y=0.1)
    axes[0].set_ylabel("Excess vs MSCI India-ND (%/yr)")
    fig.tight_layout()
    save(fig, "peers_risk")


def fig_rolling() -> None:
    """直近 3 年の年率の超過と、競合の四分位の範囲。実線が税後、破線が税引き前。"""
    x = read("peers_rolling", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    lo, hi = x["peer_q25"] * 100, x["peer_q75"] * 100
    ax.fill_between(x.index, lo, hi, color="#e6e6e6", lw=0, label="Peers, middle 50%")
    ax.plot(x.index, x["peer_median"] * 100, color=SUB, lw=1.4, label="Peer median")
    for z, n in enumerate(OURS):
        ax.plot(x.index, x[n] * 100, label=n, zorder=9 - z, **line_style(n))
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.set_ylabel("Rolling 3-year excess (%/yr)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=3)
    save(fig, "peers_rolling")


def fig_style() -> None:
    """スタイル回帰の係数の分布（左）と、超過への寄与（右）。全期間。"""
    c = read("peers_style").query("period == 'all'").set_index("name")
    k = read("peers_style_contrib").query("period == 'all'").set_index("name")
    peers = peer_names(c.T)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), width_ratios=(1.15, 1))
    ax = axes[0]
    names = {"Stock Value": "Value", "Volatility": "Low vol"}
    for x, f in enumerate(STYLES):
        strip(ax, x, c.loc[peers, f], c.loc[list(MAIN), f].to_dict())
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.set_xticks(range(len(STYLES)), [names.get(f, f) for f in STYLES])
    ax.set_ylabel("Regression coefficient")
    ax.set_title("Style tilt")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    parts = pd.DataFrame(
        {
            "Momentum": k["Momentum"],
            "Market and\nother styles": k[
                ["market", *(f for f in STYLES if f != "Momentum")]
            ].sum(axis=1),
            "Unexplained\n(alpha)": k["alpha"],
        }
    )
    for x, f in enumerate(parts):
        strip(ax, x, parts.loc[peers, f], parts.loc[list(MAIN), f].to_dict())
        ax.annotate(
            signed(parts.loc["india", f]),
            (x, parts.loc["india", f]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.set_xticks(range(parts.shape[1]), list(parts))
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel("Contribution to excess (%/yr)")
    ax.set_title("Where the excess comes from")
    ax.grid(axis="x", visible=False)
    strip_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=3)
    save(fig, "peers_style")


def main() -> None:
    """表を書き出し、図を描く。"""
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    indexed = {"peers_yearly", "peers_rolling"}
    for name, t in tables().items():
        t.to_csv(OUT_DIR / f"{name}.csv", index=name in indexed)
        print("==", name, t.shape)
    r, _, nd = load()
    fig_cum(r, nd)
    fig_windows()
    fig_yearly()
    fig_risk()
    fig_rolling()
    fig_style()


if __name__ == "__main__":
    main()
