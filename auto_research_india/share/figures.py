"""共有資料（``docs/share/``）の図を、:mod:`.build` の表から描く。

出力（``docs/share/fig/``）: ``factor_ic.png``・``factor_quantiles.png``・``factor_quantiles_ts.png``（分位の累積、対 EW）・
``factor_quantiles_ts_bm.png``（同、対 BM）・``factor_cum_ic.png``・``factor_ic_decay.png``・
``factor_corr.png``・``market_quantiles.png``・``market_quantiles_ts.png``（market を作る 2 つの素材）・``signal_effects.png``・``signal_counts.png``・``signal_share.png``・``signal_quantiles.png``

実行: ``uv run python -m auto_research_india.share.figures``（先に ``build`` を流す）
"""

from __future__ import annotations

from pathlib import Path

import japanize_matplotlib  # noqa: F401  日本語ラベル用
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from auto_research_india.share.build import OUT_DIR, Q_COLS

FIG_DIR: Path = OUT_DIR.parent / "fig"
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
#: ファクター → 色（同じファクターは全部の図で同じ色）。market-v2 は market の濃い色、india は india-old の濃い色
COLORS: dict[str, str] = {
    "fundamentals": "#008a17",
    "revisions": "#f2a600",
    "market": "#8bbcf3",
    "market-v2": "#257de0",
    "india-old": "#b3a6f0",
    "india": "#6a4ce2",
    "10 signals": "#00b894",
}
#: 図に出す 10 シグナルの名前（資料の番号順）
SIGNAL_LABELS: dict[str, str] = {
    "ev:lc_hit": "① 下限張り付き（当月）",
    "ev:uc_hit": "② 上限張り付き（当月）",
    "ret:lc_12m": "③ 下限張り付き（1 年以内）",
    "ret:uc_12m": "④ 上限張り付き（1 年以内）",
    "ev:prom_cut": "⑤ プロモーター売却の公表",
    "own:prom_sell3": "⑥ プロモーター持分の減少（3 か月）",
    "own:mps": "⑦ 大口保有 75% 超",
    "tax:st_gain": "⑧ 短期の含み益（上位 20%）",
    "ev:news_up": "⑨ 出来高急増を伴う上昇",
    "hier:peer_rev3r": "⑩ 同業の予想改訂（上位 20%）",
}
#: market の素材 → 見出しと色
MARKET_PARTS: dict[str, tuple[str, str]] = {
    "momentum": ("Momentum (12-1)", "#00a39a"),
    "gain": ("CGO (gains only)", "#c77700"),
    "market": ("market (both)", COLORS["market"]),
}
#: スリーブ → 版と、図の見出し
SLEEVE_PANELS: dict[str, dict[str, str]] = {
    "fundamentals": {
        "doe": "DOE",
        "npop": "Net payout ratio (5y)",
        "dp_act": "Dividend yield",
        "xfin_sp": "Low NOA growth",
        "xfin_cf": "Low external financing",
        "ta_grw": "Low asset growth",
        "payout": "Payout (upper 3)",
        "restraint": "Low expansion (middle 3)",
        "fundamentals": "fundamentals (all 6)",
    },
    "revisions": {
        "rev1p": "1m revision / price",
        "rev1r": "1m revision, % change",
        "1m": "1m (both)",
        "rev3p": "3m revision / price",
        "rev3r": "3m revision, % change",
        "3m": "3m (both)",
        "revisions": "revisions (all 4)",
    },
}
AVOID, BUY = "#ec4647", "#257de0"
#: 対 BM の棒の色（どのファクターでも同じ）
BM_COLOR = "#a6a6a6"
#: 分位の色（下位 = 赤、真ん中 = 灰、上位 = 青）。どのファクターでも同じ
Q_COLORS: dict[str, str] = {
    "q1": "#ec4647",
    "q2": "#f4a3a3",
    "q3": "#a6a6a6",
    "q4": "#8bbcf3",
    "q5": "#1f63b5",
}
#: 相関の色（負 = 赤、0 = 薄い灰、正 = 青）
CORR_CMAP = LinearSegmentedColormap.from_list("corr", ["#ec4647", "#f0f0f0", "#257de0"])

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "axes.edgecolor": GRID,
        "axes.labelcolor": SUB,
        "text.color": INK,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.5,
        "axes.titlelocation": "left",
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    }
)


def read(name: str, **kw: object) -> pd.DataFrame:
    """``docs/share/data/`` の表を読む。

    Args:
        name (str): ファイル名（拡張子なし）。
        **kw (object): :func:`pandas.read_csv` の引数。

    Returns:
        pd.DataFrame: 表。

    Examples:
        >>> read("factor_corr", index_col=0)  # doctest: +SKIP
    """
    return pd.read_csv(OUT_DIR / f"{name}.csv", **kw)


def save(fig: plt.Figure, name: str) -> None:
    """図を ``docs/share/fig/`` に保存して閉じる。

    Args:
        fig (plt.Figure): 図。
        name (str): ファイル名（拡張子なし）。
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def signed(y: float, digits: int = 1) -> str:
    """符号つきの値ラベル。丸めて 0 になる値には符号を付けない。

    Args:
        y (float): 値。
        digits (int): 小数の桁数。

    Returns:
        str: ラベル。マイナスは軸の目盛りと同じ ``−``（U+2212）。

    Examples:
        >>> signed(1.23), signed(-0.04), signed(-1.5)
        ('+1.2', '0.0', '−1.5')
    """
    v = round(float(y), digits)
    return f"{v:+.{digits}f}".replace("-", "−") if v else f"{0:.{digits}f}"


def quantile_bars(
    ax: plt.Axes, values: pd.Series, color: str, vs_bm: pd.Series | None = None
) -> None:
    """分位ごとの超過の棒と値ラベルを描く。``vs_bm`` を渡すと、対 EW（色）と対 BM（灰色）を並べる。

    Args:
        ax (plt.Axes): 描く先。
        values (pd.Series): ``q1``〜``q5`` の対 EW の超過（%/年）。
        color (str): 対 EW の棒の色。
        vs_bm (pd.Series | None): ``q1``〜``q5`` の対 BM の超過（%/年）。
    """
    sets = [(values, color, 0.0, 0.68, 9.0)]
    if vs_bm is not None:
        sets = [(values, color, -0.21, 0.4, 7.5), (vs_bm, BM_COLOR, 0.21, 0.4, 7.5)]
    for series, c, shift, width, size in sets:
        for i, y in enumerate(series[Q_COLS].to_numpy(dtype=float)):
            ax.bar(i + shift, y, width, color=c)
            ax.annotate(
                signed(y),
                (i + shift, y),
                xytext=(0, 3 if y >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if y >= 0 else "top",
                fontsize=size,
            )
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.set_xticks(range(5), ["Q1\n(low)", "Q2", "Q3", "Q4", "Q5\n(high)"])
    ax.grid(axis="x", visible=False)


def fig_ic() -> None:
    """ファクターごとの平均の順位 IC（±2 標準誤差）。"""
    d = read("factor_summary", index_col=0)
    names = [n for n in COLORS if n != "10 signals"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    for i, n in enumerate(names):
        y, se = d.loc[n, "ic"], d.loc[n, "ic"] / d.loc[n, "ic_t"]
        ax.bar(i, y, 0.62, color=COLORS[n])
        ax.errorbar(i, y, yerr=2 * se, color=INK, linewidth=1.1, capsize=3)
        ax.annotate(
            f"{y:.3f}",
            (i, y + 2 * se),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
        )
    ax.axvline(3.5, color=GRID, linewidth=1.2)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 0.092)
    ax.set_ylabel("IC")
    ax.grid(axis="x", visible=False)
    save(fig, "factor_ic")


def fig_quantiles() -> None:
    """ファクターごとの 5 分位の超過（対 EW と対 BM）。"""
    d = read("factor_quantiles", header=[0, 1], index_col=0)
    names = [n for n in COLORS if n != "10 signals"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    for ax, n in zip(axes.flat, names, strict=True):
        quantile_bars(ax, d["excess_ew"].loc[n], COLORS[n], d["excess_bm"].loc[n])
        ax.set_title(n)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (COLORS[n], BM_COLOR)]
        ax.legend(handles, ["vs EW", "vs BM"], loc="upper left", fontsize=9)
    axes[0, 0].set_ylim(-13, 15.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Excess return (%/yr)")
    fig.tight_layout()
    save(fig, "factor_quantiles")


def cumulative_excess(quantiles: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
    """分位ごとの月次の超過を足し上げる。行はリターン月（スコア月の翌月末）にし、始まりに 0 の行を足す。

    Args:
        quantiles (pd.DataFrame): スコア月 × ``q1``〜``q5`` の翌月のリターン（小数）。
        base (pd.Series): 比べる相手（EW または BM）の翌月のリターン（小数）。

    Returns:
        pd.DataFrame: リターン月 × ``q1``〜``q5`` の累積の超過（%、単純な足し上げ）。

    Examples:
        >>> i = pd.to_datetime(["2012-12-31", "2013-01-31"])
        >>> q = pd.DataFrame({"q1": [0.01, 0.02]}, index=i)
        >>> r = cumulative_excess(q, pd.Series([0.02, 0.01], index=i))
        >>> r["q1"].round(6).tolist(), r.index[-1].strftime("%Y-%m-%d")
        ([0.0, -1.0, 0.0], '2013-02-28')
    """
    out = quantiles.sub(base, axis=0).cumsum() * 100
    out.index = out.index + pd.offsets.MonthEnd(1)
    start = pd.DataFrame(0.0, index=[quantiles.index[0]], columns=out.columns)
    return pd.concat([start, out])


def spread(pos: pd.Series, gap: float) -> pd.Series:
    """ラベルの縦の位置を、並び順を保ったまま ``gap`` 以上離す。

    Args:
        pos (pd.Series): 名前 → もとの位置。
        gap (float): 最小の間隔。

    Returns:
        pd.Series: 名前 → ずらした位置（小さい順）。

    Examples:
        >>> spread(pd.Series({"a": 0.0, "b": 1.0, "c": 10.0}), 4.0).round(6).tolist()
        [-1.5, 2.5, 10.0]
    """
    out = pos.sort_values().astype(float)
    for _ in range(200):
        moved = False
        for k in range(1, len(out)):
            short = gap - (out.iloc[k] - out.iloc[k - 1])
            if short > 1e-9:
                out.iloc[k - 1] -= short / 2
                out.iloc[k] += short / 2
                moved = True
        if not moved:
            break
    return out


def quantile_line_grid(
    cum: dict[str, pd.DataFrame], shape: tuple[int, int], ylabel: str, name: str
) -> None:
    """分位ごとの累積の超過を、小さな図を並べて描く（色・縦軸は全部の図で共通）。

    Args:
        cum (dict[str, pd.DataFrame]): 見出し → :func:`cumulative_excess` の結果。
        shape (tuple[int, int]): 図の並べ方（行数, 列数）。
        ylabel (str): 左端の図の縦軸のタイトル。
        name (str): 保存するファイル名（拡張子なし）。

    Examples:
        >>> quantile_line_grid(cum, (2, 3), "Cumulative excess vs EW (%)", "x")  # doctest: +SKIP
    """
    n_row, n_col = shape
    height = 3.5 * n_row + (0.4 if n_row == 1 else 0.0)
    fig, axes = plt.subplots(
        n_row, n_col, figsize=(12.6, height), sharex=True, sharey=True, squeeze=False
    )
    lo = min(c.min().min() for c in cum.values())
    hi = max(c.max().max() for c in cum.values())
    for ax in list(axes.flat)[len(cum) :]:
        ax.set_visible(False)
    for ax, (title, d) in zip(axes.flat, cum.items(), strict=False):
        ax.axhline(0, color=SUB, linewidth=0.8)
        for c in Q_COLS:
            ax.plot(d.index, d[c], color=Q_COLORS[c], linewidth=1.8)
        ends = d.iloc[-1]
        for c, y in spread(ends, (hi - lo) * 0.075).items():
            ax.annotate(
                f"{c.upper()} {signed(ends[c], 0)}",
                (d.index[-1], y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                annotation_clip=False,
            )
        ax.set_title(title)
        ax.set_xlim(d.index[0], d.index[-1])
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[max(len(cum) - n_col, 0) : len(cum)]:
        ax.tick_params(axis="x", labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=Q_COLORS[c]) for c in Q_COLS]
    labels = ["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"]
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.315 / height), w_pad=2.5)
    save(fig, name)


def read_quantiles_monthly(name: str) -> pd.DataFrame:
    """分位の月次リターンの表（列 = 名前 × 分位）を読む。

    Args:
        name (str): ファイル名（拡張子なし）。

    Returns:
        pd.DataFrame: スコア月 × (名前, ``q1``〜``q5``)。
    """
    q = read(name, header=[0, 1], index_col=0)
    q.index = pd.to_datetime(q.index)
    return q


def fig_quantiles_ts() -> None:
    """ファクターごとの 5 分位の累積の超過（対 EW と対 BM を 1 枚ずつ）。"""
    q = read_quantiles_monthly("factor_quantiles_monthly")
    base = read("factor_base_monthly", index_col=0, parse_dates=True)
    names = [n for n in COLORS if n != "10 signals"]
    for key, lab, name in (
        ("ew", "vs EW", "factor_quantiles_ts"),
        ("bm", "vs BM", "factor_quantiles_ts_bm"),
    ):
        cum = {n: cumulative_excess(q[n], base[key]) for n in names}
        quantile_line_grid(cum, (2, 3), f"Cumulative excess {lab} (%)", name)


def fig_market_parts() -> None:
    """market を作る 2 つの素材と、足した後の 5 分位（棒と、累積の超過の線）。"""
    d = read("market_parts", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (k, (title, color)) in zip(axes, MARKET_PARTS.items(), strict=True):
        v = d.loc[k, [f"{c}_ew" for c in Q_COLS]].set_axis(Q_COLS).astype(float)
        gap = d.loc[k, "q5_bm"] - d.loc[k, "q5_ew"]  # EW − BM。どの分位も同じだけずれる
        quantile_bars(ax, v, color, v + gap)
        ax.set_title(title)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (color, BM_COLOR)]
        ax.legend(handles, ["vs EW", "vs BM"], loc="upper left", fontsize=9)
    axes[0].set_ylim(-9, 14)
    axes[0].set_ylabel("Excess return (%/yr)")
    fig.tight_layout()
    save(fig, "market_quantiles")

    q = read_quantiles_monthly("market_quantiles_monthly")
    base = read("factor_base_monthly", index_col=0, parse_dates=True)
    cum = {
        title: cumulative_excess(
            q[k].fillna({c: base["ew"] for c in Q_COLS}), base["ew"]
        )
        for k, (title, _) in MARKET_PARTS.items()
    }
    quantile_line_grid(
        cum, (1, 3), "Cumulative excess vs EW (%)", "market_quantiles_ts"
    )


def fig_sleeve_parts() -> None:
    """fundamentals・revisions を作る材料と、足した後の 5 分位（棒と、累積の超過の線）。"""
    base = read("factor_base_monthly", index_col=0, parse_dates=True)
    layout = {"fundamentals": (3, 3, (-9, 9.5)), "revisions": (2, 3, (-8.5, 14))}
    for name, (n_row, n_col, ylim) in layout.items():
        d = read(f"{name}_parts", index_col=0)
        # revisions は 1 枚に収めるため、1 か月・3 か月の平均の代わりに全体を右上に置き、右下を空ける
        order = (
            list(SLEEVE_PANELS[name])
            if name == "fundamentals"
            else ["rev1p", "rev1r", "revisions", "rev3p", "rev3r"]
        )
        fig, axes = plt.subplots(
            n_row, n_col, figsize=(12, 3.1 * n_row), sharey=True, squeeze=False
        )
        for ax in list(axes.flat)[len(order) :]:
            ax.set_visible(False)
        for ax, k in zip(axes.flat, order, strict=False):
            v = d.loc[k, [f"{c}_ew" for c in Q_COLS]].set_axis(Q_COLS).astype(float)
            quantile_bars(
                ax, v, COLORS[name], v + d.loc[k, "q5_bm"] - d.loc[k, "q5_ew"]
            )
            ax.set_title(SLEEVE_PANELS[name][k])
        axes[0, 0].set_ylim(*ylim)
        for ax in axes[:, 0]:
            ax.set_ylabel("Excess return (%/yr)")
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=c) for c in (COLORS[name], BM_COLOR)
        ]
        fig.legend(
            handles, ["vs EW", "vs BM"], loc="upper center", ncol=2, fontsize=9.5
        )
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (3.1 * n_row)))
        save(fig, f"{name}_quantiles")

        q = read_quantiles_monthly(f"{name}_quantiles_monthly")
        cum = {
            SLEEVE_PANELS[name][k]: cumulative_excess(
                q[k].fillna({c: base["ew"] for c in Q_COLS}), base["ew"]
            )
            for k in order
        }
        quantile_line_grid(
            cum,
            (n_row, n_col),
            "Cumulative excess vs EW (%)",
            f"{name}_quantiles_ts",
        )


def fig_growth() -> None:
    """NOA・外部資金調達・総資産の、生の値の大きさ別の対 EW の超過。"""
    d = read("growth_buckets")
    panels = {
        "xfin_sp": "NOA growth (change in NOA / total assets)",
        "xfin_cf": "External financing / total assets",
        "ta_grw": "Total asset growth",
    }
    fig, axes = plt.subplots(
        1, 3, figsize=(13.4, 3.9), sharey=True, width_ratios=[7, 6, 6]
    )
    for ax, (k, title) in zip(axes, panels.items(), strict=True):
        x = d[d["factor"] == k]
        shrink = x["bucket"].str.contains("<|−|to 0%")
        for i, (y, down) in enumerate(zip(x["excess"], shrink, strict=True)):
            color = COLORS["fundamentals"] if down else BM_COLOR
            ax.bar(i, y, 0.7, color=color)
            ax.annotate(
                signed(y),
                (i, y),
                xytext=(0, 3 if y >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if y >= 0 else "top",
                fontsize=8.5,
            )
        ticks = [
            f"{b}\n({n:.0f})" for b, n in zip(x["bucket"], x["n_names"], strict=True)
        ]
        ax.set_xticks(range(len(x)), [t.replace(" to ", "\nto ") for t in ticks])
        ax.tick_params(axis="x", labelsize=8)
        ax.axhline(0, color=SUB, linewidth=0.8)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
    axes[0].set_ylabel("Excess return vs EW (%/yr)")
    axes[1].set_xlabel("Raw value (average number of stocks)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c) for c in (COLORS["fundamentals"], BM_COLOR)
    ]
    fig.legend(handles, ["Decrease", "Increase"], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "growth_buckets")


def fig_cgo_sides() -> None:
    """CGO を全銘柄・含み益だけ・含み損だけに分けた 5 分位（対 EW）。"""
    d = read("cgo_sides", index_col=0)
    panels = {
        "all": "CGO (all stocks)",
        "gain": "CGO (gains only)",
        "loss": "CGO (losses only)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (k, title) in zip(axes, panels.items(), strict=True):
        v = d.loc[k, [f"{c}_ew" for c in Q_COLS]].set_axis(Q_COLS).astype(float)
        quantile_bars(ax, v, MARKET_PARTS["gain"][1])
        ax.set_title(title)
        ax.text(
            0.03,
            0.96,
            f"Q5 − Q1: {d.loc[k, 'ls']:+.1f} (t {d.loc[k, 'ls_t']:.1f})",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
        )
    axes[0].set_ylim(-11, 12)
    axes[0].set_ylabel("Excess return vs EW (%/yr)")
    fig.tight_layout()
    save(fig, "cgo_sides")


def fig_cum_ic() -> None:
    """月次の IC の累積（部品と合成スコア）。"""
    d = read("factor_ic_monthly", index_col=0, parse_dates=True).cumsum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    panels = (
        ["fundamentals", "revisions", "market", "market-v2"],
        ["india-old", "india"],
    )
    for ax, names in zip(axes, panels, strict=True):
        for n in names:
            ax.plot(d.index, d[n], color=COLORS[n], label=n)
        ends = d[names].iloc[-1].sort_values()
        pos = ends.copy()
        for k in range(1, len(pos)):  # ラベルが重ならないように上下へ半分ずつずらす
            gap = 0.6 - (pos.iloc[k] - pos.iloc[k - 1])
            if gap > 0:
                pos.iloc[k - 1] -= gap / 2
                pos.iloc[k] += gap / 2
        for n in names:
            ax.annotate(
                f"{n} {ends[n]:.1f}",
                (d.index[-1], pos[n]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        ax.legend(loc="upper left")
        ax.margins(x=0.01)
    axes[0].set_ylabel("Cumulative IC")
    fig.tight_layout()
    save(fig, "factor_cum_ic")


def fig_decay() -> None:
    """k か月先の 1 か月間のリターンとの IC（シグナルの寿命）。"""
    d = read("factor_ic_decay", index_col=0)
    x = [int(c) for c in d.columns]
    names = ["fundamentals", "revisions", "market", "market-v2"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, n in zip(axes, names, strict=True):
        ax.plot(x, d.loc[n], color=COLORS[n], marker="o", markersize=5)
        for k, nxt in ((x[0], x[1]), (x[-1], x[-2])):
            y = d.loc[n, str(k)]
            # 隣の点が上なら、線に重ならない下側に置く（0 の線に重なるほど低い点は上のまま）
            below = d.loc[n, str(nxt)] > y > 0.01
            ax.annotate(
                f"{y:.3f}",
                (k, y),
                xytext=(0, -8 if below else 8),
                textcoords="offset points",
                ha="center",
                va="top" if below else "bottom",
                fontsize=9,
            )
        ax.set_xticks(x)
        ax.set_xlim(0, 13)
        ax.set_title(n)
        ax.set_xlabel("Months ahead")
        ax.axhline(0, color=SUB, linewidth=0.8)
    axes[0].set_ylim(-0.01, 0.066)
    axes[0].set_ylabel("IC")
    fig.tight_layout()
    save(fig, "factor_ic_decay")


def fig_corr() -> None:
    """要素どうしの相関のヒートマップ（左: スコアの順位相関、右: 上位 20% の月次の超過の相関）。下三角だけを描く。"""
    names = ["fundamentals", "revisions", "market", "10 signals", "market-v2"]
    names += ["india-old", "india"]
    panels = (
        ("Score (rank correlation)", read("factor_corr", index_col=0)),
        ("Q5 return vs EW (monthly)", read("factor_corr_q5", index_col=0)),
    )
    rows, cols = names[1:], names[:-1]  # 対角の 1 は描かない
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True)
    for ax, (title, d) in zip(axes, panels, strict=True):
        v = d.loc[rows, cols].to_numpy(dtype=float)
        v[np.triu_indices(len(rows), 1)] = np.nan
        im = ax.imshow(v, cmap=CORR_CMAP, vmin=-1, vmax=1)
        for (i, j), y in np.ndenumerate(v):
            if np.isfinite(y):
                ax.text(j, i, signed(y, 2), ha="center", va="center", color=INK)
        ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xticks(np.arange(len(cols)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(rows)) - 0.5, minor=True)
        ax.grid(visible=False)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_title(title)
    fig.tight_layout()
    bar = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.outline.set_visible(False)
    save(fig, "factor_corr")


def fig_signals() -> None:
    """10 シグナルの翌月の対 EW（±2 標準誤差）。桁の違う ①② は別の枠にする。"""
    d = read("signal_summary", index_col=0).loc[list(SIGNAL_LABELS)]
    big, small = list(d.index[:2]), list(d.index[2:])
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 5.6), gridspec_kw={"height_ratios": [2, 8]}
    )
    for ax, names in zip(axes, (big, small), strict=True):
        for i, n in enumerate(names[::-1]):
            r = d.loc[n]
            c = AVOID if r["sign"] < 0 else BUY
            ax.errorbar(
                r["raw_m"],
                i,
                xerr=2 * r["raw_m_se"],
                color=c,
                marker="o",
                markersize=7,
                linewidth=1.6,
                capsize=3,
            )
            ax.annotate(
                signed(r["raw_m"], 2),
                (r["raw_m"], i),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.axvline(0, color=SUB, linewidth=0.9)
        ax.set_yticks(range(len(names)), [SIGNAL_LABELS[n] for n in names[::-1]])
        ax.tick_params(axis="y", labelcolor=INK, length=0)
        ax.set_ylim(-0.6, len(names) - 0.3)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(-9, 2)
    axes[1].set_xlim(-1.6, 1.6)
    axes[0].set_title("Note: x-axis scale differs from the panel below", fontsize=9)
    axes[1].set_xlabel("Next-month return vs EW (%/month)")
    for c, lab in ((AVOID, "Avoid"), (BUY, "Buy")):
        axes[1].plot([], [], color=c, marker="o", markersize=7, label=lab)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "signal_effects")


def fig_signal_counts() -> None:
    """当てはまる銘柄の数（``signal_counts``）と、構成銘柄に占める割合（``signal_share``）の月次の推移。

    ⑧⑩は点灯ではなく大小で順位を付けるので、値のある銘柄を灰色で描く。
    """
    d = read("signal_counts", index_col=0, parse_dates=True)
    kind = read("signal_summary", index_col=0)[["kind", "sign"]]
    panels: list[tuple[str, str, str]] = []
    for k, label in SIGNAL_LABELS.items():
        if kind.loc[k, "kind"] == "rank":
            panels.append((k, label.replace("上位 20%", "値のある銘柄"), BM_COLOR))
        else:
            panels.append((k, label, AVOID if kind.loc[k, "sign"] < 0 else BUY))
    panels.append(("any_avoid", "①〜⑦ のどれか", AVOID))
    share = d.div(d["universe"], axis=0) * 100
    figures = (
        ("signal_counts", d, "Names", "{:.0f}", [("universe", "全銘柄", BM_COLOR)]),
        ("signal_share", share, "% of universe", "{:.1f}%", []),
    )
    for name, x, ylabel, fmt, extra in figures:
        fig, axes = plt.subplots(4, 3, figsize=(12, 9.6), sharex=True)
        items = panels + extra
        for ax, (k, label, c) in zip(axes.flat, items, strict=False):
            ax.fill_between(x.index, x[k], color=c, alpha=0.18, linewidth=0)
            ax.plot(x.index, x[k], color=c, linewidth=1.4)
            ax.set_ylim(0, x[k].max() * 1.08)
            ax.margins(x=0.01)
            ax.set_title(label, fontsize=10.5)
            ax.set_title(
                f"avg {fmt.format(x[k].mean())}", loc="right", fontsize=9, color=SUB
            )
        for ax in axes.flat[len(items) :]:
            ax.set_visible(False)
        for ax in axes.flat[len(items) - 3 : len(items)]:
            ax.tick_params(labelbottom=True)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (AVOID, BUY, BM_COLOR)]
        labels = ["Avoid (flag on)", "Buy (flag on)", "Names with a score"]
        if extra:
            labels[-1] += " / universe"
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        fig.legend(handles, labels, loc="upper center", ncols=3)
        save(fig, name)


def fig_signal_quantiles() -> None:
    """連続値の 2 本と、10 本をまとめたスコアの 5 分位。"""
    q = read("signal_quantiles", header=[0, 1], index_col=0)["excess"]
    f = read("factor_quantiles", header=[0, 1], index_col=0)["excess_ew"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    items = (
        ("⑧ 短期の含み益", q.loc["tax:st_gain"], BUY),
        ("⑩ 同業の予想改訂（2014-05 から）", q.loc["hier:peer_rev3r"], BUY),
        ("10 シグナルの合成", f.loc["10 signals"], COLORS["10 signals"]),
    )
    for ax, (title, v, c) in zip(axes, items, strict=True):
        quantile_bars(ax, v, c)
        ax.set_title(title)
    axes[0].set_ylim(-8, 7)
    axes[0].set_ylabel("Excess return vs EW (%/yr)")
    fig.tight_layout()
    save(fig, "signal_quantiles")


def fig_gics() -> None:
    """⑩の同業を、FactSet Hierarchy の売上構成で決めた版と GICS 産業で決めた版の比較（累積の超過と 5 分位）。"""
    m = read("signal_gics_monthly", index_col=0, parse_dates=True)
    q = read("signal_gics_quantiles", index_col=0)
    stat = read("signal_gics", index_col=0)
    series = {
        "hierarchy": ("Sales mix (FactSet Hierarchy)", BUY),
        "gics": ("GICS industry", "#f47230"),
    }
    panels = {"ew": ("vs EW", "q5_ew"), "sector": ("Within sector", "q5_ew_sec")}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), sharey="row")
    for j, (key, (title, col)) in enumerate(panels.items()):
        top, low = axes[0, j], axes[1, j]
        cum = pd.DataFrame({k: m[f"{k}|{key}"] for k in series}).cumsum() * 100
        cum.index = cum.index + pd.offsets.MonthEnd(1)
        cum = pd.concat(
            [pd.DataFrame(0.0, index=[m.index[0]], columns=cum.columns), cum]
        )
        top.axhline(0, color=SUB, linewidth=0.8)
        for k, (label, c) in series.items():
            top.plot(cum.index, cum[k], color=c, linewidth=2, label=label)
        for k, y in spread(cum.iloc[-1], 9).items():
            top.annotate(
                f"{signed(stat.loc[k, col])}%/yr\n(t {signed(stat.loc[k, col + '_t']).lstrip('+')})",
                (cum.index[-1], y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                annotation_clip=False,
            )
        top.set_title(f"Top 20%, {title[0].lower() + title[1:]}")
        top.margins(x=0.01)
        top.grid(axis="x", visible=False)
        low.axhline(0, color=SUB, linewidth=0.8)
        for i, (k, (_, c)) in enumerate(series.items()):
            ys = q.loc[f"{k}|{key}", Q_COLS].to_numpy(dtype=float)
            xs = np.arange(len(Q_COLS)) + (i - 0.5) * 0.4
            low.bar(xs, ys, 0.37, color=c)
            for x, y in zip(xs, ys, strict=True):
                low.annotate(
                    signed(y),
                    (x, y),
                    xytext=(0, 3 if y >= 0 else -3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if y >= 0 else "top",
                    fontsize=8.5,
                )
        low.set_xticks(range(len(Q_COLS)), [c.upper() for c in Q_COLS])
        low.set_title(f"Quintiles, {title[0].lower() + title[1:]}")
        low.grid(axis="x", visible=False)
        low.margins(y=0.12)
    axes[0, 0].set_ylabel("Cumulative excess return (%)")
    axes[1, 0].set_ylabel("Excess return (%/yr)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.955), w_pad=2, h_pad=2)
    fig.legend(handles, labels, loc="upper center", ncol=2)
    save(fig, "signal_gics")


def main() -> None:
    """すべての図を描く。"""
    for f in (
        fig_ic,
        fig_quantiles,
        fig_quantiles_ts,
        fig_cum_ic,
        fig_decay,
        fig_corr,
        fig_market_parts,
        fig_cgo_sides,
        fig_sleeve_parts,
        fig_growth,
        fig_signals,
        fig_signal_counts,
        fig_signal_quantiles,
        fig_gics,
    ):
        f()
    print(sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
