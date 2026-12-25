"""共有資料の 6 本目（最適化 = bax の結果）の表と図を作る。

数字は ``bax_export/output/`` の評価（:mod:`auto_research_india.bax_export` の ``eval_elements``・``eval_rot``・``eval_te``・
``eval_rsk``・``eval_final``・``brinson``・``holdings``）をそのまま使い、スコアの名前を資料の名前（:data:`NAMES`）に直してまとめる。

制約の調整（TE・スタイル・回転率）は、最初の設定（:data:`START_SETTING`）から 1 つずつ動かしたもの。

出力:

- ``docs/share/data/``: ``bax_summary.csv``（期間 × 版の指標）、``bax_diff.csv``（スコアどうしの差）、``bax_sweep_diff.csv``
  （最初の設定との差）、``bax_attribution.csv``・``bax_attribution_yearly.csv``（要因分解）、``bax_exposures.csv``（スタイルと業種の傾き）、
  ``bax_monthly.csv``（月次の超過）、``bax_size.csv``（Size の傾きの推移）、``bax_groups.csv``（国営企業などの持ち高）、
  ``bax_constraints.csv``（制約に当たる頻度）、``bax_overlap.csv``・``bax_corr.csv``（保有の重なりと、超過の相関）、
  ``bax_compare_monthly.csv``・``bax_compare_yearly.csv``（設定やスコアの形を変えた版の、月次と年ごとの超過）、
  ``bax_brinson_totals.csv``・``bax_brinson_groups.csv``・``bax_brinson_yearly.csv``（GICS とサイズの Brinson 型の要因分解）、
  ``bax_holdings.csv``（``india`` の保有銘柄数とウェイト。月末 × セクター × サイズ）・``bax_holdings_yearly.csv``（年末の銘柄数）・
  ``bax_holdings_mean.csv``（期間ごとの平均）
- ``docs/share/fig/``: ``bax_*.png``

実行: ``uv run python -m auto_research_india.share.bax``（数秒）
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from auto_research_india.bax_export.eval_bax import OUT, PERIODS, paired_diff
from auto_research_india.share.build import OUT_DIR
from auto_research_india.share.figures import (
    COLORS,
    GRID,
    INK,
    SUB,
    read,
    save,
    signed,
    spread,
)

#: スコアのファイル名 → 資料での名前
NAMES: dict[str, str] = {
    "comp_ew": "india-old",
    "two_axis_s_r3": "india",
    "sleeve_d": "fundamentals",
    "sleeve_a_fill": "revisions",
    "sleeve_b": "market",
    "axis_s_r3": "10 signals",
    "axis_bs_r3": "market-v2",
    "two_axis_s_r3_q5": "india (5 bins)",
}
MAIN: tuple[str, str] = ("india-old", "india")
ELEMENTS: tuple[str, ...] = (
    "fundamentals",
    "revisions",
    "market",
    "10 signals",
    "market-v2",
)
#: 最初の設定: 推定 TE の上限（%）、スタイルの制約（±σ）、回転率の上限（%/月、片道）
START_SETTING: dict[str, int] = {"te_cap": 5, "style_bound": 2, "rot_cap": 15}
#: 最終の設定
FINAL_SETTING: dict[str, int] = {"te_cap": 5, "style_bound": 1, "rot_cap": 5}
#: 制約の調整 → （評価の出力の接頭辞、その出力での列名、動かす設定）
SWEEPS: dict[str, tuple[str, str, str]] = {
    "turnover": ("rot", "rot_cap", "rot_cap"),
    "te": ("te", "te_cap", "te_cap"),
    "style": ("rsk", "bound", "style_bound"),
}
PERIOD_LABELS: dict[str, str] = {
    "all": "2013-01 to 2026-07",
    "dev": "2013-01 to 2022-01",
    "holdout": "2022-02 to 2026-07",
}
#: 要因 → 見出しと色
FACTOR_COLORS: dict[str, tuple[str, str]] = {
    "specific": ("Specific", "#2f5fa3"),
    "Style": ("Style", "#00a39a"),
    "Industry": ("Industry", "#e08a00"),
    "Country": ("Country", "#b8b8b8"),
}
Y_EXCESS: str = "Excess return vs BM (%/yr)"
#: 比べ方 → （見出し、版の名前（緩い順・小さい順）→ 色）。設定の比較は 1 色の濃淡、スコアの形の比較は別の色
COMPARISONS: dict[str, tuple[str, dict[str, str]]] = {
    "turnover": (
        "Turnover cap (per month)",
        {"15%": "#84b9f3", "10%": "#338ced", "7%": "#1b64be", "5%": "#0e3d7e"},
    ),
    "te": (
        "Predicted TE cap",
        {"3%": "#84b9f3", "5%": "#257de0", "7%": "#0e3d7e"},
    ),
    "style": ("Style bound", {"±2σ": "#84b9f3", "±1σ": "#0e3d7e"}),
    "bins": ("Score", {"continuous": COLORS["india"], "5 bins": "#e08a00"}),
}
#: Brinson の効果 → 見出しと色（サイズ → サイズの中のセクター → 銘柄選択）
EFFECT_COLORS: dict[str, tuple[str, str]] = {
    "selection": ("Stock selection", "#2f5fa3"),
    "allocation": ("Size allocation", "#00a39a"),
    "inner_allocation": ("Sector allocation (within size)", "#e08a00"),
}

#: サイズの色（大型ほど濃い）
SIZE_COLORS: dict[str, str] = {
    "Large": "#4a2fb8",
    "Mid": "#8f78ea",
    "Small": "#b8abf0",
}
#: 保有銘柄数を平均する期間（保有の月末）。2022 年 1 月のリターンは 2021-12 末の保有から出るので、ここで分ける
HOLD_PERIODS: dict[str, tuple[str, str]] = {
    "all": ("2012-12-31", "2026-07-31"),
    "to_2021_12": ("2012-12-31", "2021-12-31"),
    "from_2022_01": ("2022-01-31", "2026-07-31"),
}


def rename_scores(x: pd.DataFrame) -> pd.DataFrame:
    """``score`` 列を資料の名前に直し、列名を ``name`` にする。

    Args:
        x (pd.DataFrame): ``score`` 列のある表。

    Returns:
        pd.DataFrame: 新しい表。知らないスコアがあれば ``KeyError``。

    Examples:
        >>> rename_scores(pd.DataFrame({"score": ["comp_ew"], "net": [5.1]}))["name"].tolist()
        ['india-old']
    """
    return x.assign(score=[NAMES[s] for s in x["score"]]).rename(
        columns={"score": "name"}
    )


def sweep_summary() -> pd.DataFrame:
    """最終の設定・要素ごと・制約の調整の指標を、1 つの縦長の表にまとめる。

    Returns:
        pd.DataFrame: ``sweep``（``final``・``turnover``・``te``・``style``）、``name``、3 つの設定、``period``、各指標。

    Examples:
        >>> sweep_summary().query("sweep == 'te'")["te_cap"].unique()  # doctest: +SKIP
    """
    out = [
        rename_scores(pd.read_csv(OUT / "elem_summary.csv")).assign(
            sweep="final", **FINAL_SETTING
        )
    ]
    for sweep, (prefix, column, key) in SWEEPS.items():
        x = rename_scores(pd.read_csv(OUT / f"{prefix}_summary.csv"))
        x = x.rename(columns={column: key})
        fixed = {k: v for k, v in START_SETTING.items() if k != key}
        out.append(x.assign(sweep=sweep, **fixed))
    head = ["sweep", "name", *START_SETTING, "period"]
    t = pd.concat(out, ignore_index=True)
    return t[head + [c for c in t.columns if c not in head]]


def sweep_diff() -> pd.DataFrame:
    """制約を動かした版と、最初の設定の版の、同じ月どうしの差。

    Returns:
        pd.DataFrame: ``sweep``・``name``・``setting``（動かした値）・``period``・``kind`` と、``diff``（%/年）・``t``・``win``・``n``。

    Examples:
        >>> sweep_diff().query("sweep == 'turnover' and setting == 5")  # doctest: +SKIP
    """
    rows = []
    for sweep, (prefix, _, key) in SWEEPS.items():
        m = pd.read_csv(
            OUT / f"{prefix}_monthly.csv", header=[0, 1], index_col=0, parse_dates=True
        )
        start = START_SETTING[key]
        for col in m.columns.levels[0]:
            score, value = col.rsplit("|", 1)
            if int(value) == start:
                continue
            for p, (a, b) in PERIODS.items():
                for kind in ("gross", "net", "after_tax"):
                    d = paired_diff(
                        m[col, kind].loc[a:b], m[f"{score}|{start}", kind].loc[a:b]
                    )
                    rows.append(
                        {
                            "sweep": sweep,
                            "name": NAMES[score],
                            "setting": int(value),
                            "period": p,
                            "kind": kind,
                            **d,
                        }
                    )
    return pd.DataFrame(rows)


def compare_monthly() -> pd.DataFrame:
    """設定やスコアの形を変えた版の月次の超過を、1 つの表に並べる。

    Returns:
        pd.DataFrame: リターン月 × ``比べ方|名前|版|税``（例 ``turnover|india|15%|net``、小数）。

    Examples:
        >>> compare_monthly().filter(like="bins|").columns.tolist()  # doctest: +SKIP
    """
    label = {"turnover": "{}%", "te": "{}%", "style": "±{}σ"}
    out = {}
    for sweep, (prefix, _, _) in SWEEPS.items():
        m = pd.read_csv(
            OUT / f"{prefix}_monthly.csv", header=[0, 1], index_col=0, parse_dates=True
        )
        for col, kind in m.columns:
            score, value = col.rsplit("|", 1)
            if kind != "gross":
                key = (sweep, NAMES[score], label[sweep].format(value), kind)
                out["|".join(key)] = m[col, kind]
    m = pd.read_csv(
        OUT / "elem_monthly.csv", header=[0, 1], index_col=0, parse_dates=True
    )
    for score, version in {
        "two_axis_s_r3": "continuous",
        "two_axis_s_r3_q5": "5 bins",
    }.items():
        for kind in ("net", "after_tax"):
            out[f"bins|india|{version}|{kind}"] = m[score, kind]
    return pd.DataFrame(out)


def yearly_sum(m: pd.DataFrame, min_months: int = 6) -> pd.DataFrame:
    """月次の超過を年ごとに足す。値のある月が ``min_months`` に満たない年は欠損にする。

    税後は最初の 12 か月（2013-11 まで）を除くので、1 か月しかない 2013 年を出さないため。

    Args:
        m (pd.DataFrame): リターン月 × 版（小数）。
        min_months (int): 必要な月数。

    Returns:
        pd.DataFrame: 年 × 版（%）。

    Examples:
        >>> i = pd.date_range("2020-12-31", periods=13, freq="M")
        >>> yearly_sum(pd.DataFrame({"a": 0.01}, index=i))["a"].round(6).tolist()
        [nan, 12.0]
    """
    return m.groupby(m.index.year).sum(min_count=min_months) * 100


def brinson_tables() -> dict[str, pd.DataFrame]:
    """Brinson 型の要因分解を、資料の名前に直してまとめる。

    Returns:
        dict[str, pd.DataFrame]: ``bax_brinson_totals``（効果の合計と t。``india - india-old`` は同じ月どうしの差）、
        ``bax_brinson_groups``（区分ごと）、``bax_brinson_yearly``（サイズ → セクター → 銘柄選択の、年ごとの寄与）、
        ``bax_brinson_barra``（各効果の振れが、Barra の分解のどこに入っているか）。

    Examples:
        >>> brinson_tables()["bax_brinson_totals"]["scheme"].unique()  # doctest: +SKIP
    """
    m = pd.read_csv(
        OUT / "brinson_monthly.csv", header=[0, 1, 2], index_col=0, parse_dates=True
    )
    old, new = ({v: k for k, v in NAMES.items()}[n] for n in MAIN)
    rows = []
    for scheme, effect in dict.fromkeys(c[1:] for c in m.columns):
        for p, (a, b) in PERIODS.items():
            d = paired_diff(
                m[new, scheme, effect].loc[a:b], m[old, scheme, effect].loc[a:b]
            )
            rows.append(
                {
                    "name": "india - india-old",
                    "scheme": scheme,
                    "period": p,
                    "effect": effect,
                    "ann": d["diff"],
                    "t": d["t"],
                }
            )
    totals = rename_scores(pd.read_csv(OUT / "brinson_totals.csv"))
    yearly = {}
    for score in (old, new):
        for effect in (*EFFECT_COLORS, "excess_gross"):
            yearly[NAMES[score], effect] = m[score, "size_gics", effect]
    y = yearly_sum(pd.DataFrame(yearly)).stack(level=0).rename_axis(["year", "name"])
    return {
        "bax_brinson_totals": pd.concat(
            [totals, pd.DataFrame(rows)], ignore_index=True
        ),
        "bax_brinson_groups": rename_scores(pd.read_csv(OUT / "brinson_groups.csv")),
        "bax_brinson_yearly": y.reset_index(),
        "bax_brinson_barra": rename_scores(pd.read_csv(OUT / "brinson_vs_barra.csv")),
    }


def group_means() -> pd.DataFrame:
    """国営企業・大口保有 75% 超の持ち高（BM との差、%pt）と、BM に対する寄与（%/年）。

    Returns:
        pd.DataFrame: ``name``・``period`` と、``psu``・``mps`` の平均、``*_contribution``、``psu_max``。

    Examples:
        >>> group_means().query("name == 'india'")  # doctest: +SKIP
    """
    g = pd.read_csv(
        OUT / "elem_groups.csv", header=[0, 1], index_col=0, parse_dates=True
    )
    rows = []
    for s, n in NAMES.items():
        for p, (a, b) in PERIODS.items():
            x = g[s].loc[a:b]
            rows.append(
                {
                    "name": n,
                    "period": p,
                    **{
                        c: x[c].mean() * (1200 if c.endswith("contribution") else 100)
                        for c in x.columns
                    },
                    "psu_max": x["psu"].max() * 100,
                }
            )
    return pd.DataFrame(rows)


def holding_rows(h: pd.DataFrame, value: str) -> pd.DataFrame:
    """月末 × （合計、サイズ、セクター）の表にまとめる。

    Args:
        h (pd.DataFrame): ``date``・``sector``・``size`` と値の列を持つ表（``bax_holdings``）。
        value (str): 足し上げる列（``n_names``・``n_over_10bp``・``weight``）。

    Returns:
        pd.DataFrame: 月末 × ``Total``・サイズ・セクター（元の表の並び順）。

    Examples:
        >>> h = pd.DataFrame({"date": ["d"] * 2, "sector": ["Energy", "Utilities"], "size": ["Large"] * 2, "n_names": [2, 3]})
        >>> holding_rows(h, "n_names").iloc[0].to_dict()
        {'Total': 5, 'Large': 5, 'Energy': 2, 'Utilities': 3}
    """
    parts = [h.groupby("date")[value].sum().rename("Total").to_frame()]
    for k in ("size", "sector"):
        x = h.pivot_table(index="date", columns=k, values=value, aggfunc="sum")
        parts.append(x[list(h[k].unique())])
    return pd.concat(parts, axis=1)


def holding_tables() -> dict[str, pd.DataFrame]:
    """``india`` の保有銘柄数の推移（月次）、年末の値、期間ごとの平均。

    Returns:
        dict[str, pd.DataFrame]: ``bax_holdings``（月末 × セクター × サイズ）、``bax_holdings_yearly``（区分 × 年末の銘柄数。最後の年は
        最後の月末）、``bax_holdings_mean``（区分 × 期間の平均の銘柄数 ``n_*`` とウェイト ``w_*``（%）、直近の値 ``*_last``）。

    Examples:
        >>> holding_tables()["bax_holdings_yearly"].loc["Total"]  # doctest: +SKIP
    """
    h = pd.read_csv(OUT / "hold_counts.csv", parse_dates=["date"])
    n, w = holding_rows(h, "n_names"), holding_rows(h, "weight") * 100
    mean = {}
    for k, (lo, hi) in HOLD_PERIODS.items():
        mean[f"n_{k}"], mean[f"w_{k}"] = n.loc[lo:hi].mean(), w.loc[lo:hi].mean()
    mean |= {"n_last": n.iloc[-1], "w_last": w.iloc[-1]}
    return {
        "bax_holdings": h,
        "bax_holdings_yearly": n.groupby(n.index.year).last().T.rename_axis("group"),
        "bax_holdings_mean": pd.DataFrame(mean).rename_axis("group"),
    }


def tables() -> dict[str, pd.DataFrame]:
    """資料に使う表をまとめる。

    Returns:
        dict[str, pd.DataFrame]: ファイル名（拡張子なし）→ 表。

    Examples:
        >>> tables()["bax_summary"].shape  # doctest: +SKIP
    """
    pairs = {
        "r3 - comp_ew": "india - india-old",
        "axis_bs - sleeve_b": "market-v2 - market",
        "q5 - r3": "india (5 bins) - india",
        **{f"r3 - {s}": f"india - {n}" for s, n in NAMES.items() if n in ELEMENTS},
    }
    # india-old に最も有利だった設定（スタイル ±2σ・回転率 10%/月）との差は、eval_final の出力から取る
    best = "r3 最終（±1σ・5%） − comp_ew 最良（±2σ・10%）"
    pairs[best] = "india - india-old (best setting)"
    final = pd.read_csv(OUT / "final_diff.csv")
    diff = pd.concat(
        [pd.read_csv(OUT / "elem_diff.csv"), final[final["pair"] == best]],
        ignore_index=True,
    )
    yearly = pd.read_csv(OUT / "elem_attribution_yearly.csv")
    monthly = pd.read_csv(OUT / "elem_monthly.csv", header=[0, 1], index_col=0)
    size = pd.read_csv(OUT / "rsk_size.csv", index_col=0)
    size.columns = [
        f"{NAMES[s]}|{b}" for s, b in (c.rsplit("|", 1) for c in size.columns)
    ]
    out = {
        "bax_summary": sweep_summary(),
        "bax_diff": diff.assign(pair=[pairs[p] for p in diff["pair"]]),
        "bax_sweep_diff": sweep_diff(),
        "bax_attribution": rename_scores(pd.read_csv(OUT / "elem_attribution.csv")),
        "bax_attribution_yearly": rename_scores(yearly),
        "bax_exposures": rename_scores(pd.read_csv(OUT / "elem_exposures.csv")),
        "bax_constraints": rename_scores(pd.read_csv(OUT / "elem_constraints.csv")),
        "bax_groups": group_means(),
        "bax_monthly": monthly.rename(columns=NAMES, level=0),
        "bax_size": size,
        "bax_compare_monthly": compare_monthly(),
        **brinson_tables(),
        **holding_tables(),
    }
    out["bax_compare_yearly"] = yearly_sum(out["bax_compare_monthly"])
    for k in ("overlap", "corr"):
        x = pd.read_csv(OUT / f"elem_{k}.csv", index_col=0)
        out[f"bax_{k}"] = x.rename(index=NAMES, columns=NAMES)
    return out


def read_monthly() -> pd.DataFrame:
    """月次の超過（列 = 名前 × ``gross``・``net``・``after_tax``、小数）を読む。

    Returns:
        pd.DataFrame: リターン月 × 列。
    """
    return read("bax_monthly", header=[0, 1], index_col=0, parse_dates=True)


def line_ends(ax: plt.Axes, cum: pd.DataFrame, gap: float, names: bool = True) -> None:
    """累積の線の右端に、名前と最後の値を書く（重ならないようにずらす）。

    Args:
        ax (plt.Axes): 描く先。
        cum (pd.DataFrame): 日付 × 名前の累積（%）。
        gap (float): ラベルの最小の間隔（縦軸の単位）。
        names (bool): 値の前に名前も書くか。
    """
    ends = cum.iloc[-1]
    for n, y in spread(ends, gap).items():
        ax.annotate(
            f"{n} {signed(ends[n], 0)}" if names else signed(ends[n], 0),
            (cum.index[-1], y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            annotation_clip=False,
        )


def bar_labels(
    ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, size: float = 8.0, plus: bool = True
) -> None:
    """棒の先に値を書く。

    Args:
        ax (plt.Axes): 描く先。
        xs (np.ndarray): 棒の位置。
        ys (np.ndarray): 棒の高さ。
        size (float): 文字の大きさ。
        plus (bool): プラスの値にも符号を付けるか（棒が細いときは外して重なりを防ぐ）。
    """
    for x, y in zip(xs, ys, strict=True):
        ax.annotate(
            signed(y) if plus else signed(y).lstrip("+"),
            (x, y),
            xytext=(0, 3 if y >= 0 else -3),
            textcoords="offset points",
            ha="center",
            va="bottom" if y >= 0 else "top",
            fontsize=size,
        )


def mark_2022(ax: plt.Axes) -> None:
    """設定を選ぶときに使っていない期間（2022-02〜）の始まりに線を引く。

    Args:
        ax (plt.Axes): 描く先（横軸は日付）。
    """
    ax.axvline(pd.Timestamp("2022-01-31"), color=SUB, linewidth=0.9, linestyle=":")


def fig_main_cum() -> None:
    """主結果: BM に対する累積の超過（コスト後・税後）。"""
    m = read_monthly()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True)
    for ax, (kind, title) in zip(
        axes,
        {"net": "After cost", "after_tax": "After cost and tax"}.items(),
        strict=True,
    ):
        c = pd.DataFrame({n: m[n, kind].dropna().cumsum() * 100 for n in MAIN})
        ax.axhline(0, color=SUB, linewidth=0.8)
        mark_2022(ax)
        for n in MAIN:
            ax.plot(c.index, c[n], color=COLORS[n])
        line_ends(ax, c, 5.0)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Cumulative excess vs BM (%)")
    fig.tight_layout(w_pad=3)
    save(fig, "bax_main_cum")


def fig_main_yearly() -> None:
    """主結果: 年ごとの超過（コスト後）。"""
    x = read_monthly().xs("net", axis=1, level=1)[list(MAIN)]
    y = x.groupby(x.index.year).sum() * 100
    fig, ax = plt.subplots(figsize=(11.6, 3.7))
    pos = np.arange(len(y))
    for i, n in enumerate(MAIN):
        at = pos + (i - 0.5) * 0.42
        ax.bar(at, y[n], 0.4, color=COLORS[n], label=n)
        bar_labels(ax, at, y[n].to_numpy(), 7.8, plus=False)
    ax.axhline(0, color=SUB, linewidth=0.8)
    year_axis(ax, y.index)
    ax.set_ylabel("Excess return vs BM (%)")
    ax.margins(y=0.12)
    ax.legend(loc="upper right", ncol=2)
    save(fig, "bax_main_yearly")


def contributions(a: pd.DataFrame, cost: float) -> pd.Series:
    """要因ごとの寄与を、足すとコスト後の超過になる形に並べる。

    Args:
        a (pd.DataFrame): 1 本・1 期間の ``bax_attribution``（``group`` と ``ann``、%/年）。
        cost (float): 取引コスト（%/年、正の値）。

    Returns:
        pd.Series: 見出し → 寄与（%/年）。最後が合計。

    Examples:
        >>> a = pd.DataFrame({"group": ["Style", "Industry", "Country", "specific", "style_momentum", "style_size"],
        ...                   "ann": [2.0, 0.5, 0.0, 4.0, 2.2, -0.5]})
        >>> c = contributions(a, 0.5)
        >>> round(c["Other styles"], 1), round(c["Total"], 1)
        (0.3, 6.0)
    """
    v = a.set_index("group")["ann"]
    c = pd.Series(
        {
            "Specific": v["specific"],
            "Momentum": v["style_momentum"],
            "Size": v["style_size"],
            "Other styles": v["Style"] - v["style_momentum"] - v["style_size"],
            "Industry": v["Industry"],
            "Country": v["Country"],
            "Cost": -cost,
        }
    )
    c["Total"] = c.sum()
    return c


def fig_main_attribution() -> None:
    """主結果: 超過の要因分解（全期間の年率と、年ごと）。"""
    a, s = read("bax_attribution"), read("bax_summary")
    fig, ax = plt.subplots(figsize=(11.6, 3.9))
    for i, n in enumerate(MAIN):
        cost = s.query("sweep == 'final' and period == 'all' and name == @n")["cost"]
        c = contributions(
            a.query("name == @n and period == 'all'"), float(cost.iloc[0])
        )
        at = np.arange(len(c)) + (i - 0.5) * 0.4
        ax.bar(at, c, 0.38, color=COLORS[n], label=n)
        bar_labels(ax, at, c.to_numpy(), 8.5)
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.axvline(len(c) - 1.5, color=GRID, linewidth=1.2)
    ticks = [*c.index[1:-1], "Total\n(after cost)"]
    ax.set_xticks(range(len(c)), [c.index[0], *ticks])
    ax.set_ylabel(Y_EXCESS)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.1)
    ax.legend(loc="upper center", ncol=2)
    save(fig, "bax_main_attribution")

    fig_stacked_years(
        read("bax_attribution_yearly").set_index(["name", "year"]),
        FACTOR_COLORS,
        "bax_main_attribution_yearly",
    )


def fig_stacked_years(
    y: pd.DataFrame, parts: dict[str, tuple[str, str]], name: str
) -> None:
    """年ごとの寄与を、プラスは上、マイナスは下に積んだ棒で描く（上が india-old、下が india）。

    Args:
        y (pd.DataFrame): （名前, 年）× 寄与（%）。``excess_gross`` に合計。
        parts (dict[str, tuple[str, str]]): 列名 → 見出しと色。
        name (str): 図のファイル名（拡張子なし）。
    """
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 6.4), sharex=True, sharey=True)
    for ax, n in zip(axes, MAIN, strict=True):
        d = y.loc[n].sort_index()
        pos = np.arange(len(d))
        up, down = np.zeros(len(d)), np.zeros(len(d))
        for g, (label, color) in parts.items():
            v = d[g].to_numpy()
            base = np.where(v >= 0, up, down)
            ax.bar(
                pos, v, 0.62, bottom=base, color=color, label=label, edgecolor="white"
            )
            up, down = up + np.clip(v, 0, None), down + np.clip(v, None, 0)
        total = d["excess_gross"].to_numpy()
        ax.plot(pos, total, "o", color=INK, markersize=5.5, label="Total", zorder=5)
        for x0, t, h in zip(pos, total, up, strict=True):
            ax.annotate(
                signed(t),
                (x0, max(h, t)),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )
        ax.axhline(0, color=SUB, linewidth=0.8)
        ax.set_title(n)
        ax.set_ylabel("Excess vs BM (%)")
        ax.margins(y=0.1)
        year_axis(ax, d.index)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, name)


def year_axis(ax: plt.Axes, years: pd.Index) -> None:
    """横軸に年を書き、2022 年の前に線を引く。

    Args:
        ax (plt.Axes): 描く先（棒の位置は 0, 1, 2, …）。
        years (pd.Index): 年。
    """
    ax.axvline(list(years).index(2022) - 0.5, color=SUB, linewidth=0.9, linestyle=":")
    ax.set_xticks(
        range(len(years)), [str(k) if k != 2026 else "2026\n(to Jul)" for k in years]
    )
    ax.grid(axis="x", visible=False)


def compare_columns(m: pd.DataFrame, key: str, name: str, kind: str) -> pd.DataFrame:
    """比較の表から、1 つのスコア・1 つの税の扱いの列を、版の順に取り出す。

    Args:
        m (pd.DataFrame): :func:`compare_monthly` の形の表。
        key (str): :data:`COMPARISONS` のキー。
        name (str): スコアの名前（``india`` など）。
        kind (str): ``net`` か ``after_tax``。

    Returns:
        pd.DataFrame: 行はそのまま、列は版の名前。

    Examples:
        >>> m = pd.DataFrame({"style|india|±1σ|net": [1.0], "style|india|±2σ|net": [2.0]})
        >>> compare_columns(m, "style", "india", "net").columns.tolist()
        ['±2σ', '±1σ']
    """
    return pd.DataFrame({v: m[f"{key}|{name}|{v}|{kind}"] for v in COMPARISONS[key][1]})


def fig_compare() -> None:
    """設定やスコアの形を変えた版の、累積の超過と、年ごとの超過（主結果と同じ描き方）。"""
    m = read("bax_compare_monthly", index_col=0, parse_dates=True)
    y = read("bax_compare_yearly", index_col=0)
    kinds = {"net": "After cost", "after_tax": "After cost and tax"}
    for key, (title, colors) in COMPARISONS.items():
        names = ["india"] if key == "bins" else ["india", "india-old"]
        fig, axes = plt.subplots(
            len(names),
            2,
            figsize=(11.6, 0.5 + 3.5 * len(names)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for row, n in zip(axes, names, strict=True):
            for ax, (kind, label) in zip(row, kinds.items(), strict=True):
                c = compare_columns(m, key, n, kind).dropna().cumsum() * 100
                ax.axhline(0, color=SUB, linewidth=0.8)
                mark_2022(ax)
                for v, color in colors.items():
                    ax.plot(c.index, c[v], color=color, linewidth=1.7, label=v)
                line_ends(ax, c, 6.5)
                ax.set_title(f"{n}: {label.lower()}")
                ax.grid(axis="x", visible=False)
            row[0].set_ylabel("Cumulative excess vs BM (%)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            title=title,
            title_fontsize=9.5,
        )
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()), w_pad=3)
        save(fig, f"bax_{key}_cum")

        # 回転率は税後で選んだので、税後の年ごとの図も描く
        for kind in kinds if key == "turnover" else ["net"]:
            fig, axes = plt.subplots(
                len(names),
                1,
                figsize=(11.6, 0.7 + 3.0 * len(names)),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            for ax, n in zip(axes[:, 0], names, strict=True):
                d = compare_columns(y, key, n, kind).dropna()
                width = 0.84 / len(colors)
                for i, (v, color) in enumerate(colors.items()):
                    at = np.arange(len(d)) + (i - (len(colors) - 1) / 2) * width
                    ax.bar(at, d[v], width * 0.94, color=color, label=v)
                    year_labels(ax, at, d[v].to_numpy(), upright=len(colors) < 3)
                ax.axhline(0, color=SUB, linewidth=0.8)
                year_axis(ax, d.index)
                ax.set_title(n)
                ax.set_ylabel("Excess return vs BM (%)")
                ax.margins(x=0.01, y=0.2)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=len(labels),
                title=f"{title}, {kinds[kind].lower()}",
                title_fontsize=9.5,
            )
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
            tail = "" if kind == "net" else "_after_tax"
            save(fig, f"bax_{key}_yearly{tail}")


def year_labels(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, upright: bool) -> None:
    """年ごとの細い棒の先に値を書く。棒が 3 本以上の年は縦書きにして重なりを防ぐ。

    Args:
        ax (plt.Axes): 描く先。
        xs (np.ndarray): 棒の位置。
        ys (np.ndarray): 棒の高さ。
        upright (bool): 横書きにするか。
    """
    if upright:
        bar_labels(ax, xs, ys, 7.8, plus=False)
        return
    for x, v in zip(xs, ys, strict=True):
        ax.annotate(
            signed(v).lstrip("+"),
            (x, v),
            xytext=(0, 3 if v >= 0 else -3),
            textcoords="offset points",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=6.8,
            rotation=90,
        )


def fig_brinson() -> None:
    """主結果: GICS 別・サイズ別の配分効果と銘柄選択効果、入れ子の分解の年ごとの寄与。"""
    g = read("bax_brinson_groups").query("period == 'all'")
    t = read("bax_brinson_totals").query("period == 'all'")
    for scheme, height in {"gics": 5.6, "size": 2.7}.items():
        fig, axes = plt.subplots(1, 2, figsize=(11.6, height), sharey=True, sharex=True)
        x = g.query("scheme == @scheme")
        order = list(x.query("name == 'india'")["group"])
        for ax, (effect, title) in zip(
            axes,
            {"allocation": "Allocation", "selection": "Stock selection"}.items(),
            strict=True,
        ):
            for i, n in enumerate(MAIN):
                v = x.query("name == @n").set_index("group")[effect].reindex(order)
                total = t.query(
                    "scheme == @scheme and name == @n and effect == @effect"
                )["ann"]
                v = np.append(v.to_numpy(), float(total.iloc[0]))
                at = np.arange(len(v)) + (0.5 - i) * -0.4
                ax.barh(at, v, 0.37, color=COLORS[n], label=n)
                for y0, w in zip(at, v, strict=True):
                    ax.annotate(
                        signed(w),
                        (w, y0),
                        xytext=(3 if w >= 0 else -3, 0),
                        textcoords="offset points",
                        ha="left" if w >= 0 else "right",
                        va="center",
                        fontsize=8,
                    )
            ax.axvline(0, color=SUB, linewidth=0.8)
            ax.axhline(len(order) - 0.5, color=GRID, linewidth=1.2)
            ax.set_yticks(range(len(order) + 1), [*order, "Total"])
            ax.set_title(title)
            ax.set_xlabel("Contribution to excess return (%/yr, before cost)")
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.1)
        axes[0].invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / height), w_pad=2)
        save(fig, f"bax_brinson_{scheme}")
    fig_stacked_years(
        read("bax_brinson_yearly").set_index(["name", "year"]),
        EFFECT_COLORS,
        "bax_brinson_yearly",
    )


def fig_main_exposures() -> None:
    """主結果: スタイルと業種の傾き（BM との差、全期間の平均）。"""
    e = read("bax_exposures").query("period == 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6))
    for ax, kind, scale, label in (
        (axes[0], "style", 1.0, "Style exposure vs BM (σ)"),
        (axes[1], "industry", 100.0, "Industry weight vs BM (%pt)"),
    ):
        d = e[e["kind"] == kind].pivot(index="factor", columns="name", values="mean")
        d = d[list(MAIN)] * scale
        if kind == "industry":
            d = d.loc[d["india"].abs().sort_values(ascending=False).index[:14]]
        d = d.sort_values("india")
        pos = np.arange(len(d))
        for i, n in enumerate(MAIN):
            ax.barh(pos + (i - 0.5) * 0.4, d[n], 0.38, color=COLORS[n], label=n)
        ax.axvline(0, color=SUB, linewidth=0.8)
        ax.set_yticks(pos, d.index, fontsize=8.5)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=2.5)
    save(fig, "bax_main_exposures")


def fig_elements() -> None:
    """要素ごとの最適化: 期間別の超過と、累積の推移。"""
    s = read("bax_summary").query("sweep == 'final'").set_index(["name", "period"])
    order = [*ELEMENTS, *MAIN]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), sharey=True)
    for ax, (kind, title) in zip(
        axes,
        {"net": "After cost", "after_tax": "After cost and tax"}.items(),
        strict=True,
    ):
        for i, (p, alpha) in enumerate({"dev": 1.0, "holdout": 0.45}.items()):
            y = np.array([s.loc[(n, p), kind] for n in order])
            at = np.arange(len(order)) + (i - 0.5) * 0.42
            ax.bar(at, y, 0.4, color=[COLORS[n] for n in order], alpha=alpha)
            bar_labels(ax, at, y, 8)
        ax.axvline(len(ELEMENTS) - 0.5, color=GRID, linewidth=1.2)
        ax.set_xticks(range(len(order)), order, fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(Y_EXCESS)
    axes[0].margins(y=0.1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SUB, alpha=a) for a in (1.0, 0.45)]
    fig.legend(
        handles,
        [PERIOD_LABELS["dev"], PERIOD_LABELS["holdout"]],
        loc="upper center",
        ncol=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2)
    save(fig, "bax_elements")

    m = read_monthly().xs("net", axis=1, level=1)
    names = [*ELEMENTS, "india"]
    c = m[names].cumsum() * 100
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.axhline(0, color=SUB, linewidth=0.8)
    mark_2022(ax)
    for n in names:
        ax.plot(c.index, c[n], color=COLORS[n], linewidth=2.6 if n == "india" else 1.7)
    line_ends(ax, c, 5.5)
    ax.set_ylabel("Cumulative excess vs BM (%)")
    ax.grid(axis="x", visible=False)
    save(fig, "bax_elements_cum")


def fig_turnover() -> None:
    """回転率の上限を変えた結果（期間別、コスト後と税後）。"""
    s = read("bax_summary").query("sweep == 'turnover'")
    caps = sorted(s["rot_cap"].unique(), reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True)
    for ax, (kind, title) in zip(
        axes,
        {"net": "After cost", "after_tax": "After cost and tax"}.items(),
        strict=True,
    ):
        for n in MAIN:
            for p, style in {"dev": "-", "holdout": "--"}.items():
                y = s.query("name == @n and period == @p").set_index("rot_cap")[kind]
                ax.plot(
                    range(len(caps)),
                    y.reindex(caps),
                    style,
                    marker="o",
                    markersize=5,
                    color=COLORS[n],
                    label=f"{n}, {PERIOD_LABELS[p]}",
                )
        ax.set_xticks(range(len(caps)), [f"{c}%" for c in caps])
        ax.set_xlabel("Turnover cap (one-way, per month)")
        ax.set_title(title)
        ax.set_ylim(0, 8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(Y_EXCESS)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, fontsize=9, handlelength=4.2
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=2)
    save(fig, "bax_turnover")


def fig_te() -> None:
    """推定 TE の上限を変えた結果（実現 TE と税後の超過）。"""
    s = read("bax_summary").query("sweep == 'te'")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), sharex=True, sharey=True)
    for ax, (p, title) in zip(axes, PERIOD_LABELS.items(), strict=True):
        d = {
            n: s.query("name == @n and period == @p").set_index("te_cap").sort_index()
            for n in MAIN
        }
        for n, other in zip(MAIN, MAIN[::-1], strict=True):
            ax.plot(d[n]["te"], d[n]["after_tax"], "o-", color=COLORS[n], label=n)
            for cap, x, y in d[n][["te", "after_tax"]].itertuples():
                # 同じ上限の 2 点のうち、高い方のラベルを上、低い方を下に置く
                up = y >= d[other].loc[cap, "after_tax"]
                ax.annotate(
                    f"{cap}%",
                    (x, y),
                    xytext=(0, 7 if up else -7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if up else "top",
                    fontsize=8.5,
                )
        ax.axhline(0, color=SUB, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Realized tracking error (%/yr)")
        ax.margins(x=0.08, y=0.14)
    axes[0].set_ylabel("Excess after cost and tax (%/yr)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    save(fig, "bax_te")


def fig_style_bound() -> None:
    """スタイルの制約を ±2σ から ±1σ に絞ったときの、Size の傾きの推移。"""
    d = read("bax_size", index_col=0, parse_dates=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.7), sharey=True)
    for ax, n in zip(axes, MAIN, strict=True):
        ax.axhline(-1, color="#ec4647", linewidth=1, linestyle=":")
        ax.plot(d.index, d[f"{n}|2"], color="#a6a6a6", linewidth=1.8, label="±2σ")
        ax.plot(d.index, d[f"{n}|1"], color=COLORS[n], linewidth=1.8, label="±1σ")
        ax.set_title(n)
        ax.set_ylim(-1.35, 0)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", ncol=2, title="Style bound", title_fontsize=9)
    axes[0].set_ylabel("Size exposure vs BM (σ)")
    fig.tight_layout(w_pad=2)
    save(fig, "bax_style_bound")


def size_areas(ax: plt.Axes, d: pd.DataFrame) -> None:
    """大型・中型・小型を下から積み上げた面を描く。

    Args:
        ax (plt.Axes): 描く先。
        d (pd.DataFrame): 月末 × サイズ（``Large``・``Mid``・``Small``）。
    """
    base = np.zeros(len(d))
    for k, c in SIZE_COLORS.items():
        top = base + d[k].to_numpy(dtype=float)
        ax.fill_between(d.index, base, top, color=c, linewidth=0, label=k)
        ax.plot(d.index, top, color="white", linewidth=0.8)
        base = top
    ax.margins(x=0)
    ax.set_ylim(0)
    ax.grid(axis="x", visible=False)


def fig_holdings() -> None:
    """``india`` の保有銘柄数の推移。サイズ別（銘柄数とウェイト）と、セクター別（サイズで塗り分け）。"""
    h = read("bax_holdings", parse_dates=["date"])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    for ax, value, scale, label in (
        (axes[0], "n_names", 1.0, "Number of names"),
        (axes[1], "weight", 100.0, "Portfolio weight (%)"),
    ):
        d = holding_rows(h, value)[list(SIZE_COLORS)] * scale
        size_areas(ax, d)
        mark_2022(ax)
        ax.set_ylabel(label)
        middle = d.iloc[-1].cumsum() - d.iloc[-1] / 2
        for k, y in middle.items():
            ax.annotate(
                f"{k} {d[k].iloc[-1]:.0f}{'%' if value == 'weight' else ''}",
                (d.index[-1], y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                annotation_clip=False,
            )
        if value == "n_names":
            total = d.iloc[-1].sum()
            ax.annotate(
                f"Total {total:.0f}",
                (d.index[-1], total),
                xytext=(6, 2),
                textcoords="offset points",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                annotation_clip=False,
            )
    axes[1].set_ylim(0, 100)
    fig.tight_layout(w_pad=3)
    save(fig, "bax_holdings_size")

    n = holding_rows(h, "n_names")
    order = n[list(h["sector"].unique())].mean().sort_values(ascending=False).index
    fig, axes = plt.subplots(3, 4, figsize=(12.4, 7.6), sharex=True, sharey=True)
    for ax, s in zip(axes.flat, order, strict=False):
        d = h[h["sector"] == s].pivot(index="date", columns="size", values="n_names")
        size_areas(ax, d)
        mark_2022(ax)
        ax.set_title(s, fontsize=10.5, loc="left")
        ax.set_title(f"avg {n[s].mean():.0f}", loc="right", fontsize=9, color=SUB)
    axes.flat[-1].set_visible(False)
    axes[1, 3].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Number of names")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.legend(handles, labels, loc="upper center", ncol=3)
    save(fig, "bax_holdings_gics")


def main() -> None:
    """表を書き出し、図を描く。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, t in tables().items():
        plain = isinstance(t.index, pd.RangeIndex)
        t.to_csv(OUT_DIR / f"{name}.csv", index=not plain)
        print(f"== {name} {t.shape}")
    for f in (
        fig_main_cum,
        fig_main_yearly,
        fig_main_attribution,
        fig_main_exposures,
        fig_elements,
        fig_turnover,
        fig_te,
        fig_style_bound,
        fig_compare,
        fig_brinson,
        fig_holdings,
    ):
        f()


if __name__ == "__main__":
    main()
