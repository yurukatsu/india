"""s01: 構造のシグナル（保有者構成・事業階層）の総当たり検証（開発期間のみ）。

トライを組む前に、各シグナルが (1) 単独で先のリターンを分けるか、(2) 現行の推奨 t014 の学習スコアに
上乗せの情報を持つか、(3) t014 の効き方が保有者の型で違うか（ファンダメンタルズ × 構造の交互作用）を測る。

指標（スコア月 2009-01〜2021-12、先のリターンは a01 と同じ補正済みの月次リターンの複利。t 値は Newey–West）:

- ``ic1`` / ``ic3`` / ``ic12``: 順位 IC と t（ラグ h）。
- ``top12``: 上位 20% − 有効銘柄 EW の 12 か月先リターン（%/年）。フラグは「フラグ = 1 の EW − 有効銘柄 EW」。
- ``fm3_t``: 3 か月先リターンのパーセンタイルを、t014 のパーセンタイルとシグナルのパーセンタイル（欠損 0.5）に
  月ごとに回帰した、シグナルの係数の NW t（ラグ 3）。t014 で説明できない情報か。
- ``topic3`` / ``topic12``: t014 の上位 30%（保有の範囲）の中だけでのシグナルの IC。ロングオンリーで効くか。
- ``n_flag``: フラグの月平均の該当銘柄数。

フラグ（保有者の型）ごとに、t014 の上位 30% − 型の中の EW（3 か月先、%/年）と型の中の t014 の IC も出す。

実行: ``uv run python -m auto_research_india.analysis.s01_structure_scan.scan``（1 分ほど）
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
    top_minus_ew,
)
from auto_research.common import config, data
from auto_research.common.portfolio import cs_pct
from auto_research_india.common.structure import structure_signals

OUT = Path(__file__).resolve().parent / "output"
START = config.EVAL_START
#: 0/1 のフラグのシグナル
FLAGS: tuple[str, ...] = (
    "own:mnc",
    "own:psu",
    "own:group",
    "own:family",
    "own:wide",
    "own:prom_buy",
    "own:prom_sell",
)


def t014_score() -> pd.DataFrame:
    """t014 の本命スコア（リッジ × LightGBM、キャッシュから）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> t014_score().index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    from auto_research.t014_linear_tree_blend.run import scores

    return scores()["main"]


def fm_t(
    sig_pct: pd.DataFrame, base_pct: pd.DataFrame, y: pd.DataFrame, lag: int
) -> float:
    """月ごとの横断面回帰 y ~ base + sig のシグナルの係数の NW t。

    Args:
        sig_pct (pd.DataFrame): シグナルのパーセンタイル（欠損は 0.5 で埋める）。
        base_pct (pd.DataFrame): t014 のパーセンタイル。
        y (pd.DataFrame): 先のリターンのパーセンタイル。
        lag (int): NW のラグ。

    Returns:
        float: t 値。

    Examples:
        >>> fm_t(s, b, y, 3)  # doctest: +SKIP
    """
    coefs = {}
    for t in y.index:
        if t not in base_pct.index:
            continue
        df = pd.DataFrame(
            {
                "y": y.loc[t],
                "b": base_pct.loc[t],
                "s": sig_pct.loc[t] if t in sig_pct.index else np.nan,
            }
        ).dropna(subset=["y", "b"])
        if len(df) < 50 or df["s"].notna().sum() < 30:
            continue
        df["s"] = df["s"].fillna(0.5)
        X = np.column_stack([np.ones(len(df)), df["b"], df["s"]])
        beta = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
        coefs[t] = beta[2]
    c = pd.Series(coefs).dropna()
    return float(newey_west_t(c, lag)) if len(c) > 12 else np.nan


def within_top_ic(
    sig: pd.DataFrame, base_pct: pd.DataFrame, fwd: pd.DataFrame, top: float = 0.7
) -> pd.Series:
    """t014 のパーセンタイルが ``top`` 以上の銘柄の中だけでのシグナルの順位 IC。"""
    mask = base_pct >= top
    s = sig.where(mask.reindex_like(sig).fillna(False).astype(bool))
    return rank_ic(s, fwd)


def scan() -> tuple[pd.DataFrame, pd.DataFrame]:
    """全シグナルの指標表と、保有者の型ごとの t014 の効き方の表を作る。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: シグナルの表、型ごとの表。

    Examples:
        >>> sig_table, grp_table = scan()  # doctest: +SKIP
    """
    sig = structure_signals()
    r = full_returns()
    fwd = {h: forward_returns(r, h).loc[START:] for h in (1, 3, 12)}
    mem = data.members().loc[START:]
    base = t014_score()
    base_pct = cs_pct(base).loc[START:]
    y3 = (
        fwd[3]
        .where(mem.reindex_like(fwd[3]).fillna(False).astype(bool))
        .rank(axis=1, pct=True)
    )
    rows = {}
    for name, panel in sig.items():
        p = panel.loc[START:]
        cov = p.notna().sum(axis=1).div(mem.sum(axis=1))
        row: dict[str, float] = {
            "coverage": float(cov[cov > 0].mean()),
            "first": str(p.first_valid_index().date()) if p.notna().any().any() else "",
        }
        for h in (1, 3, 12):
            ic = rank_ic(p, fwd[h])
            row[f"ic{h}"] = float(ic.mean())
            row[f"ic{h}_t"] = float(newey_west_t(ic.dropna(), h))
        if name in FLAGS:
            f12 = fwd[12].reindex_like(p)
            diff = f12.where(p == 1).mean(axis=1) - f12.where(p.notna()).mean(axis=1)
            row["n_flag"] = float((p == 1).sum(axis=1).loc[lambda s: s > 0].mean())
        else:
            diff = top_minus_ew(p, fwd[12])
        row["top12"] = float(diff.mean() * 100)
        row["top12_t"] = float(newey_west_t(diff.dropna(), 12))
        row["fm3_t"] = fm_t(cs_pct(p), base_pct, y3, 3)
        for h in (3, 12):
            ic = within_top_ic(p, base_pct, fwd[h])
            row[f"topic{h}"] = float(ic.mean())
            row[f"topic{h}_t"] = float(newey_west_t(ic.dropna(), h))
        rows[name] = row
    table = pd.DataFrame(rows).T

    grp = {}
    f3 = fwd[3]
    for name in ("own:mnc", "own:psu", "own:group", "own:family", "own:wide"):
        g = sig[name].loc[START:]
        inside = g == 1
        b = base.loc[START:].where(inside)
        bp = b.rank(axis=1, pct=True)
        f = f3.reindex_like(b)
        top = f.where(bp >= 0.7).mean(axis=1) - f.where(b.notna()).mean(axis=1)
        ic = rank_ic(b, f)
        all_top = f.where(base_pct.reindex_like(b) >= 0.7).mean(axis=1)
        share = (inside & (base_pct.reindex_like(b) >= 0.7)).sum(axis=1) / (
            base_pct.reindex_like(b) >= 0.7
        ).sum(axis=1)
        grp[name] = {
            "n": float(inside.sum(axis=1).mean()),
            "share_in_t014_top30": float(share.mean()),
            "t014_ic3_in_group": float(ic.mean()),
            "t014_ic3_t": float(newey_west_t(ic.dropna(), 3)),
            "t014_top30_vs_group_ew": float(top.mean() * 400),
            "t014_top30_vs_group_ew_t": float(newey_west_t(top.dropna(), 3)),
            "group_ew_vs_univ_ew": float(
                (
                    f.where(inside).mean(axis=1)
                    - f.where(mem.reindex_like(f).fillna(False).astype(bool)).mean(
                        axis=1
                    )
                ).mean()
                * 400
            ),
            "group_top30_vs_all_top30": float(
                (
                    f.where(inside & (base_pct.reindex_like(b) >= 0.7)).mean(axis=1)
                    - all_top
                ).mean()
                * 400
            ),
        }
    return table, pd.DataFrame(grp).T


def main() -> None:
    """検証を実行して ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table, grp = scan()
    table.to_csv(OUT / "structure_scan.csv")
    grp.round(4).to_csv(OUT / "ownership_groups.csv")
    num = table.drop(columns=["first"]).astype(float).round(3)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.concat([table[["first"]], num], axis=1).to_string())
        print(grp.round(3).to_string())


if __name__ == "__main__":
    main()
