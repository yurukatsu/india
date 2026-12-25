"""s02: 保有者の型の効果の分解（業種で説明できるか、サブ期間で安定か、重なりを除いても残るか）。

s01 で目立った型（PSU・MPS 超過・企業グループ・MNC・プロモーターの売り）について、12 か月先リターンの
「型に当たる銘柄の EW − 比べる相手」を 3 通りの相手で測る（スコア月 2009-01〜2020-12、NW t ラグ 12）。

- ``vs_univ``: ユニバースの EW。
- ``vs_gics``: 同じ GICS 産業（6 桁）の型に当たらない銘柄の EW（業種の偏りを除く）。
- ``vs_rbics``: 事業構成（hierarchy の L4）の類似度で重み付けした、型に当たらない他社の加重平均（事業構成のある 2013-07 以降）。
  GICS より細かい「経済的な同業」との比較。hierarchy データの使い道の 1 つ。

``vs_gics`` はサブ期間（2009–13、2014–17、2018–20）ごとにも出す。MPS 超過は PSU を除いた版、プロモーターの売りは
PSU と MPS 超過を除いた版も出す（重なりの確認）。最後に、t014 の上位 30% の中だけでの同じ比較（``top30_vs_gics``）。

実行: ``uv run python -m auto_research_india.analysis.s02_ownership_decomp.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.analysis.a01_signal_scan.scan import forward_returns, full_returns
from auto_research.common import config, data
from auto_research.common.portfolio import cs_pct
from auto_research.common.signals import gics
from auto_research_india.analysis.s01_structure_scan.scan import t014_score
from auto_research_india.common.structure import (
    composition,
    ownership_signals,
    similarity,
)

OUT = Path(__file__).resolve().parent / "output"
START = config.EVAL_START
SUBS = {
    "2009_13": ("2009-01", "2013-12"),
    "2014_17": ("2014-01", "2017-12"),
    "2018_20": ("2018-01", "2020-12"),
}


def groups() -> dict[str, pd.DataFrame]:
    """比べる型（真偽のパネル。欠損は False）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄の真偽。
    """
    o = ownership_signals()
    f = {
        k: (v == 1)
        for k, v in o.items()
        if k
        in (
            "own:psu",
            "own:group",
            "own:mnc",
            "own:prom_sell",
            "own:wide",
            "own:family",
        )
    }
    mps = o["own:mps_over"] > 0
    f["own:mps"] = mps
    f["own:mps_xpsu"] = mps & ~f["own:psu"]
    f["own:prom_sell_x"] = f["own:prom_sell"] & ~f["own:psu"] & ~mps
    f["own:group_xmnc"] = f["own:group"]
    f["own:mnc_xpsu"] = f["own:mnc"] & ~f["own:psu"]
    valid = o["own:psu"].notna()
    return {k: v.where(valid) for k, v in f.items()}, valid


def spread_vs_gics(
    flag: pd.DataFrame,
    valid: pd.DataFrame,
    fwd: pd.DataFrame,
    ind: pd.DataFrame,
    mask: pd.DataFrame | None = None,
) -> pd.Series:
    """型に当たる銘柄の、同じ GICS 産業の当たらない銘柄 EW に対する超過の、月ごとの平均。"""
    out = {}
    for t in fwd.index:
        if t not in flag.index:
            continue
        df = pd.DataFrame(
            {"f": flag.loc[t], "v": valid.loc[t], "r": fwd.loc[t], "g": ind.loc[t]}
        )
        if mask is not None:
            df = df[mask.loc[t].reindex(df.index).fillna(False).astype(bool)]
        df = df[df["v"].fillna(False).astype(bool)].dropna(subset=["r", "g"])
        df["f"] = df["f"].fillna(False).astype(bool)
        ctrl = df[~df["f"]].groupby("g")["r"].mean()
        hit = df[df["f"]]
        rel = hit["r"] - hit["g"].map(ctrl)
        out[t] = rel.mean() if rel.notna().sum() >= 3 else np.nan
    return pd.Series(out)


def spread_vs_rbics(
    flag: pd.DataFrame, valid: pd.DataFrame, fwd: pd.DataFrame
) -> pd.Series:
    """型に当たる銘柄の、事業構成が似た当たらない他社（類似度の加重平均）に対する超過の、月ごとの平均。"""
    months = sorted(set(composition()["month"].unique()))
    mem = data.members()
    out = {}
    for t in months:
        if t not in fwd.index or t not in flag.index:
            continue
        members = mem.columns[mem.loc[t].to_numpy()]
        S = similarity(t, members)
        if S.empty:
            continue
        f = flag.loc[t].reindex(S.index).fillna(False).astype(bool)
        v = valid.loc[t].reindex(S.index).fillna(False).astype(bool)
        r = fwd.loc[t].reindex(S.index)
        ctrl = (~f) & v & r.notna()
        Sc = S.loc[f & v & r.notna(), ctrl[ctrl].index]
        den = Sc.sum(axis=1)
        ref = (Sc @ r[ctrl[ctrl].index]) / den.where(den >= 0.5)
        rel = r.reindex(ref.index) - ref
        out[t] = rel.mean() if rel.notna().sum() >= 3 else np.nan
    return pd.Series(out)


def main() -> None:
    """分解を実行して ``output/decomp.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    fl, valid = groups()
    fwd = forward_returns(full_returns(), 12).loc[START:]
    mem = data.members().reindex_like(fwd).fillna(False).astype(bool)
    fwd = fwd.where(mem)
    ind = (gics() // 100).reindex_like(fwd)
    top = cs_pct(t014_score()).reindex_like(fwd) >= 0.7
    rows = {}
    for name, f in fl.items():
        f = f.reindex_like(fwd)
        v = valid.reindex_like(fwd)
        fb = f.fillna(False).astype(bool)
        vu = (
            fwd.where(fb).mean(axis=1)
            - fwd.where(v.fillna(False).astype(bool)).mean(axis=1)
        ).dropna()
        vg = spread_vs_gics(f, v, fwd, ind).dropna()
        vr = spread_vs_rbics(f, v, fwd).dropna()
        tg = spread_vs_gics(f, v, fwd, ind, mask=top).dropna()
        row = {
            "n": float(fb.sum(axis=1).mean()),
            "vs_univ": vu.mean() * 100,
            "vs_univ_t": newey_west_t(vu, 12),
            "vs_gics": vg.mean() * 100,
            "vs_gics_t": newey_west_t(vg, 12),
            "vs_rbics": vr.mean() * 100,
            "vs_rbics_t": newey_west_t(vr, 12) if len(vr) > 24 else np.nan,
            "vs_gics_same_months_as_rbics": vg.reindex(vr.index).mean() * 100,
            "top30_vs_gics": tg.mean() * 100,
            "top30_vs_gics_t": newey_west_t(tg, 12) if len(tg) > 24 else np.nan,
        }
        for k, (a, b) in SUBS.items():
            row[f"vs_gics_{k}"] = vg.loc[a:b].mean() * 100
        rows[name] = row
    table = pd.DataFrame(rows).T
    table.round(3).to_csv(OUT / "decomp.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(2).to_string())


if __name__ == "__main__":
    main()
