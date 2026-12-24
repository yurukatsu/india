"""s17: 構造のシグナルを期待リターン（%/年）に換算できるか（第 5 ラウンド、計画は ``PLAN_round5.md``）。

出力（``output/``）:

- ``coef_m0.csv``: 1 本ずつ（+ セクター・規模）の係数（%/年）と t、サブ期間
- ``coef_m1.csv``: 12 本同時（+ セクター・規模）
- ``coef_m2.csv``: 12 本同時 + sleeve_a・b・d（本命）
- ``coef_m2_winsor.csv``: M2 で被説明変数を 1% / 99% で丸めた版
- ``pit_betas_last.csv``: 開発期間の最後（2021-12）の縮小した係数（%/年）。最適化に渡すときの数値の目安
- ``calibration.csv``: その時点の期待リターン（ER_S・ER_F・ER_S + ER_F）の較正の係数と判定
- ``dispersion.csv``: 期待リターンのクロスセクションの標準偏差（%/年）の平均
- ``bm_share.csv``: フラグ銘柄に乗っているベンチマークのウェイトとユニバースの銘柄数の割合
- ``standalone.csv``: ER_F・ER_S・ER_S + ER_F を単独のシグナルとして評価した結果
- ``pit_betas.pkl`` / ``er.pkl``: 月次の係数と期待リターン（git 管理外）

実行: ``uv run python -m auto_research_india.analysis.s17_expected_return.run``（20 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research_india.common import axis, expret
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 較正を見る期間の始まり（係数の推定に 36 か月を使った後）
CALIB_START: pd.Timestamp = pd.Timestamp("2012-01-31")
#: 較正の前半・後半
HALVES: dict[str, tuple[str, str]] = {
    "2012_16": ("2012-01-31", "2016-12-31"),
    "2017_21": ("2017-01-31", "2021-12-31"),
}
#: 較正の係数の点推定の許容範囲
CALIB_RANGE: tuple[float, float] = (0.5, 1.5)
#: 値幅制限の系統のフラグ（事後の版で除く）
LIMIT_FLAGS: tuple[str, ...] = ("ev:lc_hit", "ev:uc_hit", "ret:lc_12m", "ret:uc_12m")
#: フラグのシグナル（ベンチマークの割合を見る）
FLAG_NAMES: tuple[str, ...] = (
    "own:mps",
    "own:prom_sell3",
    "own:psu_xfin",
    "ev:prom_cut",
    "ev:news_up",
    "ev:uc_hit",
    "ev:lc_hit",
    "ev:neg_any",
    "ret:uc_12m",
    "ret:lc_12m",
)
#: 期待リターンでアンダーウェイトの集合を作るしきい値（%/年）
ER_CUT: float = 3.0


def structure_exposures() -> tuple[list[str], dict[str, pd.DataFrame], pd.DataFrame]:
    """第 2 ラウンドで pass / strong の構造のシグナルの露出を返す。

    Returns:
        tuple[list[str], dict[str, pd.DataFrame], pd.DataFrame]: シグナル名、名前 → 露出（開発期間）、
        走査の表（その行だけ）。

    Examples:
        >>> names, x, t = structure_exposures()  # doctest: +SKIP
        >>> len(names)  # doctest: +SKIP
        12
    """
    table = axis.load_scans()
    sel = table[table["verdict"].isin(axis.KEEP_VERDICTS)]
    names = list(sel.index)
    x = {n: expret.dev(expret.spec_exposure(axis.spec_of(n, table))) for n in names}
    return names, x, sel


def calib_slope(
    er: pd.DataFrame,
    y: pd.DataFrame,
    ctrl: dict[str, pd.DataFrame],
    sector: pd.DataFrame,
) -> dict[str, float]:
    """「翌月の超過リターン ~ 期待リターン + 統制」の期待リターンの係数（無次元）の平均と判定を返す。

    Args:
        er (pd.DataFrame): その時点の期待リターン（小数 / 月）。
        y (pd.DataFrame): 翌月の超過リターン。
        ctrl (dict[str, pd.DataFrame]): 統制の露出。
        sector (pd.DataFrame): セクター。

    Returns:
        dict[str, float]: ``slope``・``t``・``slope_2012_16``・``slope_2017_21``・``n_months``・``usable``（1.0 / 0.0）。

    Examples:
        >>> calib_slope(er, y, ctrl, sector)  # doctest: +SKIP
    """
    e = er.loc[CALIB_START : config.DEV_END]
    c = expret.fm_coefs(y.loc[e.index], {"_er": e, **ctrl}, sector)["_er"].dropna()
    a, t = sa.ols_alpha(c, pd.DataFrame(index=c.index))
    out = {"slope": a / 1200.0, "t": t, "n_months": float(len(c))}
    halves_pos = True
    for lab, (lo, hi) in HALVES.items():
        m = float(c.loc[lo:hi].mean())
        out[f"slope_{lab}"] = m
        halves_pos &= m > 0
    lo_ok, hi_ok = CALIB_RANGE
    out["usable"] = float(
        (t >= 2) and (lo_ok <= out["slope"] <= hi_ok) and bool(halves_pos)
    )
    return out


def dispersion(er: pd.DataFrame) -> float:
    """期待リターンのクロスセクションの標準偏差（%/年）の、較正期間の平均。

    Args:
        er (pd.DataFrame): 期待リターン（小数 / 月）。

    Returns:
        float: 平均の標準偏差 × 1200。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> round(dispersion(pd.DataFrame([[0.01, -0.01]], index=idx)), 3)  # doctest: +SKIP
        16.971
    """
    return float(er.loc[CALIB_START : config.DEV_END].std(axis=1).mean() * 1200)


def bm_share(names: list[str], x: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """フラグごとに、立った銘柄に乗っているベンチマークのウェイトの合計とユニバースの銘柄数の割合（月平均）。

    Args:
        names (list[str]): シグナル名。
        x (dict[str, pd.DataFrame]): 露出（フラグは 0/1）。

    Returns:
        pd.DataFrame: 行 = フラグ、列 = ``bm_weight``（%）・``univ_share``（%）。連続値の行は含めない。

    Examples:
        >>> bm_share(names, x)  # doctest: +SKIP
    """
    bm = expret.dev(data.benchmark().fillna(0.0))
    rows = {}
    for n in names:
        e = x[n]
        if not set(np.unique(e.stack().dropna())) <= {0.0, 1.0}:
            continue
        f = e.reindex(columns=bm.columns.union(e.columns)).fillna(0.0)
        w = bm.reindex_like(f).fillna(0.0)
        rows[n] = {
            "bm_weight": float((f * w).sum(axis=1).mean() * 100),
            "univ_share": float((e.sum(axis=1) / e.notna().sum(axis=1)).mean() * 100),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    """s17 をすべて計算して ``output/`` に書く。"""
    OUT.mkdir(parents=True, exist_ok=True)
    names, x, sel = structure_exposures()
    print("signals:", names, flush=True)
    sector = sa.sector_groups()
    y = expret.dev(expret.excess_next())
    yw = expret.dev(expret.excess_next(winsor=True))
    c0 = {k: expret.dev(v) for k, v in expret.controls(False).items()}
    c2 = {k: expret.dev(v) for k, v in expret.controls(True).items()}
    hyp = sel[["kind", "sign", "verdict"]]

    # M0: 1 本ずつ
    m0 = pd.concat(
        [
            expret.summarize(expret.fm_coefs(y, {n: x[n], **c0}, sector)).loc[[n]]
            for n in names
        ]
    )
    m0.join(hyp).to_csv(OUT / "coef_m0.csv")
    print("M0 done", flush=True)

    # M1・M2・M2（丸め）
    k1 = expret.fm_coefs(y, {**x, **c0}, sector)
    expret.summarize(k1).join(hyp).to_csv(OUT / "coef_m1.csv")
    k2 = expret.fm_coefs(y, {**x, **c2}, sector)
    expret.summarize(k2).join(hyp).to_csv(OUT / "coef_m2.csv")
    k2w = expret.fm_coefs(yw, {**x, **c2}, sector)
    expret.summarize(k2w).join(hyp).to_csv(OUT / "coef_m2_winsor.csv")
    print("M1/M2 done", flush=True)

    # その時点の係数と期待リターン
    b = expret.pit_betas(k2)
    b.to_pickle(OUT / "pit_betas.pkl")
    last = (b.loc[config.DEV_END] * 1200).rename("beta_pit").to_frame()
    last.join(expret.summarize(k2)[["coef", "t"]]).join(hyp).to_csv(
        OUT / "pit_betas_last.csv"
    )
    er = part2(names, x, b, y, c0, c2, sector)

    # 単独の評価（参考）
    standalone(er, list(er))


def er_variants(
    names: list[str],
    x: dict[str, pd.DataFrame],
    b: pd.DataFrame,
    c2: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """期待リターンの版を作る（ER_F・ER_S・ER_S+F と、事後に足した値幅制限を除く版）。

    Args:
        names (list[str]): 構造のシグナル名。
        x (dict[str, pd.DataFrame]): 構造の露出。
        b (pd.DataFrame): :func:`expret.pit_betas` の係数。
        c2 (dict[str, pd.DataFrame]): sleeve を含む統制の露出。

    Returns:
        dict[str, pd.DataFrame]: 版の名前 → 期待リターン（小数 / 月）。

    Examples:
        >>> er = er_variants(names, x, b, c2)  # doctest: +SKIP
    """
    sleeves = [k for k in c2 if k.startswith("_sleeve")]
    er_f = expret.expected_return(b[sleeves], {k: c2[k] for k in sleeves})
    er_s = expret.expected_return(b[names], x)
    xlc = [n for n in names if n != "ev:lc_hit"]
    xlim = [n for n in names if n not in LIMIT_FLAGS]
    er_xlc = expret.expected_return(b[xlc], {n: x[n] for n in xlc})
    er_xlim = expret.expected_return(b[xlim], {n: x[n] for n in xlim})
    return {
        "ER_F": er_f,
        "ER_S": er_s,
        "ER_S+F": er_s + er_f,
        "ER_S_xlc": er_xlc,
        "ER_S_xlc+F": er_xlc + er_f,
        "ER_S_xlim": er_xlim,
        "ER_S_xlim+F": er_xlim + er_f,
    }


def part2(
    names: list[str],
    x: dict[str, pd.DataFrame],
    b: pd.DataFrame,
    y: pd.DataFrame,
    c0: dict[str, pd.DataFrame],
    c2: dict[str, pd.DataFrame],
    sector: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """期待リターンの較正・散らばり・ベンチマークの割合とアンダーウェイトの価値を書く。

    較正の統制: ER_S（計画の判定）は sleeve_a・b・d を含む統制、sleeve から作る ER_F を含む版は sleeve を
    統制に入れない（入れると ER_F が統制の線形結合になり、係数が統制に吸収される）。

    Args:
        names (list[str]): 構造のシグナル名。
        x (dict[str, pd.DataFrame]): 構造の露出。
        b (pd.DataFrame): その時点の係数。
        y (pd.DataFrame): 翌月の超過リターン。
        c0 (dict[str, pd.DataFrame]): 規模だけの統制。
        c2 (dict[str, pd.DataFrame]): sleeve を含む統制。
        sector (pd.DataFrame): セクター。

    Returns:
        dict[str, pd.DataFrame]: :func:`er_variants` の出力。

    Examples:
        >>> er = part2(names, x, b, y, c0, c2, sector)  # doctest: +SKIP
    """
    er = er_variants(names, x, b, c2)
    pd.to_pickle(er, OUT / "er.pkl")
    cal = {}
    for k, v in er.items():
        if k.endswith("+F") or k == "ER_F":
            cal[f"{k} | size+sector"] = calib_slope(v, y, c0, sector)
        else:
            cal[f"{k} | sleeves+size+sector"] = calib_slope(v, y, c2, sector)
            cal[f"{k} | size+sector"] = calib_slope(v, y, c0, sector)
    pd.DataFrame.from_dict(cal, orient="index").to_csv(OUT / "calibration.csv")
    pd.Series({k: dispersion(v) for k, v in er.items()}, name="sd_pct_yr").to_csv(
        OUT / "dispersion.csv"
    )
    bm_share(names, x).to_csv(OUT / "bm_share.csv")
    sets = {n: x[n] > 0.5 for n in names if n in FLAG_NAMES}
    sets["union_neg_flags"] = (
        pd.concat([x[n] > 0.5 for n in names if n in FLAG_NAMES and n != "ev:news_up"])
        .groupby(level=0)
        .max()
    )
    sets["own:mps|psu_xfin"] = (x["own:mps"] > 0.5) | (x["own:psu_xfin"] > 0.5)
    for k in ("ER_S", "ER_S_xlim"):
        e = er[k].loc[CALIB_START:]
        sets[f"{k} <= -{ER_CUT:g}%/yr"] = (e <= -ER_CUT / 1200).where(e.notna())
    bm_underweight(sets).to_csv(OUT / "bm_underweight.csv")
    print("calibration done", flush=True)
    return er


def bm_underweight(sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """ベンチマークから集合の銘柄を外し、ほかの銘柄に比例で配り直したときの、ベンチマークに対する得（%/年）。

    得 = 外したウェイト × (残りの銘柄のベンチマーク内のリターン − 外した銘柄のリターン)。税・コスト控除前。
    ロングオンリーの最適化が、その銘柄を BM ウェイトの分だけアンダーウェイトできる上限の目安。

    Args:
        sets (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄の真偽。

    Returns:
        pd.DataFrame: 行 = 集合、列 = ``bm_weight``（外したウェイトの平均、%）・``gain``（%/年）・``t``・
        ``months``・サブ期間の ``gain_YYYY_YY``。

    Examples:
        >>> bm_underweight({"x": flag})  # doctest: +SKIP
    """
    _, nxt = sa._base()
    bm = expret.dev(data.benchmark().fillna(0.0))
    r = nxt.reindex_like(bm).fillna(0.0)
    rows = {}
    for k, f in sets.items():
        f = f.reindex_like(bm)
        months = f.index[f.notna().any(axis=1)]
        f = f.loc[months].fillna(False).astype(bool)
        w = bm.loc[months]
        rr = r.loc[months]
        wf = (w * f).sum(axis=1)
        rf = (w * f * rr).sum(axis=1) / wf.where(wf > 0)
        rest = (w * ~f * rr).sum(axis=1) / (1 - wf)
        g = (wf * (rest - rf)).fillna(0.0)
        a, t = sa.ols_alpha(g, pd.DataFrame(index=g.index))
        row = {
            "bm_weight": float(wf.mean() * 100),
            "gain": a,
            "t": t,
            "months": float(len(g)),
        }
        for lab, (lo, hi) in config.SUB_PERIODS.items():
            w_ = g.loc[lo:hi]
            row[f"gain_{lab}"] = float(w_.mean() * 1200) if len(w_) else np.nan
        rows[k] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def standalone(er: dict[str, pd.DataFrame], keys: list[str]) -> None:
    """期待リターンの版を単独のシグナルとして評価し、``standalone.csv`` に書く（既存の行は残して上書き）。

    Args:
        er (dict[str, pd.DataFrame]): :func:`er_variants` の出力。
        keys (list[str]): 評価する版。

    Examples:
        >>> standalone(er, ["ER_F"])  # doctest: +SKIP
    """
    path = OUT / "standalone.csv"
    old = pd.read_csv(path, index_col=0) if path.exists() else pd.DataFrame()
    res = []
    for k in keys:
        spec = sa.Spec(f"er:{k}", "expret", er[k], sign=1, kind="rank", hypothesis=k)
        r = sa.evaluate_signal(spec, refs=True)
        res.append({"name": spec.name, **r.metrics})
        print(k, "standalone done", flush=True)
    new = pd.DataFrame(res).set_index("name")
    out = pd.concat([old.drop(index=new.index, errors="ignore"), new])
    out.to_csv(path)


def rerun_part2() -> None:
    """保存した係数から、較正以降（と事後の版の単独の評価）だけを流し直す。"""
    names, x, _ = structure_exposures()
    sector = sa.sector_groups()
    y = expret.dev(expret.excess_next())
    c0 = {k: expret.dev(v) for k, v in expret.controls(False).items()}
    c2 = {k: expret.dev(v) for k, v in expret.controls(True).items()}
    b = pd.read_pickle(OUT / "pit_betas.pkl")
    er = part2(names, x, b, y, c0, c2, sector)
    standalone(er, ["ER_S_xlc", "ER_S_xlc+F", "ER_S_xlim", "ER_S_xlim+F"])


if __name__ == "__main__":
    import sys

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if "--part2" in sys.argv:
            rerun_part2()
        else:
            main()
