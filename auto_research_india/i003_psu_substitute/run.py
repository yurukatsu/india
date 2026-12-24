"""i003: t014 が国営企業（PSU）を新規に買おうとしたら、事業構成が最も近い民間企業に置き換える。

i001 は PSU の新規の買いを止めただけで、その分は保有銘柄数が減る（業種の比重も変わる）。t014 が PSU を選ぶのは、
業種の追い風やファンダメンタルズが良いからでもある。そこで「業種・事業への賭けは残し、国営の割引だけを避ける」:

- t014 の組み方（上位 10% で買い 30% 未満で売る、ドリフト）で新規に入る PSU を、代わりの民間企業 1 社に替える。
- 代わりの選び方: 保有していない非 PSU のユニバース構成銘柄のうち、t014 のパーセンタイルが ``MIN_PCT`` 以上で、
  事業構成（hierarchy データ、RBICS L4 の売上構成比）のコサイン類似度が最も高い銘柄。類似度が ``MIN_SIM`` 未満しか
  いなければ、同じ GICS 産業（6 桁）の中でパーセンタイルが最も高い銘柄。事業構成の無い 2013-06 以前も GICS で選ぶ。
  どちらも無ければ置き換えない（i001 と同じく買わない）。
- 代わりに入った銘柄は、以後は通常の保有と同じ（順位 30% 未満で売る）。

本命（結果を見る前に決めた）: ``MIN_PCT`` = 0.5（t014 で中位以上 = ファンダメンタルズで見劣りしない）、``MIN_SIM`` = 0.5。
変種: ``gics_only``（類似度を使わず GICS 産業だけで選ぶ。hierarchy データの寄与を測る）、``min_pct_07``（代わりに
パーセンタイル 0.7 以上を求める）。親は t014。比較として i001 の本命（買わないだけ）も並べる。

実行: ``uv run python -m auto_research_india.i003_psu_substitute.run``（2 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import (
    BuildState,
    band_rebalance,
    cs_pct,
    fallback_weights,
    hysteresis_portfolio,
    run_builder,
    select_hysteresis,
)
from auto_research.common.signals import gics
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import (
    composition,
    ownership_signals,
    similarity,
)

TRIAL = "i003"
NAME = "psu_substitute"
PARENT = "t014"
SUMMARY = (
    "t014 が新規に買う国営企業（PSU）を、事業構成（hierarchy の RBICS L4）が最も近い民間企業"
    "（t014 で中位以上）に置き換える。業種への賭けは残して国営の割引だけを避ける"
)
OUT = Path(__file__).resolve().parent / "output"
ENTER, EXIT = 0.9, 0.7
MIN_PCT = 0.5
MIN_SIM = 0.5


def substitute_portfolio(
    score: pd.DataFrame,
    psu: pd.DataFrame,
    min_pct: float = MIN_PCT,
    min_sim: float = MIN_SIM,
    use_hier: bool = True,
    once: bool = True,
    entry_mask: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PSU の新規の買いを、事業の近い民間企業に置き換えて組む。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（t014）。
        psu (pd.DataFrame): 月末 × 銘柄の真偽（PSU なら True）。
        min_pct (float): 代わりの銘柄に求める t014 のパーセンタイルの下限。
        min_sim (float): 事業構成の類似度で選ぶときの下限（未満なら GICS 産業で選ぶ）。
        use_hier (bool): 事業構成の類似度を使うか（False なら GICS 産業だけ）。
        once (bool): True なら、PSU 1 社の組入 1 回につき置き換えは 1 回（その PSU が t014 なら保有され続ける間、
            つまりパーセンタイルが ``EXIT`` 以上の間は、もう置き換えない）。False は初版（PSU が上位にいる間、
            毎月新しい代わりを買い足してしまう）。
        entry_mask (pd.DataFrame | None): 月末 × 銘柄の真偽。``False`` の銘柄は新規に買わない（代わりにも選ばない）。
            保有中なら売りの判断は通常どおり（i004 との併用に使う）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ウェイト（スコア月 × 銘柄）と、置き換えの記録
        （列 ``month``、``psu``、``sub``、``how``、``sim``）。

    Examples:
        >>> w, log = substitute_portfolio(score, psu)  # doctest: +SKIP
    """
    pct_all = cs_pct(score)
    ind = gics() // 100
    comp_months = set(composition()["month"].unique()) if use_hier else set()
    log: list[dict] = []
    slots: set[str] = set()  # t014 なら保有していたはずの PSU（置き換え済み）

    def decide(s: BuildState) -> pd.Series:
        if s.t not in pct_all.index:
            return fallback_weights(s)
        pct = pct_all.loc[s.t].dropna()
        if entry_mask is not None and s.t in entry_mask.index:
            ok = entry_mask.loc[s.t].reindex(pct.index).fillna(False).astype(bool)
            pct = pct[ok | pct.index.isin(s.pre.index)]
        if len(pct) < config.MIN_HOLDINGS:
            return fallback_weights(s)
        is_psu = (
            psu.loc[s.t].reindex(pct.index).fillna(False).astype(bool)
            if s.t in psu.index
            else pd.Series(False, index=pct.index)
        )
        chosen = select_hysteresis(pct, s.pre.index, ENTER, EXIT, config.MIN_HOLDINGS)
        if once:
            # 仮想の保有: パーセンタイルが EXIT 以上の間は続き、下回るか PSU でなくなれば終わる
            slots.intersection_update(
                [b for b in slots if pct.get(b, 0.0) >= EXIT and is_psu.get(b, False)]
            )
        new_psu = [
            b
            for b in chosen
            if b not in s.pre.index and is_psu.get(b, False) and b not in slots
        ]
        held_psu = [
            b
            for b in chosen
            if b not in s.pre.index and is_psu.get(b, False) and b in slots
        ]
        chosen = chosen.difference(held_psu)
        if new_psu:
            chosen = chosen.difference(new_psu)
            S = similarity(s.t, s.members) if s.t in comp_months else pd.DataFrame()
            code = ind.loc[s.t] if s.t in ind.index else pd.Series(dtype=float)
            for b in sorted(new_psu, key=lambda x: -pct[x]):
                pool = pct[
                    (pct >= min_pct)
                    & ~is_psu
                    & ~pct.index.isin(chosen)
                    & ~pct.index.isin(s.pre.index)
                ]
                if pool.empty:
                    continue
                sub, how, sim = None, "", np.nan
                if not S.empty and b in S.index:
                    sims = S.loc[b].reindex(pool.index).dropna()
                    if len(sims) and sims.max() >= min_sim:
                        sub, how, sim = sims.idxmax(), "rbics", float(sims.max())
                if sub is None and b in code.index and pd.notna(code.get(b)):
                    same = pool[code.reindex(pool.index) == code[b]]
                    if len(same):
                        sub, how = same.idxmax(), "gics"
                if once:
                    slots.add(b)
                if sub is not None:
                    chosen = chosen.union([sub])
                    log.append(
                        {"month": s.t, "psu": b, "sub": sub, "how": how, "sim": sim}
                    )
        if len(chosen) < config.MIN_HOLDINGS:
            rest = pct.drop(chosen, errors="ignore")
            rest = rest[~is_psu.reindex(rest.index).fillna(False)].sort_values(
                ascending=False
            )
            chosen = chosen.union(rest.index[: config.MIN_HOLDINGS - len(chosen)])
        tgt = pd.Series(1.0 / len(chosen), index=chosen)
        if s.pre.empty:
            return tgt
        return band_rebalance(tgt, s.pre, np.inf)

    w = run_builder(decide)
    return w, pd.DataFrame(log)


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    base = t014_scores()["main"]
    psu = (ownership_signals()["own:psu"] == 1).reindex_like(base).fillna(False)
    w_main, log = substitute_portfolio(base, psu)
    w_gics, log_g = substitute_portfolio(base, psu, use_hier=False)
    w_07, _ = substitute_portfolio(base, psu, min_pct=0.7)
    w_rep, log_r = substitute_portfolio(base, psu, once=False)
    weights = {
        "t014": hysteresis_portfolio(base, enter=ENTER, exit=EXIT, rebalance="drift"),
        "i001_entry": hysteresis_portfolio(
            base, enter=ENTER, exit=EXIT, rebalance="drift", entry_mask=~psu
        ),
        "main": w_main,
        "gics_only": w_gics,
        "min_pct_07": w_07,
        "repeat_v1": w_rep,
    }
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / "compare_t014.csv")
    log.to_csv(OUT / "substitutions.csv", index=False)
    log_g.to_csv(OUT / "substitutions_gics_only.csv", index=False)
    log_r.to_csv(OUT / "substitutions_repeat_v1.csv", index=False)
    dev = log[log["month"] <= config.DEV_END]
    print(
        f"置き換え {len(dev)} 回（rbics {int((dev['how'] == 'rbics').sum())}、gics {int((dev['how'] == 'gics').sum())}）"
    )
    finish(TRIAL, NAME, PARENT, SUMMARY, w_main, OUT, variants=evals, score=base)


if __name__ == "__main__":
    main()
