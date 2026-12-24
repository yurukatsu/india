"""i009（参考）: 構造の軸を、ファンダメンタルズ（t014）と組み合わせる。

第 2 ラウンドの主眼は構造の軸の単独の強さ（i007・i008）。このトライは、投資哲学「ファンダメンタルズ × インド市場
構造の歪み」の二軸として組み合わせたときにどうなるかを、参考として示す。

- 本命（``main``）: t014 の組み方（上位 10% で買い 30% 未満で売る、ドリフト）に、i008 の赤信号（構造のフラグ 7 本）
  の立った銘柄を **新規に買わない** を足す（保有中の銘柄は通常の売りの規則。第 1 ラウンドで、構造の情報は
  組み方の規則として入れると効いたため）。
- 変種:
  - ``i003_screen``: 現在の推奨（i003 = t014 + PSU を事業の近い民間企業に置き換え）に、同じ赤信号の新規の買いの禁止を足す
    （i003 との差も出す）。
  - ``blend80`` / ``blend50``: t014 のパーセンタイルと構造の軸（i007 の本命の合成）のパーセンタイルの 8:2 / 5:5 の
    加重平均を、t014 と同じ組み方で組む（足し算の二軸）。
- 親は t014（第 1 ラウンドの採用の条件 = 差が正・差の t ≥ 1・勝ち数 ≥ 2 も参考に出す）。

実行: ``uv run python -m auto_research_india.i009_two_axis_ref.run``（5 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import cs_pct, hysteresis_portfolio
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common import axis
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import ownership_signals
from auto_research_india.i003_psu_substitute.run import substitute_portfolio
from auto_research_india.i007_structure_axis.run import components
from auto_research_india.i008_structure_screen.run import CIRCUIT, HOLDER, red_flags

TRIAL = "i009"
NAME = "two_axis_ref"
PARENT = "t014"
SUMMARY = (
    "（参考）t014 の組み方に、構造の赤信号（i008 の 7 本のフラグ）の立った銘柄を新規に買わないを足す。"
    "変種で i003 との併用、t014 と構造の軸（i007）の足し算の二軸を比べる"
)
OUT = Path(__file__).resolve().parent / "output"
KW: dict[str, object] = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}


def build() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """本命と変種のウェイトを作る。

    Returns:
        tuple[dict[str, pd.DataFrame], pd.DataFrame]: 版 → ウェイト、と t014 のスコア。

    Examples:
        >>> w, base = build()  # doctest: +SKIP
        >>> sorted(w)  # doctest: +SKIP
        ['blend50', 'blend80', 'i003', 'i003_screen', 'main', 't014']
    """
    base = t014_scores()["main"]
    table = axis.load_scans()
    flags = red_flags(CIRCUIT + HOLDER, table).reindex_like(base).fillna(False)
    psu = (ownership_signals()["own:psu"] == 1).reindex_like(base).fillna(False)
    comps, _ = components(table)
    struct = axis.composite(comps["main"], table)
    p_base, p_struct = cs_pct(base), cs_pct(struct)
    p_struct = p_struct.reindex_like(p_base)

    def blend(wf: float) -> pd.DataFrame:
        """t014 と構造の軸のパーセンタイルの加重平均（構造の軸の無い銘柄は t014 だけで並べる）。

        Args:
            wf (float): t014 の重み（0〜1）。

        Returns:
            pd.DataFrame: スコア月 × 銘柄の合成スコア（t014 のある銘柄だけ）。
        """
        s = wf * p_base + (1 - wf) * p_struct.fillna(p_base)
        return s.where(p_base.notna())

    w_i003, _ = substitute_portfolio(base, psu)
    w_i003s, _ = substitute_portfolio(base, psu, entry_mask=~flags)
    w = {
        "t014": hysteresis_portfolio(base, **KW),
        "main": hysteresis_portfolio(base, entry_mask=~flags, **KW),
        "i003": w_i003,
        "i003_screen": w_i003s,
        "blend80": hysteresis_portfolio(blend(0.8), **KW),
        "blend50": hysteresis_portfolio(blend(0.5), **KW),
    }
    return w, base


def main() -> None:
    """評価・保存・記録。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    w, base = build()
    evals = evaluate_many({k: v for k, v in w.items() if k != "main"}, n_jobs=3)
    ev = finish(
        TRIAL, NAME, PARENT, SUMMARY, w["main"], OUT, variants=evals, score=base
    )
    allv = {**evals, "main": ev}
    vs_t014 = compare_table(allv, COLS, PARENT)
    vs_t014.round(4).to_csv(OUT / "compare_t014.csv")
    vs_i003 = compare_table(allv, ["dev_at_excess", "dev_at_excess_t"], "i003")
    vs_i003.round(4).to_csv(OUT / "compare_i003.csv")
    print(vs_t014.round(2).to_string())
    print(vs_i003.round(2).to_string())


if __name__ == "__main__":
    main()
