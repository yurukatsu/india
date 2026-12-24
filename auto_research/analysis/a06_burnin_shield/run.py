"""a06: 助走（2008 年）の損の繰越が開発期間の税を消していた問題の確認と、全トライの再評価。

ウェイトは 2008-01 から作り、最初の 12 か月（2008 年）を税台帳の助走にしている。助走の狙いは、取得日が
すべて同じになる初期化の偏りを除くことだった。ところが 2008 年の暴落で、助走の間に初期資産の 6 割ほどの
短期の損が実現した。その繰越（8 年）が 2009 年からの益をすべて消し、t014 では 2014 年 3 月まで税が 0 だった
（開発期間の 4 割の月）。これは助走の副作用で、これから始めるファンドには無い。

このスクリプトは次のことをする。

1. **確認**: t014 の税台帳の年度ごとの実現損益・繰越・税と、トライごとの「税が 0 の月」の割合。
2. **再評価**: t001〜t023 の本命の保存済みウェイトを、税の履歴を評価の初め（2009-01）で切り捨てた台帳
   （:mod:`auto_research.common.ledger`、``reset_at``）でも評価する。
   - 従来の指標が results.csv・保存済みの ``monthly.csv`` と一致することを確かめてから書く。
   - 各トライの ``monthly.csv`` に ``at_excess_rs`` などの列を足し、``metrics.json`` に新しい指標を足す。
   - results.csv の ``dev_at_excess_rs`` などの列と、親との差（``dev_diff_parent_rs`` など）を埋める。
3. **参考**: BM をそのまま持った場合・ユニバース等ウェイト・auto_research_india の i003 も同じ 2 つの台帳で評価
   する（i003 のフォルダには何も書かない）。
4. **これまでの結論の見直し**: 順位の入れ替わりと、主な比較（組み方・税を意識した売り・帯の広さ・
   第 3 ラウンドの惜しかった案）の差を、2 つの台帳で並べる。第 1〜3 ラウンドの採否は変えない（事前の宣言どおり）。

実行: ``uv run python -m auto_research.analysis.a06_burnin_shield.run``（数分）
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.tax.ledger import simulate_after_tax
from auto_research.common import config, data
from auto_research.common.evaluate import (
    RESULT_COLUMNS,
    Evaluation,
    check_weights,
    compare_monthly,
    evaluate,
    evaluate_many,
    update_columns,
)
from auto_research.common.portfolio import run_builder

OUT = Path(__file__).resolve().parent / "output"
#: 書き足す指標（results.csv の列名と同じ）
RS_KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_liq",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]
#: 見直す比較（新しい方, 比べる相手, 説明）
COMPARISONS: list[tuple[str, str, str]] = [
    ("t002", "t001", "組み方（上位 10% で買い 30% 未満で売る、ドリフト）"),
    ("t006", "t004", "税を意識した売り（損出し・長期待ち）"),
    ("t008", "t004", "時価総額の平方根に比例したウェイト"),
    ("t012", "t011", "スコアの 3 か月平均"),
    ("t020", "t014", "広い帯（上位 20% で買い 50% 未満で売る）"),
    ("t021", "t014", "リッジのテーマの重みを揃える"),
    ("t022", "t014", "6 つの学習スコアの平均"),
    ("t023", "t014", "新規組入を順位比例で買う"),
]


def trial_dirs() -> dict[str, Path]:
    """results.csv のトライ ID → フォルダ。

    Returns:
        dict[str, Path]: 例 ``{"t001": Path(".../t001_textbook_mf")}``。

    Examples:
        >>> trial_dirs()["t014"].name  # doctest: +SKIP
        't014_linear_tree_blend'
    """
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str})
    out = {}
    for t in res["trial"]:
        hits = sorted(config.AR_DIR.glob(f"{t}_*/output/weights.pkl"))
        if hits:
            out[t] = hits[0].parents[1]
    return out


def carry_table(weights: pd.DataFrame) -> pd.DataFrame:
    """従来の台帳（2008-01 から続く）の年度ごとの実現損益・繰越・税（初期資産 = 1）。

    Args:
        weights (pd.DataFrame): 保存済みのウェイト。

    Returns:
        pd.DataFrame: 年度 × （短期・長期の実現損益、年度初めと終わりの繰越損失、税）。

    Examples:
        >>> carry_table(w).loc[2008, "carry_out_short"] > 0.5  # doctest: +SKIP
        True
    """
    w = check_weights(weights)
    sim = simulate_after_tax(
        w, data.returns("rtn"), config.tax_current(), config.COST_BUY, config.COST_SELL
    )
    cols = [
        "gain_short",
        "gain_long",
        "carry_in_short",
        "carry_in_long",
        "carry_out_short",
        "carry_out_long",
        "tax",
    ]
    return sim.annual[cols]


def zero_tax_share(monthly: pd.DataFrame, col: str) -> float:
    """開発期間で、その月の税がちょうど 0 の月の割合。

    Args:
        monthly (pd.DataFrame): :func:`evaluate` の月次系列。
        col (str): ``"tax_drag"`` か ``"tax_drag_rs"``。

    Returns:
        float: 割合（0〜1）。

    Examples:
        >>> zero_tax_share(ev.monthly, "tax_drag")  # doctest: +SKIP
        0.42
    """
    m = monthly.loc[config.EVAL_START : config.DEV_END, col].dropna()
    return float((m.abs() < 1e-12).mean())


def check_and_save(trial: str, folder: Path, ev: Evaluation) -> None:
    """従来の指標が保存済みと一致することを確かめ、``monthly.csv`` と ``metrics.json`` に新しい列を足す。

    Args:
        trial (str): トライ ID。
        folder (Path): トライのフォルダ。
        ev (Evaluation): 新しい評価（従来の列 + 切り捨てた台帳の列）。

    Returns:
        None

    Raises:
        AssertionError: 従来の指標が保存済みと一致しないとき。
    """
    out = folder / "output"
    saved = pd.read_csv(out / "monthly.csv", index_col=0, parse_dates=True)
    old_cols = [c for c in saved.columns if c in ev.monthly.columns]
    gap = (ev.monthly[old_cols] - saved[old_cols]).abs().to_numpy()
    rel = gap / np.maximum(saved[old_cols].abs().to_numpy(), 1e-9)
    ok = np.nan_to_num(np.minimum(gap, rel), nan=0.0)
    assert float(ok.max()) < 1e-5, (
        f"{trial}: monthly.csv が再現しない（{ok.max():.2e}）"
    )
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    old = float(res.loc[trial, "dev_at_excess"])
    assert abs(round(ev.metrics["dev_at_excess"], 4) - old) < 2e-4, (
        f"{trial}: dev_at_excess が再現しない（{ev.metrics['dev_at_excess']:.4f} vs {old:.4f}）"
    )
    new = ev.monthly.copy()
    new.to_csv(out / "monthly.csv", float_format="%.6g")
    mpath = out / "metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
    for k in RS_KEYS:
        metrics[k] = ev.metrics.get(k, np.nan)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=1))


def references() -> dict[str, Evaluation]:
    """参考のポートフォリオ（BM・ユニバース等ウェイト・i003）を 2 つの台帳で評価する。

    Returns:
        dict[str, Evaluation]: 名前 → 評価。

    Examples:
        >>> sorted(references())  # doctest: +SKIP
        ['bm', 'i003', 'universe_ew']
    """
    out = {
        "bm": evaluate(data.benchmark().fillna(0.0), "bm", check=False),
        "universe_ew": evaluate(
            run_builder(lambda s: pd.Series(1.0, index=s.members)), "universe_ew"
        ),
    }
    i003 = config.ROOT / "auto_research_india/i003_psu_substitute/output/weights.pkl"
    if i003.exists():
        out["i003"] = evaluate(pd.read_pickle(i003), "i003")
    return out


def main() -> None:
    """確認・再評価・書き込み・見直しの表を作る。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    assert "dev_at_excess_rs" in RESULT_COLUMNS
    dirs = trial_dirs()
    weights = {t: pd.read_pickle(d / "output" / "weights.pkl") for t, d in dirs.items()}

    # 1. 確認: t014 の年度ごとの繰越
    carry = carry_table(weights["t014"])
    carry.round(4).to_csv(OUT / "t014_carry.csv")
    print(carry.round(3).to_string())

    # 2. 再評価（従来 + 切り捨て）
    evals = evaluate_many(weights, n_jobs=4)
    for t, d in dirs.items():
        check_and_save(t, d, evals[t])
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    rows = {}
    for t, ev in evals.items():
        vals = {k: ev.metrics[k] for k in RS_KEYS}
        parent = str(res.loc[t, "parent"])
        if parent in dirs:
            vals.update(
                compare_monthly(ev.monthly, evals[parent].monthly, "at_excess_rs")
            )
        update_columns(t, vals)
        rows[t] = {
            "at_excess": ev.metrics["dev_at_excess"],
            "at_excess_rs": ev.metrics["dev_at_excess_rs"],
            "t": ev.metrics["dev_at_excess_t"],
            "t_rs": ev.metrics["dev_at_excess_rs_t"],
            "tax": ev.metrics["dev_tax_drag"],
            "tax_rs": ev.metrics["dev_tax_drag_rs"],
            "turnover": ev.metrics["dev_turnover"],
            "zero_tax_months": zero_tax_share(ev.monthly, "tax_drag"),
            "zero_tax_months_rs": zero_tax_share(ev.monthly, "tax_drag_rs"),
            "rs_2009_13": ev.metrics["dev_at_excess_rs_2009_13"],
            "rs_2014_17": ev.metrics["dev_at_excess_rs_2014_17"],
            "rs_2018_21": ev.metrics["dev_at_excess_rs_2018_21"],
        }
    table = pd.DataFrame(rows).T
    table["rank"] = table["at_excess"].rank(ascending=False)
    table["rank_rs"] = table["at_excess_rs"].rank(ascending=False)
    table.round(4).to_csv(OUT / "trials.csv")
    print(table.round(2).to_string())
    rho = table["at_excess"].corr(table["at_excess_rs"], method="spearman")
    print(f"順位相関（Spearman）: {rho:.3f}")

    # 3. 参考
    refs = references()
    ref_rows = {}
    for k, ev in refs.items():
        ref_rows[k] = {
            "at_excess": ev.metrics["dev_at_excess"],
            "at_excess_rs": ev.metrics["dev_at_excess_rs"],
            "tax": ev.metrics["dev_tax_drag"],
            "tax_rs": ev.metrics["dev_tax_drag_rs"],
            "turnover": ev.metrics["dev_turnover"],
        }
        if k == "i003":
            base = evals["t014"].monthly
            ref_rows[k].update(compare_monthly(ev.monthly, base))
            ref_rows[k].update(compare_monthly(ev.monthly, base, "at_excess_rs"))
    ref_table = pd.DataFrame(ref_rows).T
    ref_table.round(4).to_csv(OUT / "references.csv")
    print(ref_table.round(2).to_string())

    # 4. これまでの結論の見直し
    comp = {}
    for new, base, label in COMPARISONS:
        a, b = evals[new].monthly, evals[base].monthly
        comp[f"{new} vs {base}"] = {
            "label": label,
            **compare_monthly(a, b),
            **compare_monthly(a, b, "at_excess_rs"),
        }
    comp_table = pd.DataFrame(comp).T
    comp_table.to_csv(OUT / "comparisons.csv")
    print(comp_table.to_string())
    (OUT / "summary.json").write_text(
        json.dumps({"spearman_rank_corr": rho}, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
