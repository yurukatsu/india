"""a05: 試行を重ねたことによる選択の偏り（過剰適合）の診断と、親トライとの差の記録。

トライと変種を 100 通り以上試したので、開発期間で最良の数字には「たくさん試して一番を選んだ」偏りが
入っている。ここでは 2 つの標準的な方法で、その大きさを見積もる。

1. **PBO（Probability of Backtest Overfitting、CSCV）**: 開発期間の月を 12 のブロックに分け、半分（6 ブロック）
   で最良のトライを選び、残り半分でその順位を見る。全 924 通りの分け方のうち、選んだトライが残り半分で
   中央値を下回った割合が PBO。0.5 なら選択に意味がなく、0 に近いほど選択が将来にも通用する。
2. **Deflated Sharpe Ratio（DSR）**: 試した数 N と、トライ間のシャープレシオのばらつきから、「偶然でも
   出る最大のシャープレシオ」を求め、それを上回る確率を計算する（Bailey & López de Prado 2014）。
   税後超過の月次系列のシャープレシオ（= 税後の IR）を使う。

あわせて、t002 以降の各トライについて、親トライとの月次の税後超過の差（平均・t 値・サブ期間の勝ち数）を
``results.csv`` に書き足す（第 3 ラウンドで加えた列 ``dev_diff_parent`` ほか）。

第 4 ラウンドの後の更新:

- PBO と DSR を、従来の台帳（``at_excess``）と、税の履歴を切り捨てた台帳（``at_excess_rs``、README §9.1）の
  両方で計算する。切り捨てた台帳では、並行プロジェクトの i003 も戦略に加える（保存済みのウェイトを評価する）。
- DSR の試行数 N の「変種」の基準は、全トライの ``variants.csv`` の行から、成績がまったく同じ重複
  （例: t029 の格子の点と t020 の変種）を除いた数に、第 4 ラウンドのパネルの組み直し（t024〜t026・t028 の
  ほかのスコアへの適用、t029 の Part A）を足す。シャープレシオのばらつきは、変種の税後 IR（従来の台帳）で見積もる。

実行: ``uv run python -m auto_research.analysis.a05_overfit.run``（数秒）
"""

from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from auto_research.common import config
from auto_research.common.evaluate import (
    compare_monthly,
    evaluate,
    trial_monthly,
    update_columns,
)

OUT = Path(__file__).resolve().parent / "output"
N_BLOCKS = 12
EULER_GAMMA = 0.5772156649


#: 並行プロジェクトの i003 の保存済みウェイト（読むだけ。モジュールは import しない）
I003_WEIGHTS = (
    config.AR_DIR.parent
    / "auto_research_india"
    / "i003_psu_substitute"
    / "output"
    / "weights.pkl"
)
#: 第 4 ラウンドの、ほかのスコアに当てた組み直しの表（行 = 1 つの組み直し）
PANEL_FILES: tuple[str, ...] = (
    "t024_tax_loss_harvest/output/robustness.csv",
    "t025_msci_deletion_exec/output/panel.csv",
    "t026_feasibility_cap/output/panel.csv",
    "t027_honest_cv/output/panel.csv",
    "t028_vintage_average/output/panel.csv",
    "t029_band_credibility/output/part_a.csv",
    "t031_tax_funding/output/panel.csv",
    "t032_staggered_sleeves/output/panel.csv",
    "t034_sleeve_fast_exit/output/panel.csv",
    "t035_seasonality/output/panel.csv",
    "t036_size_in_small/output/panel.csv",
    "t037_industry_1m/output/panel.csv",
    "t038_angle_features/output/versions.csv",
    "t039_right_tail/output/versions.csv",
    "t040_loser_veto/output/panel.csv",
    "t041_trade_timing/output/panel.csv",
    "t042_buy_timing/output/panel.csv",
    "t043_risk_optimizer/output/panel.csv",
    "t044_inverse_vol_size/output/panel.csv",
    "t045_recency_weight/output/versions.csv",
    "t046_monotone_lgbm/output/versions.csv",
    "t047_listing_veto/output/panel.csv",
    "t048_te_matched_optimizer/output/panel.csv",
    "t049_mlp_third_model/output/versions.csv",
    "t050_market_state/output/versions.csv",
    "t051_stop_loss/output/panel.csv",
    "t052_event_veto/output/panel.csv",
    "t053_cap_weighted_training/output/versions.csv",
    "t054_consensus_combine/output/versions.csv",
    "t055_psu_swap_funding/output/panel.csv",
    "t056_psu_swap_sleeves/output/panel.csv",
    "t057_impact_optimizer/output/panel_net250.csv",
    "t058_size_regime/output/panel.csv",
    "t060_month_block_bagging/output/versions.csv",
    "t061_forecast_disagreement/output/versions.csv",
    "t062_three_philosophies/output/panel_net250.csv",
    "t063_er_optimizer_large/output/panel.csv",
    "t064_er_optimizer_mid/output/panel.csv",
    "t065_er_optimizer_gross/output/panel.csv",
    "t066_er_optimizer_sleeve/output/panel.csv",
    "analysis/a12_seed_noise/output/groups.csv",
)


def dev_series(col: str = "at_excess", with_i003: bool = False) -> pd.DataFrame:
    """全トライの本命の月次の税後超過（開発期間）。

    Args:
        col (str): 列（``"at_excess"`` = 従来の台帳、``"at_excess_rs"`` = 切り捨てた台帳）。
        with_i003 (bool): 並行プロジェクトの i003 を加えるか（保存済みのウェイトを評価する）。

    Returns:
        pd.DataFrame: スコア月 × トライ ID。

    Examples:
        >>> dev_series("at_excess_rs").shape[1] >= 29  # doctest: +SKIP
        True
    """
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str})
    cols = {}
    for t in res["trial"]:
        m = trial_monthly(t)
        cols[t] = m[col].loc[config.EVAL_START : config.DEV_END]
    if with_i003 and I003_WEIGHTS.exists():
        ev = evaluate(pd.read_pickle(I003_WEIGHTS), "i003", check=False)
        cols["i003"] = ev.monthly[col].loc[config.EVAL_START : config.DEV_END]
    return pd.DataFrame(cols).dropna()


def panel_builds() -> int:
    """第 4 ラウンドから、ほかのスコアに当てて組み直したポートフォリオの数（DSR の N に足す）。

    Returns:
        int: 組み直しの数。

    Examples:
        >>> panel_builds() >= 30  # doctest: +SKIP
        True
    """
    n = 0
    for rel in PANEL_FILES:
        path = config.AR_DIR / rel
        if path.exists():
            n += len(pd.read_csv(path, index_col=0))
    return n


def backfill_parent_diffs() -> pd.DataFrame:
    """各トライと親トライの月次の差を ``results.csv`` に書き足す。

    Returns:
        pd.DataFrame: トライ × (``dev_diff_parent``, ``dev_diff_parent_t``, ``dev_sub_wins``)。

    Examples:
        >>> backfill_parent_diffs().loc["t002", "dev_diff_parent"]  # doctest: +SKIP
    """
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str})
    known = set(res["trial"])
    rows = {}
    for t, parent in zip(res["trial"], res["parent"], strict=True):
        if not isinstance(parent, str) or parent not in known:
            continue
        vals = compare_monthly(trial_monthly(t), trial_monthly(parent))
        update_columns(t, vals)
        rows[t] = {"parent": parent, **vals}
    return pd.DataFrame(rows).T


def pbo_cscv(M: pd.DataFrame, n_blocks: int = N_BLOCKS) -> tuple[float, pd.DataFrame]:
    """CSCV で PBO を計算する（成績は月次の税後超過の平均）。

    Args:
        M (pd.DataFrame): 月 × 戦略の月次リターン（欠損なし）。
        n_blocks (int): 時系列のブロック数（偶数）。

    Returns:
        tuple[float, pd.DataFrame]: PBO と、分け方ごとの結果（選んだ戦略、IS の成績、OOS の成績と順位、
        ロジット）。

    Examples:
        >>> pbo, detail = pbo_cscv(dev_series())  # doctest: +SKIP
    """
    blocks = np.array_split(np.arange(len(M)), n_blocks)
    X = M.to_numpy()
    n = X.shape[1]
    rows = []
    for comb in itertools.combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in comb])
        is_perf = X[is_idx].mean(axis=0)
        oos_perf = X[oos_idx].mean(axis=0)
        best = int(np.argmax(is_perf))
        rank = stats.rankdata(oos_perf)[best]  # 1 = 最下位、n = 最上位
        omega = rank / (n + 1)
        rows.append(
            {
                "chosen": M.columns[best],
                "is_perf": is_perf[best] * 1200,
                "oos_perf": oos_perf[best] * 1200,
                "oos_median": float(np.median(oos_perf)) * 1200,
                "oos_rank": rank,
                "logit": math.log(omega / (1 - omega)),
            }
        )
    detail = pd.DataFrame(rows)
    return float((detail["logit"] <= 0).mean()), detail


def expected_max_sr(n_trials: int, sr_var: float) -> float:
    """帰無仮説（どの戦略も真のシャープレシオ 0）の下で、``n_trials`` 個の最大の期待値。

    Args:
        n_trials (int): 試した数。
        sr_var (float): 試した戦略のシャープレシオ（月次）の分散。

    Returns:
        float: 最大シャープレシオ（月次）の期待値。

    Examples:
        >>> round(expected_max_sr(100, 0.01), 3)
        0.253
    """
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_var) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe(x: pd.Series, sr0: float) -> float:
    """Deflated Sharpe Ratio（観測したシャープレシオが ``sr0`` を上回る確率）。

    Args:
        x (pd.Series): 月次リターン（税後超過）。
        sr0 (float): 比べる基準（:func:`expected_max_sr`、月次）。

    Returns:
        float: 0〜1 の確率。

    Examples:
        >>> deflated_sharpe(pd.Series(np.random.default_rng(0).normal(0.01, 0.03, 156)), 0.1)  # doctest: +SKIP
    """
    sr = x.mean() / x.std(ddof=1)
    skew = stats.skew(x)
    kurt = stats.kurtosis(x, fisher=False)
    t = len(x)
    denom = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))


def variant_irs() -> pd.Series:
    """各トライの ``variants.csv`` にある全変種の税後 IR（年率）。

    Returns:
        pd.Series: ``{トライ}/{変種}`` → ``dev_ir_at``。

    Examples:
        >>> len(variant_irs()) > 50  # doctest: +SKIP
        True
    """
    out = {}
    seen: set[tuple[float, float]] = set()
    for path in sorted(config.AR_DIR.glob("t0*/output/variants.csv")):
        df = pd.read_csv(path, index_col=0)
        trial = path.parts[-3].split("_")[0]
        for name, row in df.iterrows():
            if str(name).startswith("*"):
                continue  # 本命の行は変種のどれかと同じ
            key = (
                round(float(row["dev_at_excess"]), 4),
                round(float(row["dev_ir_at"]), 4),
            )
            if key in seen:
                continue  # 別のトライで数えた変種とまったく同じ成績（t029 の格子と t020 など）
            seen.add(key)
            out[f"{trial}/{name}"] = row["dev_ir_at"]
    return pd.Series(out).dropna()


def main() -> None:
    """親との差の書き足し、PBO、DSR を計算して保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    diffs = backfill_parent_diffs()
    diffs.to_csv(OUT / "parent_diffs.csv", float_format="%.4f")
    print("--- 親との差（%/年、t、勝ち数）")
    print(diffs.to_string())

    irs = variant_irs()
    n_panel = panel_builds()
    for col, suffix, with_i003 in (
        ("at_excess", "", False),
        ("at_excess_rs", "_rs", True),
    ):
        M = dev_series(col, with_i003)
        pbo, detail = pbo_cscv(M)
        detail.to_csv(OUT / f"pbo_detail{suffix}.csv", index=False, float_format="%.4f")
        chosen = detail["chosen"].value_counts(normalize=True).round(3)
        summary = {
            "n_strategies": M.shape[1],
            "n_months": len(M),
            "n_splits": len(detail),
            "pbo": pbo,
            "is_best_mean": detail["is_perf"].mean(),
            "oos_of_chosen_mean": detail["oos_perf"].mean(),
            "oos_median_mean": detail["oos_median"].mean(),
        }
        print(f"--- PBO（トライの本命どうし、{col}）")
        print(pd.Series(summary).round(3).to_string())
        print("選ばれた割合:", chosen.to_dict())

        sr_m = irs / math.sqrt(12)
        rows = {}
        for label, n_trials, var in (
            ("trials", M.shape[1], (M.mean() / M.std()).var()),
            ("variants", len(irs) + n_panel, sr_m.var()),
        ):
            sr0 = expected_max_sr(n_trials, var)
            for t in M.columns:
                x = M[t]
                rows[(label, t)] = {
                    "n_trials": n_trials,
                    "sr_ann": x.mean() / x.std() * math.sqrt(12),
                    "sr0_ann": sr0 * math.sqrt(12),
                    "dsr": deflated_sharpe(x, sr0),
                }
        dsr = pd.DataFrame(rows).T
        dsr.index.names = ["basis", "trial"]
        dsr.to_csv(OUT / f"deflated_sharpe{suffix}.csv", float_format="%.4f")
        print(f"--- DSR（{col}、変種 {len(irs)} + 組み直し {n_panel}）")
        print(dsr.round(3).to_string())
        pd.Series(summary).to_csv(OUT / f"pbo_summary{suffix}.csv", header=["value"])
        chosen.to_csv(OUT / f"pbo_chosen{suffix}.csv", header=["share"])


if __name__ == "__main__":
    main()
