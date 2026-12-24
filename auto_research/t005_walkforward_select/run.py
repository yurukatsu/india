"""t005: シグナルの選び方を walk-forward にする（t004 の選択の偏りを測る）。

t004 は開発期間全体の単独成績でシグナルを選んだので、開発期間の成績は選択の分だけ良く出る。
ここでは選択を機械的な手順にし、各年の選択にはその時点までに実現したデータだけを使う。

手順（毎年 12 月末、2007-12〜2020-12。翌年 1〜12 月のスコアに使う）:

1. 候補: a01 の全シグナル（core 123、自前の価格特徴量 26、保有者構成 13、予想改訂、RepRisk）× 向き（±）。
   直近 12 か月のカバレッジが 80% 未満のものは除く。
2. 評価: 形成月 ``t`` に向き付きスコアの上位 20% を等ウェイトで買い 12 か月持ったときの超過（12 か月の複利）。
   選択日までに実現した形成月（``t ≤ 選択日 − 12 か月``）だけを使い、2004-01 からの拡大窓で集計する。
3. 選択: 評価の上位から貪欲に ``K = 8`` 本選ぶ。既に選んだシグナルと直近 12 か月の横断面相関の平均が
   0.7 を超えるもの（ほぼ同じもの）は飛ばす。
4. 合成: 選んだシグナルのパーセンタイル（向き付き）を等ウェイトで平均。組み方は t002 と同じ。

評価の仕方は 2 通りを、結果を見る前に決めて比べる。

- ``naive``（最初に回した版）: MSCI India に対する超過の平均で順位付け。履歴の長さは問わない。
- ``main``（本命。naive の結果を見て直した版）: ユニバース等ウェイトに対する超過（規模効果を除いた上位側の
  スプレッド）の Newey–West t 値（ラグ 12）で順位付けし、実現済みの形成月が 36 か月未満の候補は除く。
  naive では、保有者構成（2008-07 開始）のように履歴が短く 2009 年の反発だけを見た候補が上位を占めたため。

実行: ``uv run python -m auto_research.t005_walkforward_select.run``（1 分ほど）
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import (
    forward_returns,
    full_returns,
    load_signals,
)
from auto_research.common import data
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import cs_pct, hysteresis_portfolio

TRIAL = "t005"
NAME = "walkforward_select"
PARENT = "t004"
SUMMARY = (
    "シグナルを毎年末に walk-forward で選び直す（全候補 × 向きを、上位 20% を 12 か月持ったユニバース等ウェイト"
    "超過の NW t 値で順位付け、履歴 36 か月以上、相関 0.7 以下で 8 本）。t004 の選択の偏りを測るための版"
)
CONFIGS = {
    "naive": {"bench": "bm", "stat": "mean", "min_hist": 1},
    "main": {"bench": "ew", "stat": "t", "min_hist": 36},
}
OUT = Path(__file__).resolve().parent / "output"
WINDOW_START = pd.Timestamp("2004-01-31")
K = 8
MAX_CORR = 0.7
HOLD = 12


def bm_forward(h: int) -> pd.Series:
    """MSCI India（月次リバランス）の ``h`` か月先の複利リターンを返す。

    Args:
        h (int): 月数。

    Returns:
        pd.Series: スコア月 → 先のリターン。

    Examples:
        >>> bm_forward(12).loc["2015-06-30"]  # doctest: +SKIP
    """
    from alphaeval.quantile import portfolio_returns

    bm_w = data.benchmark().fillna(0.0)
    r = portfolio_returns(bm_w, data.returns("rtn"))
    r.index = r.index - pd.offsets.MonthEnd(1)  # スコア月 t → 月 t+1 のリターン
    lr = np.log1p(r)
    fwd = np.expm1(lr[::-1].rolling(h, min_periods=h).sum()[::-1])
    return fwd


def candidate_returns(
    signals: dict[str, pd.DataFrame], h: int = HOLD
) -> dict[str, pd.DataFrame]:
    """候補（シグナル × 向き）ごとに、上位 20% を ``h`` か月持った超過をスコア月ごとに返す。

    Args:
        signals (dict[str, pd.DataFrame]): 名前 → スコア（ユニバース外は NaN）。
        h (int): 保有月数。

    Returns:
        dict[str, pd.DataFrame]: ``"bm"``（MSCI India 対比）と ``"ew"``（ユニバース等ウェイト対比）。
        それぞれスコア月 × 候補（``{名前}|+`` / ``{名前}|-``）。

    Examples:
        >>> candidate_returns(load_signals())["ew"]  # doctest: +SKIP
    """
    fwd = forward_returns(full_returns(), h)
    mem = (
        data.members()
        .reindex(index=fwd.index, columns=fwd.columns)
        .fillna(False)
        .astype(bool)
    )
    bench = {"bm": bm_forward(h).reindex(fwd.index), "ew": fwd.where(mem).mean(axis=1)}
    out: dict[str, dict[str, pd.Series]] = {"bm": {}, "ew": {}}
    for name, panel in signals.items():
        p = panel.reindex(index=fwd.index, columns=fwd.columns)
        ok = p.notna() & fwd.notna()
        pct = p.where(ok).rank(axis=1, pct=True)
        n_ok = ok.sum(axis=1)
        for sign, top in (("+", pct > 0.8), ("-", pct <= 0.2)):
            top_ret = fwd.where(top).mean(axis=1)
            for b, ref in bench.items():
                out[b][f"{name}|{sign}"] = (top_ret - ref).where(n_ok >= 20)
    return {b: pd.DataFrame(v) for b, v in out.items()}


def nw_t(x: pd.Series, lags: int = HOLD) -> float:
    """平均の Newey–West t 値（Bartlett カーネル）。

    Args:
        x (pd.Series): 時系列（NaN は除く）。
        lags (int): ラグ数。

    Returns:
        float: t 値。観測が ``2 * lags`` 未満なら NaN。

    Examples:
        >>> round(nw_t(pd.Series([1.0, 2.0, 3.0] * 20), lags=2), 1)  # doctest: +SKIP
    """
    v = x.dropna().to_numpy()
    n = len(v)
    if n < 2 * lags:
        return float("nan")
    e = v - v.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(v.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def select(
    t_sel: pd.Timestamp,
    cand: pd.DataFrame,
    pcts: dict[str, pd.DataFrame],
    coverage: pd.DataFrame,
    stat: str = "t",
    min_hist: int = 36,
) -> list[tuple[str, int]]:
    """選択日 ``t_sel`` にシグナルを選ぶ（実現済みの形成月だけを使う）。

    Args:
        t_sel (pd.Timestamp): 選択日（12 月末）。
        cand (pd.DataFrame): :func:`candidate_returns` の一方（スコア月 × 候補）。
        pcts (dict[str, pd.DataFrame]): 名前 → パーセンタイル（相関の計算用）。
        coverage (pd.DataFrame): 月末 × 名前のカバレッジ。
        stat (str): ``"mean"``（平均）か ``"t"``（NW t 値）。
        min_hist (int): 必要な実現済み形成月の数。

    Returns:
        list[tuple[str, int]]: (シグナル名, 向き) のリスト。

    Examples:
        >>> select(pd.Timestamp("2010-12-31"), cand, pcts, coverage)  # doctest: +SKIP
    """
    last_formation = t_sel - pd.offsets.MonthEnd(HOLD)
    hist = cand.loc[(cand.index >= WINDOW_START) & (cand.index <= last_formation)]
    hist = hist.loc[:, hist.notna().sum() >= min_hist]
    mean = (hist.mean() if stat == "mean" else hist.apply(nw_t)).dropna()
    cov_recent = coverage.loc[t_sel - pd.offsets.MonthEnd(11) : t_sel].mean()
    ok_names = set(cov_recent[cov_recent >= 0.8].index)
    mean = mean[[c.split("|")[0] in ok_names for c in mean.index]]
    ranked = mean.sort_values(ascending=False)
    recent = slice(t_sel - pd.offsets.MonthEnd(11), t_sel)
    chosen: list[tuple[str, int]] = []
    for cname in ranked.index:
        name, s = cname.split("|")
        sign = 1 if s == "+" else -1
        if any(n == name for n, _ in chosen):
            continue
        x = pcts[name].loc[recent] * sign
        too_close = False
        for n2, s2 in chosen:
            y = pcts[n2].loc[recent] * s2
            if abs(_avg_cs_corr(x, y)) > MAX_CORR:
                too_close = True
                break
        if not too_close:
            chosen.append((name, sign))
        if len(chosen) >= K:
            break
    return chosen


def _avg_cs_corr(x: pd.DataFrame, y: pd.DataFrame) -> float:
    """2 つのパネルの月ごとの横断面相関の平均。"""
    vals = []
    for t in x.index:
        a, b = x.loc[t], y.loc[t]
        ok = a.notna() & b.notna()
        if ok.sum() >= 20:
            vals.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.mean(vals)) if vals else 0.0


def build_scores() -> dict[str, tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]]:
    """:data:`CONFIGS` ごとに walk-forward の選択で合成スコアを作る。

    Returns:
        dict[str, tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]]: 設定名 →
        (合成スコア（月末 × 銘柄）, 年ごとの選択)。

    Examples:
        >>> score, picks = build_scores()["main"]  # doctest: +SKIP
    """
    signals = load_signals()
    mem = data.members()
    pcts = {k: cs_pct(v) for k, v in signals.items()}
    coverage = pd.DataFrame(
        {k: v.notna().sum(axis=1).div(mem.sum(axis=1)) for k, v in signals.items()}
    )
    cands = candidate_returns(signals)
    return {
        key: build_score(
            cands[cfg["bench"]], pcts, coverage, mem, cfg["stat"], cfg["min_hist"]
        )
        for key, cfg in CONFIGS.items()
    }


def build_score(
    cand: pd.DataFrame,
    pcts: dict[str, pd.DataFrame],
    coverage: pd.DataFrame,
    mem: pd.DataFrame,
    stat: str,
    min_hist: int,
) -> tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]:
    """1 つの設定で、毎年末の選択から合成スコアを作る。

    Args:
        cand (pd.DataFrame): 候補の超過（スコア月 × 候補）。
        pcts (dict[str, pd.DataFrame]): 名前 → パーセンタイル。
        coverage (pd.DataFrame): 月末 × 名前のカバレッジ。
        mem (pd.DataFrame): ユニバース所属。
        stat (str): :func:`select` の ``stat``。
        min_hist (int): :func:`select` の ``min_hist``。

    Returns:
        tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]: 合成スコアと年ごとの選択。

    Examples:
        >>> build_score(cand, pcts, coverage, data.members(), "t", 36)  # doctest: +SKIP
    """
    months = data.score_months()
    score = pd.DataFrame(np.nan, index=months, columns=mem.columns)
    picks: dict[str, list[tuple[str, int]]] = {}
    for year in sorted(set(months.year)):
        t_sel = pd.Timestamp(f"{year - 1}-12-31")
        chosen = select(t_sel, cand, pcts, coverage, stat, min_hist)
        picks[str(year)] = chosen
        num = None
        den = None
        for name, sign in chosen:
            p = pcts[name].reindex(index=months, columns=mem.columns)
            p = p if sign > 0 else 1.0 - p
            num = p.fillna(0.0) if num is None else num + p.fillna(0.0)
            den = (
                p.notna().astype(float)
                if den is None
                else den + p.notna().astype(float)
            )
        comp = (num / den.where(den >= len(chosen) / 2)).loc[months.year == year]
        score.loc[comp.index] = comp
    return score, picks


def main() -> None:
    """walk-forward の合成を設定ごとに評価して記録し、年ごとの選択を保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    built = build_scores()
    picks_all = {key: picks for key, (_, picks) in built.items()}
    (OUT / "picks.json").write_text(json.dumps(picks_all, indent=1, ensure_ascii=False))
    for key, picks in picks_all.items():
        print(f"--- {key}")
        for y, ch in picks.items():
            print(y, ", ".join(f"{n}{'+' if s > 0 else '-'}" for n, s in ch))
    weights = {}
    for key, (score, _) in built.items():
        weights[key] = hysteresis_portfolio(
            score, enter=0.9, exit=0.7, rebalance="drift"
        )
        weights[f"{key}_full20"] = hysteresis_portfolio(
            score, enter=0.8, exit=0.8, rebalance="full"
        )
    evals = evaluate_many(weights)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals).round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
