"""t026: 1 か月で買い切れない銘柄の新規組入を小さくする（売買代金 20 日分を上限、運用額 2.5 億ドル）。

スコアは t014 の本命のまま。組み方も t014（上位 10% で買い 30% 未満で売る、新規は等ウェイトの目標、継続保有は
ドリフト）のまま、**新規に買う銘柄だけ** に ``min(20 × ADV / 2.5 億ドル, 5%)`` の上限をかけ、超えた分を
決めた順（ほかの新規 → 削られた継続保有 → 継続保有）に配る（:mod:`.cap`）。

- **採用の条件（結果を見る前に決めた。round4_plan.json の t026）**
  - 本命（主指標、両方）: (1) t014 との同じ月どうしの差（切り捨てた台帳 ``at_excess_rs``）が平均で正、
    Newey–West t ≥ 1、3 つのサブ期間のうち 2 つ以上で正。(2) ほかの 9 スコアを標準の組み方
    （0.90 / 0.70、ドリフト）+ 同じ上限で組み直し、保存済みの monthly.csv と比べて、差が正のものが 7 つ以上、
    かつ差の平均が正。
  - 容量の部品（本命が通らないときだけ）: (i) t014 との差 ≥ −0.30、かつ 9 スコアの差の平均 ≥ −0.30。
    (ii) インパクト控除後（月次の ``at_excess_rs − impact``、2.5 億ドル）の t014 との差が平均で正かつ
    NW t ≥ 2、9 スコアのうち 8 つ以上でインパクト控除後が改善。
  - 確認（:mod:`.guards` で先に済ませる）: 上限を外すと t014 と 9 スコアの保存済みのウェイトを完全に再現する。
- **診断（t014 のスコアだけ。本命には昇格させない）**: (1) 上限の代わりに除外、(2) 売買代金 10 日分、
  (3) t020 の組み方（0.80 / 0.50）+ 20 日分の上限を t020 の保存済みの本命と比べる。

実行（確認の後に。数分）::

    uv run python -m auto_research.tools.slot -- python -m auto_research.t026_feasibility_cap.guards
    uv run python -m auto_research.tools.slot -- python -m auto_research.t026_feasibility_cap.run
"""

from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data, ml
from auto_research.common.evaluate import (
    compare_monthly,
    drifted_weights,
    evaluate,
    evaluate_many,
    finish_trial,
    impact_series,
    metrics_frame,
    trial_monthly,
)
from auto_research.t026_feasibility_cap.cap import CapBuild, capped_portfolio

TRIAL = "t026"
NAME = "feasibility_cap"
PARENT = "t014"
SUMMARY = (
    "t014 のまま、新規に買う銘柄だけを売買代金 20 日分（運用額 2.5 億ドル）と 5% の小さい方までに抑え、"
    "超えた分はほかの新規の買い・削られた継続保有・継続保有の順に配る"
)
OUT = Path(__file__).resolve().parent / "output"
#: スコアに依らないことを確かめるスコア（t014 以外の 9 つ。各トライの本命）
PANEL: tuple[str, ...] = (
    "t002",
    "t004",
    "t009",
    "t016",
    "t017",
    "t018",
    "t019",
    "t021",
    "t022",
)
#: 本命の採用: 9 スコアのうち差が正であるべき数
MIN_WINS = 7
#: 容量の部品: 差の下限（%/年）
FALLBACK_FLOOR = -0.30
#: 容量の部品: インパクト控除後の差の NW t の下限
FALLBACK_NET_T = 2.0
#: 容量の部品: インパクト控除後が改善すべきスコアの数
FALLBACK_NET_WINS = 8
#: インパクトを試算する運用額（USD）
AUMS: tuple[float, ...] = (25e6, 50e6, 100e6, 250e6)
#: t020 の組み方（入る / 出る閾値）
T020_BUILD: tuple[float, float] = (0.80, 0.50)
#: 組入後の超過を見る月数
HORIZONS: tuple[int, ...] = (1, 3, 12)
#: 「後でユニバースから外れる」とみなす月数
LEAVE_WINDOW = 12
#: 表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag_rs",
    "dev_tax_drag",
    "dev_cost_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_n_hold",
    "dev_liq_days",
    "dev_ex_vs_ew",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]


def forbid_training() -> None:
    """学習のキャッシュが無いときに LightGBM を黙って学習し始めないよう、学習の関数を差し替える。

    このトライは保存済みの学習スコア（``cache/ml``）だけを使う。キャッシュが欠けていれば例外にして止める
    （LightGBM の学習は ``--lock ml`` の下でしか走らせない約束のため）。``common/ml.py`` のファイルは変えない。

    Returns:
        None

    Examples:
        >>> forbid_training()  # doctest: +SKIP
    """

    def _no_training(*args: object, **kwargs: object) -> pd.DataFrame:
        raise RuntimeError("学習スコアのキャッシュが無い（t026 は学習しない）")

    ml.walkforward = _no_training  # type: ignore[assignment]


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの本命の保存済みウェイト（``{trial}_*/output/weights.pkl``）。

    Args:
        trial (str): トライ ID（例 ``"t014"``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Raises:
        FileNotFoundError: ``weights.pkl`` が無いとき。

    Examples:
        >>> saved_weights("t014").shape[0] > 100  # doctest: +SKIP
        True
    """
    hits = sorted(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl"))
    if not hits:
        raise FileNotFoundError(trial)
    return pd.read_pickle(hits[0])


def load_scores() -> dict[str, pd.DataFrame]:
    """t014 の本命スコアと、9 スコア（``t023_rank_weight.run.check_scores``）。

    Returns:
        dict[str, pd.DataFrame]: ``"t014"`` と :data:`PANEL` の各トライ ID → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(load_scores())[:2]  # doctest: +SKIP
        ['t002', 't004']
    """
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run")
    t023 = importlib.import_module("auto_research.t023_rank_weight.run")
    panel = t023.check_scores()
    return {"t014": t014.scores()["main"], **{k: panel[k] for k in PANEL}}


def dev_mean(monthly: pd.DataFrame, col: str) -> float:
    """開発期間（スコア月 2009-01〜2021-12）の月次の平均 × 1200（%/年）。

    Args:
        monthly (pd.DataFrame): スコア月 × 系列。
        col (str): 列名。

    Returns:
        float: 平均（%/年）。

    Examples:
        >>> dev_mean(trial_monthly("t014"), "at_excess_rs")  # doctest: +SKIP
    """
    return float(monthly[col].loc[config.EVAL_START : config.DEV_END].mean() * 1200)


def with_net(monthly: pd.DataFrame) -> pd.DataFrame:
    """インパクト控除後の超過の列 ``at_excess_rs_net = at_excess_rs − impact``（2.5 億ドル）を足す。

    Args:
        monthly (pd.DataFrame): ``at_excess_rs`` と ``impact`` の列を持つ月次系列。

    Returns:
        pd.DataFrame: 列を足したコピー。

    Examples:
        >>> with_net(trial_monthly("t014"))["at_excess_rs_net"].notna().any()  # doctest: +SKIP
        True
    """
    return monthly.assign(at_excess_rs_net=monthly["at_excess_rs"] - monthly["impact"])


def paired(new: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    """同じ月どうしの差（切り捨てた台帳・従来の台帳・インパクト控除後）を ``compare_monthly`` でまとめる。

    Args:
        new (pd.DataFrame): 新しい組み方の月次系列。
        base (pd.DataFrame): 比べる相手の月次系列。

    Returns:
        dict[str, float]: ``dev_diff_parent_rs``・``_t``・``dev_sub_wins_rs``、従来の台帳の
        ``dev_diff_parent``・``_t``・``dev_sub_wins``、インパクト控除後の ``dev_diff_parent_rs_net``・``_t``・
        ``dev_sub_wins_rs_net``。

    Examples:
        >>> paired(ev.monthly, trial_monthly("t014"))["dev_diff_parent_rs"]  # doctest: +SKIP
    """
    return {
        **compare_monthly(new, base, "at_excess_rs"),
        **compare_monthly(new, base),
        **compare_monthly(with_net(new), with_net(base), "at_excess_rs_net"),
    }


def capacity_table(
    weights: dict[str, pd.DataFrame], excess: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """運用額ごとのインパクトと、控除後の超過（a04 と同じ ``impact_series``、開発期間、%/年）。

    上限は 2.5 億ドルで決めたまま（運用額ごとに組み直さない）。

    Args:
        weights (dict[str, pd.DataFrame]): 名前 → ウェイト。
        excess (dict[str, tuple[float, float]]): 名前 → （``dev_at_excess_rs``、``dev_at_excess``）。

    Returns:
        pd.DataFrame: 行 = 名前、列 = ``impact_{25,50,100,250}M``、``net_rs_*``（切り捨てた台帳 − インパクト）、
        ``net_*``（従来の台帳 − インパクト）。

    Examples:
        >>> capacity_table({"t014": w}, {"t014": (6.44, 7.74)})  # doctest: +SKIP
    """
    rtn = data.returns()
    rows = {}
    for name, w in weights.items():
        pre = drifted_weights(w, rtn)
        rs, legacy = excess[name]
        row = {"at_excess_rs": rs, "at_excess": legacy}
        for aum in AUMS:
            imp = impact_series(w, pre, aum_usd=aum)["impact"]
            ann = float(imp.loc[config.EVAL_START : config.DEV_END].mean() * 1200)
            tag = f"{aum / 1e6:.0f}M"
            row[f"impact_{tag}"] = ann
            row[f"net_rs_{tag}"] = rs - ann
            row[f"net_{tag}"] = legacy - ann
        rows[name] = row
    return pd.DataFrame(rows).T


def capped_by_year(build: CapBuild) -> pd.DataFrame:
    """暦年ごとの、上限にかかった新規の買い（件数・ウェイト・新規の買いのウェイトに占める割合）。

    ウェイトはポートフォリオ比（%）を月で足したもの。``share`` は「上限を超えた分 ÷ 新規の買いの w0」。
    2008 年は助走（評価しない）。最後に開発期間（2009〜2021）の合計の行を足す。

    Args:
        build (CapBuild): :func:`capped_portfolio` の結果。

    Returns:
        pd.DataFrame: 行 = 暦年（と ``dev``）、列 = 件数・ウェイト・割合・配り先ごとの量など。

    Examples:
        >>> capped_by_year(build).loc["dev", "share"]  # doctest: +SKIP
    """
    m = build.months.copy()
    m["months_capped"] = (m["n_capped"] > 0).astype(float)
    m["months_reselect"] = (m["reselect"] > 0).astype(float)
    m["months_leftover"] = (m["leftover"] > 0).astype(float)
    m["months_trim"] = (m["w_max"] > config.MAX_WEIGHT + 1e-12).astype(float)
    cols = [
        "n_new",
        "n_capped",
        "n_zero",
        "n_missing",
        "n_dropped",
        "w_new",
        "w_capped0",
        "excess",
        "to_new",
        "to_restore",
        "to_cont",
        "leftover",
        "months_capped",
        "months_reselect",
        "months_leftover",
        "months_trim",
    ]
    by_year = m[cols].groupby(m.index.year).sum()
    by_year.index = by_year.index.astype(str)
    dev = m.loc[config.EVAL_START : config.DEV_END, cols].sum().rename("dev")
    out = pd.concat([by_year, dev.to_frame().T])
    for c in ("w_new", "w_capped0", "excess", "to_new", "to_restore", "to_cont"):
        out[c] = out[c] * 100
    out["leftover"] = out["leftover"] * 100
    out["share"] = out["excess"] / out["w_new"]
    return out


def post_entry(events: pd.DataFrame, bm: pd.Series) -> pd.DataFrame:
    """新規の買いの、組入後 ``h`` か月の超過（銘柄のリターン − BM、月次の和、%）を、上限の有無で比べる。

    スコア月 t の組入なら、月 t+1〜t+h のリターンを使う。リターンが無い月（ユニバースから外れた後など）は
    超過 0（売って BM を持ったとみなす）。``h`` か月がそろわない組入（終わりの近く）は除く。
    開発期間（2009-01〜2021-12）の組入だけ。

    Args:
        events (pd.DataFrame): :attr:`CapBuild.events`。
        bm (pd.Series): スコア月 → 翌月の BM リターン（``Evaluation.monthly["bm"]``）。

    Returns:
        pd.DataFrame: 行 = グループ（``capped``: 上限で小さくした、``zero``: ADV が無く買わなかった、
        ``not_capped``、``all``）、列 = ``n_h``、``mean_h``（%）、``wmean_h``（上限を超えた分で加重、%）。

    Examples:
        >>> post_entry(build.events, ev.monthly["bm"])  # doctest: +SKIP
    """
    ev = events[
        (events["t"] >= config.EVAL_START) & (events["t"] <= config.DEV_END)
    ].copy()
    months = data.score_months()
    r_next = data.returns("rtn").copy()
    r_next.index = r_next.index - pd.offsets.MonthEnd(1)
    ex = r_next.reindex(index=months).sub(bm.reindex(months), axis=0)
    groups = {
        "capped": ev["capped"] & ~ev["zero"],
        "zero": ev["zero"],
        "not_capped": ~ev["capped"],
        "all": pd.Series(True, index=ev.index),
    }
    rows: dict[str, dict[str, float]] = {g: {} for g in groups}
    for h in HORIZONS:
        cum = ex.fillna(0.0).rolling(h).sum().shift(-(h - 1))
        cum = cum.reindex(columns=cum.columns.union(pd.Index(ev["bid"].unique())))
        last_ok = months[months <= config.DEV_END][-h]
        val = np.array(
            [
                cum.at[t, b] if t <= last_ok else np.nan
                for t, b in zip(ev["t"], ev["bid"], strict=True)
            ]
        )
        weight = (ev["w0"] - ev["cap"]).clip(lower=0.0).to_numpy()
        for g, mask in groups.items():
            ok = mask.to_numpy() & np.isfinite(val)
            rows[g][f"n_{h}"] = float(ok.sum())
            rows[g][f"mean_{h}"] = float(val[ok].mean() * 100) if ok.any() else np.nan
            wsum = weight[ok].sum()
            rows[g][f"wmean_{h}"] = (
                float((val[ok] * weight[ok]).sum() / wsum * 100) if wsum > 0 else np.nan
            )
    return pd.DataFrame(rows).T


def leaving_mask(months: pd.DatetimeIndex, window: int = LEAVE_WINDOW) -> pd.DataFrame:
    """スコア月 t にユニバースにいて、t+1〜t+``window`` のどこかで外れる銘柄の印。

    開発期間の終わりより先は分からないので、外れないとみなす（2021 年の値は小さめに出る）。

    Args:
        months (pd.DatetimeIndex): スコア月。
        window (int): 何か月先までを見るか。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の真偽。

    Examples:
        >>> leaving_mask(data.score_months()).sum(axis=1).mean()  # doctest: +SKIP
    """
    mem = data.members()
    out = pd.DataFrame(False, index=mem.index, columns=mem.columns)
    for k in range(1, window + 1):
        out |= ~mem.shift(-k, fill_value=True)
    out &= mem
    return out.reindex(index=months).fillna(False).astype(bool)


def contributions(
    w_new: pd.DataFrame, w_base: pd.DataFrame, bm: pd.Series
) -> pd.Series:
    """ウェイトの差 ``Δw = w_new − w_base`` による税控除前の超過の差の内訳（開発期間、%/年）。

    ``Σ Δw_i · r_i`` は税控除前の超過の差そのもの（BM は打ち消し合う）。これを、t014 より小さく持った銘柄
    （Δw < 0、主に上限にかかった銘柄）と大きく持った銘柄（Δw > 0、配り先）、12 か月以内にユニバースから
    外れる銘柄とそれ以外に分ける。外れる銘柄の、両者の平均ウェイトと超過への寄与（``w · (r − BM)``）も返す
    （t025 の「除外が決まった銘柄を早めに売る」と重なる部分の目安）。

    Args:
        w_new (pd.DataFrame): 新しい組み方のウェイト。
        w_base (pd.DataFrame): t014 のウェイト。
        bm (pd.Series): スコア月 → 翌月の BM リターン。

    Returns:
        pd.Series: 内訳（%/年。ウェイトは %）。

    Examples:
        >>> contributions(build.weights, saved_weights("t014"), ev.monthly["bm"])  # doctest: +SKIP
    """
    months = data.score_months()
    months = months[(months >= config.EVAL_START) & (months <= config.DEV_END)]
    cols = w_new.columns.union(w_base.columns)
    wn = w_new.reindex(index=months, columns=cols).fillna(0.0)
    wb = w_base.reindex(index=months, columns=cols).fillna(0.0)
    r_next = data.returns("rtn").copy()
    r_next.index = r_next.index - pd.offsets.MonthEnd(1)
    r = r_next.reindex(index=months, columns=cols).fillna(0.0)
    b = bm.reindex(months)
    dw = wn - wb
    leave = leaving_mask(months).reindex(columns=cols).fillna(False).astype(bool)
    ex = r.sub(b, axis=0)

    def ann(x: pd.DataFrame) -> float:
        return float(x.sum(axis=1).mean() * 1200)

    return pd.Series(
        {
            "gross_diff": ann(dw * r),
            "from_underweights": ann(dw.clip(upper=0.0) * r),
            "from_overweights": ann(dw.clip(lower=0.0) * r),
            "from_leaving_12m": ann((dw * r).where(leave, 0.0)),
            "from_staying": ann((dw * r).where(~leave, 0.0)),
            "w_leaving_base": float(wb.where(leave, 0.0).sum(axis=1).mean() * 100),
            "w_leaving_new": float(wn.where(leave, 0.0).sum(axis=1).mean() * 100),
            "excess_leaving_base": ann((wb * ex).where(leave, 0.0)),
            "excess_leaving_new": ann((wn * ex).where(leave, 0.0)),
        }
    )


def overshoot(build: CapBuild) -> dict[str, float]:
    """上限にかかった新規の買いの、最終のウェイト（``enforce_cap`` の後）が上限を超えた度合い。

    判断（水位合わせ）の時点では必ず上限以下（:mod:`.cap` で毎月確かめる）。最終のウェイトが上限を超えるのは、
    ドリフトで 5% を超えた継続保有を ``enforce_cap`` が切り詰めて全体に比例して配る月（t014 と同じ処理）と、
    配りきれない分を正規化で戻す月だけ。

    Args:
        build (CapBuild): :func:`capped_portfolio` の結果。

    Returns:
        dict[str, float]: ``n_events``（上限で小さくした件数）、``max_ratio``・``mean_ratio``（最終 ÷ 上限 − 1）、
        ``share_over``（1e-9 を超えて上回った件数の割合）。

    Examples:
        >>> overshoot(build)["max_ratio"]  # doctest: +SKIP
    """
    ev = build.events
    ev = ev[ev["capped"] & ~ev["zero"] & ~ev["dropped"]]
    if ev.empty:
        return {
            "n_events": 0.0,
            "max_ratio": 0.0,
            "mean_ratio": 0.0,
            "share_over": 0.0,
        }
    w = build.weights
    final = np.array(
        [w.at[t, b] for t, b in zip(ev["t"], ev["bid"], strict=True)], dtype=float
    )
    ratio = final / ev["cap"].to_numpy() - 1.0
    return {
        "n_events": float(len(ev)),
        "max_ratio": float(ratio.max()),
        "mean_ratio": float(ratio.mean()),
        "share_over": float((ratio > 1e-9).mean()),
    }


def numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """数として読める列を float にする（文字の列はそのまま）。CSV の ``float_format`` を効かせるため。

    Args:
        frame (pd.DataFrame): 値の型が混ざった表（``pd.DataFrame(dict).T`` など）。

    Returns:
        pd.DataFrame: 数の列を float にしたコピー。

    Examples:
        >>> numeric(pd.DataFrame({"a": ["x", 1.0]}).T).dtypes.tolist()
        [dtype('O'), dtype('float64')]
    """
    out = frame.copy()
    for c in out.columns:
        conv = pd.to_numeric(out[c], errors="coerce")
        if conv.notna().sum() == out[c].notna().sum():
            out[c] = conv.astype(float)
    return out


def read_guards() -> dict:
    """:mod:`.guards` の結果（``output/guards.json``）を読む。確認が通っていなければ止める。

    Returns:
        dict: 確認の結果。

    Raises:
        SystemExit: ファイルが無いか、確認が通っていないとき。

    Examples:
        >>> read_guards()["pass"]  # doctest: +SKIP
        True
    """
    path = OUT / "guards.json"
    if not path.exists():
        raise SystemExit("先に guards を走らせること（output/guards.json が無い）")
    g = json.loads(path.read_text())
    if not g.get("pass"):
        raise SystemExit("確認が通っていない（output/guards.json）。結果は読まない")
    return g


def main() -> None:
    """t014 と 9 スコアに上限をかけて比べ、採否を決め、t014 × 上限を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    guards = read_guards()
    forbid_training()
    scores = load_scores()
    t014 = scores["t014"]

    # 1. 組み立て（本命・9 スコア・診断）
    builds: dict[str, CapBuild] = {"main": capped_portfolio(t014)}
    for k in PANEL:
        builds[f"{k}_cap"] = capped_portfolio(scores[k])
    builds["diag_exclude"] = capped_portfolio(t014, mode="exclude")
    builds["diag_cap10"] = capped_portfolio(t014, days=10.0)
    builds["diag_t020_cap"] = capped_portfolio(t014, *T020_BUILD)
    # 保存済みを比べる相手にできないスコアは、0.90 / 0.70 で組み直した版を相手にする
    fresh = [k for k in PANEL if not guards["base_saved"][k]]
    fresh_w = {
        f"{k}_base": capped_portfolio(scores[k], mode="off").weights for k in fresh
    }
    if not guards["t020_base_saved"]:
        fresh.append("t020")
        fresh_w["t020_base"] = capped_portfolio(t014, *T020_BUILD, mode="off").weights
    print("比べる相手を組み直したスコア:", fresh or "なし", flush=True)

    # 2. 評価
    ev_main = evaluate(builds["main"].weights, NAME)
    others = {k: b.weights for k, b in builds.items() if k != "main"}
    evals = evaluate_many({**others, **fresh_w}, n_jobs=4)

    # 3. t014 との差（本命の条件 1、容量の条件 (i)(ii) の t014 分）
    base14 = trial_monthly(PARENT)
    diff = paired(ev_main.monthly, base14)
    print(pd.Series(diff).round(4).to_string(), flush=True)

    # 4. 9 スコア（本命の条件 2、容量の条件 (i)(ii) の 9 スコア分）
    rows = {}
    for k in PANEL:
        base = (
            trial_monthly(k) if guards["base_saved"][k] else evals[f"{k}_base"].monthly
        )
        ev = evals[f"{k}_cap"]
        d = paired(ev.monthly, base)
        bk = builds[f"{k}_cap"].months.loc[config.EVAL_START : config.DEV_END]
        rows[k] = {
            "base": "saved" if guards["base_saved"][k] else "fresh",
            "base_rs": dev_mean(base, "at_excess_rs"),
            "cap_rs": ev.metrics["dev_at_excess_rs"],
            "diff_rs": d["dev_diff_parent_rs"],
            "diff_rs_t": d["dev_diff_parent_rs_t"],
            "wins_rs": d["dev_sub_wins_rs"],
            "diff_legacy": d["dev_diff_parent"],
            "diff_legacy_t": d["dev_diff_parent_t"],
            "impact_base": dev_mean(base, "impact"),
            "impact_cap": ev.metrics["dev_impact"],
            "diff_net": d["dev_diff_parent_rs_net"],
            "diff_net_t": d["dev_diff_parent_rs_net_t"],
            "turnover_cap": ev.metrics["dev_turnover"],
            "n_capped": float(bk["n_capped"].sum()),
            "capped_share": float(bk["excess"].sum() / bk["w_new"].sum()),
        }
    panel = numeric(pd.DataFrame(rows).T)
    panel.to_csv(OUT / "panel.csv", float_format="%.4f")
    print(panel.to_string(), flush=True)
    num = panel[["diff_rs", "diff_net"]].astype(float)
    wins = int((num["diff_rs"] > 0).sum())
    mean_rs = float(num["diff_rs"].mean())
    net_wins = int((num["diff_net"] > 0).sum())

    # 5. 判定
    c1 = (
        diff["dev_diff_parent_rs"] > 0
        and diff["dev_diff_parent_rs_t"] >= 1
        and diff["dev_sub_wins_rs"] >= 2
    )
    c2 = wins >= MIN_WINS and mean_rs > 0
    primary = c1 and c2
    fb_i = diff["dev_diff_parent_rs"] >= FALLBACK_FLOOR and mean_rs >= FALLBACK_FLOOR
    fb_net = (
        diff["dev_diff_parent_rs_net"] > 0
        and diff["dev_diff_parent_rs_net_t"] >= FALLBACK_NET_T
    )
    fb_ii = fb_net and net_wins >= FALLBACK_NET_WINS
    fallback = (not primary) and fb_i and fb_ii
    adopted = primary or fallback
    adopted_as = "main" if primary else ("capacity_layer" if fallback else "none")

    # 6. 診断（t014 のスコアだけ）
    base20 = (
        trial_monthly("t020")
        if guards["t020_base_saved"]
        else evals["t020_base"].monthly
    )
    refs = {PARENT: base14, "t020": base20}
    diag_rows = {}
    for k, ref in (
        ("diag_exclude", PARENT),
        ("diag_cap10", PARENT),
        ("diag_t020_cap", "t020"),
    ):
        ev = evals[k]
        d = paired(ev.monthly, refs[ref])
        diag_rows[k] = {
            "vs": ref,
            **{key: ev.metrics.get(key, np.nan) for key in KEYS},
            **d,
        }
    diag = numeric(pd.DataFrame(diag_rows).T)
    diag.to_csv(OUT / "diagnostics.csv", float_format="%.4f")

    # 7. 比較の表（t014・t020 は results.csv の値）
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    table = {
        "t014": {key: res.loc[PARENT, key] for key in KEYS},
        "main": {
            **{key: ev_main.metrics.get(key, np.nan) for key in KEYS},
            **diff,
        },
        **{k: dict(v) for k, v in diag_rows.items()},
        "t020": {key: res.loc["t020", key] for key in KEYS},
    }
    compare = numeric(pd.DataFrame(table).T)
    compare.to_csv(OUT / "compare.csv", float_format="%.4f")

    # 8. 運用額ごとのインパクト（上限は 2.5 億ドルで決めたまま）
    w_sets = {
        "t014": saved_weights(PARENT),
        "main": builds["main"].weights,
        "diag_exclude": builds["diag_exclude"].weights,
        "diag_cap10": builds["diag_cap10"].weights,
        "t020": (
            saved_weights("t020") if guards["t020_base_saved"] else fresh_w["t020_base"]
        ),
        "diag_t020_cap": builds["diag_t020_cap"].weights,
    }
    excess = {
        "t014": (dev_mean(base14, "at_excess_rs"), dev_mean(base14, "at_excess")),
        "main": (
            ev_main.metrics["dev_at_excess_rs"],
            ev_main.metrics["dev_at_excess"],
        ),
        "t020": (dev_mean(base20, "at_excess_rs"), dev_mean(base20, "at_excess")),
        **{
            k: (evals[k].metrics["dev_at_excess_rs"], evals[k].metrics["dev_at_excess"])
            for k in ("diag_exclude", "diag_cap10", "diag_t020_cap")
        },
    }
    cap_table = capacity_table(w_sets, excess)
    for k, ref in (
        ("main", "t014"),
        ("diag_exclude", "t014"),
        ("diag_cap10", "t014"),
        ("diag_t020_cap", "t020"),
    ):
        for aum in AUMS:
            tag = f"{aum / 1e6:.0f}M"
            cap_table.loc[k, f"removed_{tag}"] = 1.0 - (
                cap_table.loc[k, f"impact_{tag}"] / cap_table.loc[ref, f"impact_{tag}"]
            )
    cap_table.to_csv(OUT / "capacity.csv", float_format="%.4f")
    print(cap_table.round(3).to_string(), flush=True)
    imp_check = abs(
        cap_table.loc["main", "impact_250M"] - ev_main.metrics["dev_impact"]
    )

    # 9. 上限がかかった新規の買い・組入後の超過・ウェイトの差の内訳
    main_build = builds["main"]
    by_year = capped_by_year(main_build)
    by_year.to_csv(OUT / "capped_by_year.csv", float_format="%.4f")
    print(by_year.round(3).to_string(), flush=True)
    main_build.months.to_csv(OUT / "months.csv", float_format="%.6g")
    main_build.events.to_csv(OUT / "events.csv", index=False, float_format="%.6g")
    bm = ev_main.monthly["bm"]
    pe = post_entry(main_build.events, bm)
    pe.to_csv(OUT / "post_entry.csv", float_format="%.4f")
    print(pe.round(3).to_string(), flush=True)
    contrib = contributions(main_build.weights, saved_weights(PARENT), bm)
    contrib.to_csv(OUT / "contrib.csv", float_format="%.4f", header=["value"])
    print(contrib.round(3).to_string(), flush=True)
    over = overshoot(main_build)
    extra = {
        "overshoot": over,
        "impact_250M_check": imp_check,
        "fresh_bases": fresh,
        "gross_diff_check": float(
            dev_mean(ev_main.monthly, "gross_excess") - dev_mean(base14, "gross_excess")
        ),
    }
    (OUT / "extra.json").write_text(json.dumps(extra, indent=1))
    print(extra, flush=True)

    # 10. 判定の記録
    lines = [
        "PRIMARY (main metric = dev_at_excess_rs; both required)",
        (
            f"(1) vs t014: diff_rs={diff['dev_diff_parent_rs']:.4f} "
            f"t={diff['dev_diff_parent_rs_t']:.3f} "
            f"wins={diff['dev_sub_wins_rs']:.0f}/3 [need >0, >=1, >=2] ok={c1}"
        ),
        (
            f"(2) panel: wins={wins}/{len(PANEL)} mean_diff_rs={mean_rs:.4f} "
            f"[need >={MIN_WINS}, >0] ok={c2}"
        ),
        f"primary={primary}",
        "CAPACITY-LAYER FALLBACK (used only if primary fails)",
        (
            f"(i) t014 diff_rs={diff['dev_diff_parent_rs']:.4f} [>= {FALLBACK_FLOOR}] "
            f"panel mean_diff_rs={mean_rs:.4f} [>= {FALLBACK_FLOOR}] ok={fb_i}"
        ),
        (
            "(ii) impact-adjusted rs at $250M vs t014: "
            f"diff={diff['dev_diff_parent_rs_net']:.4f} "
            f"t={diff['dev_diff_parent_rs_net_t']:.3f} "
            f"[need >0, >={FALLBACK_NET_T}] ok={fb_net}; "
            f"panel improves={net_wins}/{len(PANEL)} "
            f"[need >={FALLBACK_NET_WINS}] ok={fb_ii}"
        ),
        f"fallback={fallback} (evaluated={not primary})",
        "GUARDS (output/guards.json)",
        (
            f"identity t014 max|dw|={guards['identity']['t014']:.3g} "
            f"panel bases saved={sum(guards['base_saved'].values())}/{len(PANEL)} "
            f"fresh={fresh or 'none'} pass={guards['pass']}"
        ),
        "LEGACY (reported, not used)",
        (
            f"legacy diff vs t014: {diff['dev_diff_parent']:.4f} "
            f"(t={diff['dev_diff_parent_t']:.3f}, "
            f"wins={diff['dev_sub_wins']:.0f}); panel legacy mean="
            f"{float(panel['diff_legacy'].astype(float).mean()):.4f}"
        ),
        f"adopted={adopted}",
        f"adopted_as={adopted_as}",
    ]
    decision = "\n".join(lines) + "\n"
    (OUT / "decision.txt").write_text(decision)
    print(decision, flush=True)
    print(
        metrics_frame({"main": ev_main, **evals}, KEYS).round(3).to_string(), flush=True
    )

    # 11. 記録（results.csv）
    if primary:
        suffix = "（採用）"
    elif fallback:
        suffix = (
            "。主指標の基準は満たさず、運用額 1 億ドル以上の容量の部品として（採用）"
        )
    else:
        suffix = "（不採用）"
    variants = {k: evals[k] for k in others}
    ev_rec = finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + suffix,
        builds["main"].weights,
        OUT,
        variants=variants,
        score=t014,
    )
    same = ev_rec.metrics["dev_at_excess_rs"] == ev_main.metrics["dev_at_excess_rs"]
    print(f"finish_trial の評価が判定に使った評価と一致: {same}", flush=True)


if __name__ == "__main__":
    main()
