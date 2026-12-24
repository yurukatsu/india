"""t029: 広い帯（上位 20% で買い 50% 未満で売る）が t014 だけの当たりでないかを確かめる。

第 4 ラウンドの族 (c)（容量の選択）。判断するのは「広い帯は信頼できる」かどうかで、t030 が使う。
仕様・採用の条件・確認・診断は ``README.md``（結果を見る前に書いた）と ``round4_plan.json`` の t029 にある。

- **Part A**: t014 以外の 9 スコア（t002、t004、t009、t016〜t019、t021、t022）に広い帯
  （``hysteresis_portfolio(score, 0.80, 0.50, "drift")``）を当て、各スコアの保存済みの本命（0.90 / 0.70）と、
  税の履歴を切り捨てた台帳の税後超過（``at_excess_rs``）の同じ月どうしの差を取る。
- **Part B**: 帯の格子（入る 0.75〜0.95 × 出る 0.4〜0.8 のうち出る ≤ 入る の 24 点）を、プールの 9 スコア
  （t002、t009、t014、t016〜t019、t021、t022）すべてで組んで評価する（216 本）。毎年 12 月（2010〜2020）に、
  スコア月 2009-01〜その年 11 月の成績の 9 スコア平均で台地の中央を選び、翌年 1〜12 月に使う。t014 のスコアで
  その経路をたどったポートフォリオを本命として記録する（毎年選び直す手順そのものは採用しない）。
- **採用の条件（4 つすべて）**: (a) Part A の差の平均が正で 6/9 以上が正、(b) 9 スコアの差の平均が 2/3 以上の
  サブ期間で正、(c) 11 回の選択のうち 8 回以上で出る閾値 ≤ 0.6、(d) 税（切り捨てた台帳）の減り幅の平均
  ≥ 0.30 %/年、かつ 2.5 億ドルでのインパクトが 0.75 倍以下のスコアが 8/9 以上。

実行（確認 → 本命。どちらも重いのでスロットを通す）::

    uv run python -m auto_research.tools.slot -- python -m auto_research.t029_band_credibility.guards
    uv run python -m auto_research.tools.slot -- python -m auto_research.t029_band_credibility.run
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import pickle
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data, ml
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    evaluate_many,
    finish_trial,
    metrics_frame,
    trial_monthly,
    window_metrics,
)
from auto_research.common.portfolio import (
    BuildState,
    band_rebalance,
    cs_pct,
    fallback_weights,
    hysteresis_portfolio,
    run_builder,
    select_hysteresis,
)

TRIAL = "t029"
NAME = "band_credibility"
PARENT = "t014"
SUMMARY = (
    "t014 のスコアのまま帯（入る / 出る閾値）を毎年 12 月に 9 スコアの格子の台地で選び直す walk-forward の経路を"
    "記録し、広い帯（上位 20% で買い 50% 未満で売る）が容量の選択として信頼できるかを、ほかの 9 スコアでの比較と"
    " walk-forward の選択で判定"
)
OUT = Path(__file__).resolve().parent / "output"

#: 格子の入る閾値（行）
ENTERS: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95)
#: 格子の出る閾値（列）
EXITS: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8)
#: 本来の帯（t002 以降の本命の組み方）
BASE: tuple[float, float] = (0.90, 0.70)
#: 広い帯（t020 の本命）
WIDE: tuple[float, float] = (0.80, 0.50)
#: Part B のプール（t004 はシグナルを開発期間全体で選んだので外す）
POOL: tuple[str, ...] = (
    "t002",
    "t009",
    "t014",
    "t016",
    "t017",
    "t018",
    "t019",
    "t021",
    "t022",
)
#: Part A の 9 スコア（t014 以外。t014 の組は表に載せるが数えない）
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
#: 12 月の選択の年（Y 年 12 月に選び、Y+1 年に使う）
YEARS: tuple[int, ...] = tuple(range(2010, 2021))
#: 構築と評価の並列数（ほかのトライの学習と同時に走るので 4）
N_JOBS = 4
#: ウェイトが「一致」とみなす最大の差（完全一致の確認）
WEIGHT_TOL = 1e-12
#: 保存済みの monthly.csv（6 桁）との一致の許容（絶対差と相対差の小さいほう）
CSV_TOL = 1e-5
#: 採用の条件の閾値
MIN_WINS_A = 6
MIN_SUB_POS = 2
MAX_WIDE_EXIT = 0.6
MIN_WIDE_YEARS = 8
MIN_TAX_CUT = 0.30
MAX_IMPACT_RATIO = 0.75
MIN_IMPACT_OK = 8
#: 本命の経路を表に出すときの指標
PATH_KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag_rs",
    "dev_tax_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_ir_at",
    "dev_n_hold",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]

#: fork した子プロセスが読むスコア（親で :func:`build_many` が入れる）
_SCORES: dict[str, pd.DataFrame] = {}


def grid_points() -> list[tuple[float, float]]:
    """Part B の格子の点（入る, 出る）。出る ≤ 入る の 24 点。

    計画は「出る < 入る、24 点」と書いているが、厳密に < だと 23 点になる。計画の 24 点・216 本に合う
    「出る ≤ 入る」を使う（t020 の格子にあった (0.80, 0.80) が入り、無効なのは (0.75, 0.80) だけ）。

    Returns:
        list[tuple[float, float]]: (入る, 出る) の一覧（入るの昇順、次に出るの昇順）。

    Examples:
        >>> len(grid_points())
        24
        >>> (0.75, 0.8) in grid_points(), (0.8, 0.8) in grid_points()
        (False, True)
    """
    return [(en, ex) for en in ENTERS for ex in EXITS if ex <= en + 1e-12]


def point_name(key: str, enter: float, exit: float) -> str:
    """スコアと帯から、ポートフォリオの名前を作る。

    Args:
        key (str): スコアのトライ ID（例 ``"t014"``）。
        enter (float): 入る閾値。
        exit (float): 出る閾値。

    Returns:
        str: 例 ``"t014_e0.80_x0.5"``（t020 の格子の名前と同じ書き方）。

    Examples:
        >>> point_name("t014", 0.8, 0.5)
        't014_e0.80_x0.5'
    """
    return f"{key}_e{enter:.2f}_x{exit:.1f}"


def load_scores() -> dict[str, pd.DataFrame]:
    """Part A の 9 スコアと t014 の本命のスコアを、学習のキャッシュから読む。

    このトライでは学習しない。キャッシュが無いと学習が始まってしまうので、読み込みの間だけ
    ``ml.walkforward`` を例外を投げる関数に差し替える（``common/ml.py`` は変えない）。

    Returns:
        dict[str, pd.DataFrame]: トライ ID → 月末 × 銘柄のスコア（t002、t004、t009、t016〜t019、t021、
        t022、t014）。

    Raises:
        RuntimeError: 学習スコアのキャッシュが無いとき。

    Examples:
        >>> sorted(load_scores())  # doctest: +SKIP
        ['t002', 't004', 't009', 't014', 't016', 't017', 't018', 't019', 't021', 't022']
    """
    from auto_research.t014_linear_tree_blend.run import scores as t014_scores
    from auto_research.t023_rank_weight.run import check_scores

    def refuse(*args: object, **kwargs: object) -> pd.DataFrame:
        raise RuntimeError("学習スコアのキャッシュがありません（t029 では学習しない）")

    original = ml.walkforward
    ml.walkforward = refuse
    try:
        out = dict(check_scores())
        out["t014"] = t014_scores()["main"]
    finally:
        ml.walkforward = original
    return out


def _build_one(task: tuple[str, str, float, float]) -> tuple[str, pd.DataFrame]:
    """並列構築用: 1 本のドリフトのヒステリシスのポートフォリオを組む。

    Args:
        task (tuple[str, str, float, float]): (名前, スコアのキー, 入る, 出る)。

    Returns:
        tuple[str, pd.DataFrame]: 名前とウェイト（スコア月 × 銘柄）。
    """
    name, key, enter, exit = task
    w = hysteresis_portfolio(_SCORES[key], enter=enter, exit=exit, rebalance="drift")
    return name, w


def build_many(
    tasks: dict[str, tuple[str, float, float]],
    scores: dict[str, pd.DataFrame],
    n_jobs: int = N_JOBS,
) -> dict[str, pd.DataFrame]:
    """ドリフトのヒステリシスのポートフォリオを、fork したプロセスで並列に組む。

    ``evaluate_many`` と同じく、親でデータとスコアを読み込んでから fork する（子は読み込み済みのものを
    引き継ぐ）。

    Args:
        tasks (dict[str, tuple[str, float, float]]): 名前 → (スコアのキー, 入る, 出る)。
        scores (dict[str, pd.DataFrame]): スコアのキー → 月末 × 銘柄のスコア。
        n_jobs (int): プロセス数（1 なら逐次）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → ウェイト（``tasks`` と同じ順）。

    Examples:
        >>> w = build_many({"t014_e0.90_x0.7": ("t014", 0.9, 0.7)}, scores)  # doctest: +SKIP
    """
    _SCORES.clear()
    _SCORES.update(scores)
    data.universe(), data.members(), data.returns("rtn"), data.monthly("cap")
    items = [(name, key, en, ex) for name, (key, en, ex) in tasks.items()]
    if n_jobs <= 1 or len(items) <= 1:
        return dict(_build_one(it) for it in items)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(items)), mp_context=ctx) as ex:
        return dict(ex.map(_build_one, items))


def path_portfolio(
    score: pd.DataFrame,
    schedule: pd.DataFrame,
    min_n: int = config.MIN_HOLDINGS,
) -> pd.DataFrame:
    """月ごとに帯（入る, 出る）を変えるドリフトのヒステリシスのポートフォリオ（walk-forward の経路）。

    ``hysteresis_portfolio(score, enter, exit, rebalance="drift")`` の判断と同じ手順で、閾値だけを
    ``schedule`` から月ごとに取る。保有は引き継ぎ、新しい出る閾値はその月から効き、切り替えの売買は
    ``run_builder`` の中で実際に行う。帯を一定にすると ``hysteresis_portfolio`` と完全に一致する。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。
        schedule (pd.DataFrame): スコア月 × ``enter`` / ``exit``（全スコア月を含むこと）。
        min_n (int): 最小銘柄数。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Raises:
        KeyError: ``schedule`` に無いスコア月があるとき。

    Examples:
        >>> sched = constant_schedule(0.9, 0.7)  # doctest: +SKIP
        >>> path_portfolio(score, sched).equals(hysteresis_portfolio(score, 0.9, 0.7, rebalance="drift"))  # doctest: +SKIP
        True
    """
    pct_all = cs_pct(score)

    def decide(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        if len(pct) < min_n:
            return fallback_weights(s, min_n)
        enter = float(schedule.at[s.t, "enter"])
        exit = float(schedule.at[s.t, "exit"])
        chosen = select_hysteresis(pct, s.pre.index, enter, exit, min_n)
        tgt = pd.Series(1.0 / len(chosen), index=chosen)
        if s.pre.empty:
            return tgt
        return band_rebalance(tgt, s.pre, np.inf)

    return run_builder(decide)


def constant_schedule(
    enter: float, exit: float, months: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """全月で同じ帯の予定表。

    Args:
        enter (float): 入る閾値。
        exit (float): 出る閾値。
        months (pd.DatetimeIndex | None): スコア月（既定は :func:`data.score_months`）。

    Returns:
        pd.DataFrame: スコア月 × ``enter`` / ``exit``。

    Examples:
        >>> m = pd.date_range("2008-01-31", periods=2, freq=pd.offsets.MonthEnd())
        >>> constant_schedule(0.9, 0.7, m)["exit"].tolist()
        [0.7, 0.7]
    """
    months = data.score_months() if months is None else months
    return pd.DataFrame({"enter": enter, "exit": exit}, index=months)


def band_schedule(bands: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """12 月の選択から、スコア月ごとの帯の予定表を作る。

    Y 年 12 月に選んだ帯を Y+1 年 1〜12 月のスコア月に使う。最初の選択より前のスコア月
    （2008-01〜2010-12）は本来の帯（0.90 / 0.70）。

    Args:
        bands (pd.DataFrame): :func:`wf_bands` の結果（列 ``year``・``enter``・``exit``）。
        months (pd.DatetimeIndex): スコア月。

    Returns:
        pd.DataFrame: スコア月 × ``enter`` / ``exit``。

    Examples:
        >>> m = pd.date_range("2010-11-30", periods=4, freq=pd.offsets.MonthEnd())
        >>> b = pd.DataFrame({"year": [2010], "enter": [0.8], "exit": [0.5]})
        >>> band_schedule(b, m)["exit"].tolist()
        [0.7, 0.7, 0.5, 0.5]
    """
    sched = constant_schedule(BASE[0], BASE[1], months)
    for _, row in bands.iterrows():
        hit = months.year == int(row["year"]) + 1
        sched.loc[hit, "enter"] = float(row["enter"])
        sched.loc[hit, "exit"] = float(row["exit"])
    return sched


def to_grid(values: pd.Series) -> pd.DataFrame:
    """(入る, 出る) → 値を、5 × 5 の表（行 = 入る、列 = 出る、無効な点は欠損）にする。

    Args:
        values (pd.Series): MultiIndex (``enter``, ``exit``) → 値。

    Returns:
        pd.DataFrame: 行 = :data:`ENTERS`、列 = :data:`EXITS`。

    Examples:
        >>> s = pd.Series([1.0], index=pd.MultiIndex.from_tuples([(0.8, 0.5)], names=["enter", "exit"]))
        >>> to_grid(s).loc[0.8, 0.5], np.isnan(to_grid(s).loc[0.75, 0.8])
        (1.0, True)
    """
    table = pd.DataFrame(np.nan, index=list(ENTERS), columns=list(EXITS))
    for (en, ex), v in values.items():
        table.loc[float(en), float(ex)] = float(v)
    table.index.name, table.columns.name = "enter", "exit"
    return table


def plateau_nan(table: pd.DataFrame) -> pd.DataFrame:
    """格子の各点と、上下左右にある（欠損でない）隣の点の平均（台地の高さ）。

    t020 の ``plateau`` を、無効な点（欠損）のある格子に広げたもの。欠損の点は平均に入れず、
    その点の台地も欠損にする。欠損が無ければ t020 の ``plateau`` と同じ。

    Args:
        table (pd.DataFrame): 行 = 入る閾値、列 = 出る閾値の値（無効な点は NaN）。

    Returns:
        pd.DataFrame: 同じ形の台地の高さ。

    Examples:
        >>> t = pd.DataFrame([[1.0, np.nan], [3.0, 4.0]])
        >>> plateau_nan(t).round(2).values.tolist()
        [[2.0, nan], [2.67, 3.5]]
    """
    vals = table.to_numpy(dtype=float)
    out = np.full_like(vals, np.nan)
    n_r, n_c = vals.shape
    for i, j in itertools.product(range(n_r), range(n_c)):
        if not np.isfinite(vals[i, j]):
            continue
        cells = [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        got = [
            vals[a, b]
            for a, b in cells
            if 0 <= a < n_r and 0 <= b < n_c and np.isfinite(vals[a, b])
        ]
        out[i, j] = sum(got) / len(got)
    return pd.DataFrame(out, index=table.index, columns=table.columns)


def pick(plateau: pd.DataFrame) -> tuple[float, float]:
    """台地の高さが最大の点を選ぶ（同点は出る閾値が高いほう、次に入る閾値が高いほう）。

    Args:
        plateau (pd.DataFrame): 行 = 入る閾値、列 = 出る閾値の台地の高さ（欠損は選ばない）。

    Returns:
        tuple[float, float]: 選んだ (入る, 出る)。

    Raises:
        ValueError: 有効な点が無いとき。

    Examples:
        >>> p = pd.DataFrame([[1.0, 2.0], [2.0, np.nan]], index=[0.8, 0.9], columns=[0.5, 0.6])
        >>> pick(p)
        (0.8, 0.6)
    """
    best: tuple[float, float, float] | None = None
    for en in plateau.index:
        for ex in plateau.columns:
            v = float(plateau.at[en, ex])
            if not np.isfinite(v):
                continue
            key = (v, float(ex), float(en))
            if best is None or key > best:
                best = key
    if best is None:
        raise ValueError("有効な点がありません")
    return best[2], best[1]


def selection_window(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Y 年 12 月の選択に使うスコア月の範囲（2009-01〜Y 年 11 月、両端を含む）。

    Y 年 11 月は、12 月末までにリターン（12 月のリターン）が実現した最後のスコア月。2008 年
    （税台帳の助走）は使わない。

    Args:
        year (int): 選択の年 Y。

    Returns:
        tuple[pd.Timestamp, pd.Timestamp]: 最初と最後のスコア月。

    Examples:
        >>> selection_window(2015)
        (Timestamp('2009-01-31 00:00:00'), Timestamp('2015-11-30 00:00:00'))
    """
    return config.EVAL_START, pd.Timestamp(year=year, month=11, day=30)


def selection_stat(panel: pd.DataFrame, year: int) -> pd.Series:
    """Y 年 12 月の選択の成績 S_g(Y)。

    プールの各スコアについて、スコア月 2009-01〜Y 年 11 月の月次の値の平均を取り、スコアの間で平均する。

    Args:
        panel (pd.DataFrame): スコア月 × MultiIndex (``score``, ``enter``, ``exit``) の月次の値
            （本命は ``at_excess_rs``）。
        year (int): 選択の年 Y。

    Returns:
        pd.Series: MultiIndex (``enter``, ``exit``) → S（月次の小数。%/年ではない）。

    Raises:
        ValueError: 窓が 2009-01 より前から始まるとき（2008 年は使わない）。

    Examples:
        >>> selection_stat(panel, 2015).loc[(0.8, 0.5)]  # doctest: +SKIP
    """
    start, end = selection_window(year)
    win = panel.loc[(panel.index >= start) & (panel.index <= end)]
    if len(win) == 0 or win.index.min() < config.EVAL_START:
        raise ValueError("選択の窓が開発期間の初め（2009-01）より前を含んでいます")
    per_score = win.mean()
    return per_score.groupby(level=["enter", "exit"]).mean()


def wf_bands(panel: pd.DataFrame, years: Iterable[int] = YEARS) -> pd.DataFrame:
    """毎年 12 月の walk-forward の帯の選択。

    Args:
        panel (pd.DataFrame): スコア月 × MultiIndex (``score``, ``enter``, ``exit``) の月次の値。
        years (Iterable[int]): 選択の年（既定は 2010〜2020）。

    Returns:
        pd.DataFrame: 行 = 選択、列 ``year``（選んだ年 Y。使うのは Y+1 年）、``enter``、``exit``、
        ``plateau``・``stat``（選んだ点の台地の高さと S、%/年）、``last_month``（使った最後のスコア月）、
        ``n_months``（使った月数）。

    Examples:
        >>> wf_bands(panel)["exit"].le(0.6).sum()  # doctest: +SKIP
    """
    rows = []
    for year in years:
        stat = selection_stat(panel, year)
        table = to_grid(stat)
        flat = plateau_nan(table)
        en, ex = pick(flat)
        start, end = selection_window(year)
        n = int(((panel.index >= start) & (panel.index <= end)).sum())
        rows.append(
            {
                "year": year,
                "enter": en,
                "exit": ex,
                "plateau": float(flat.at[en, ex]) * 1200,
                "stat": float(table.at[en, ex]) * 1200,
                "last_month": end.strftime("%Y-%m"),
                "n_months": n,
            }
        )
    return pd.DataFrame(rows)


def panel_frame(
    evals: dict[str, Evaluation], keys: Sequence[str], col: str = "at_excess_rs"
) -> pd.DataFrame:
    """格子の評価から、選択に使う月次の値のパネルを作る。

    Args:
        evals (dict[str, Evaluation]): :func:`point_name` → 評価。
        keys (Sequence[str]): プールのスコア。
        col (str): 使う月次の列（本命は ``at_excess_rs``、診断 3 は ``at_excess``）。

    Returns:
        pd.DataFrame: スコア月 × MultiIndex (``score``, ``enter``, ``exit``)。

    Examples:
        >>> panel_frame(evals, POOL).shape[1]  # doctest: +SKIP
        216
    """
    cols = {
        (k, en, ex): evals[point_name(k, en, ex)].monthly[col]
        for k in keys
        for en, ex in grid_points()
    }
    out = pd.DataFrame(cols)
    out.columns = pd.MultiIndex.from_tuples(
        list(cols.keys()), names=["score", "enter", "exit"]
    )
    return out


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの本命の保存済みウェイト（``{trial}_*/output/weights.pkl``）。

    Args:
        trial (str): トライ ID（例 ``"t014"``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Raises:
        FileNotFoundError: ``weights.pkl`` が無いとき。

    Examples:
        >>> saved_weights("t014").shape[0]  # doctest: +SKIP
        168
    """
    hits = sorted(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl"))
    if not hits:
        raise FileNotFoundError(trial)
    return pd.read_pickle(hits[0])


def weights_gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """2 つのウェイトの最大の差（月と銘柄を揃え、持たない銘柄は 0）。月が違えば ``inf``。

    Args:
        a (pd.DataFrame): スコア月 × 銘柄。
        b (pd.DataFrame): スコア月 × 銘柄。

    Returns:
        float: 要素ごとの差の絶対値の最大。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> weights_gap(pd.DataFrame({"x": [1.0]}, index=idx), pd.DataFrame({"x": [1.0], "y": [0.0]}, index=idx))
        0.0
    """
    x = a.copy()
    y = b.copy()
    x.index = data.to_month_end(x.index)
    y.index = data.to_month_end(y.index)
    if not x.index.equals(y.index):
        return float("inf")
    cols = x.columns.union(y.columns)
    x = x.reindex(columns=cols).fillna(0.0)
    y = y.reindex(columns=cols).fillna(0.0)
    return float((x - y).abs().to_numpy().max()) if x.size else 0.0


def csv_gap(fresh: pd.Series, saved: pd.Series) -> float:
    """新しく計算した系列と、保存済みの CSV（6 桁）の系列の食い違い。

    各月の「絶対差と相対差の小さいほう」の最大。片方だけが欠損の月があれば ``inf``。

    Args:
        fresh (pd.Series): 新しく計算した月次の系列。
        saved (pd.Series): 保存済みの ``monthly.csv`` の同じ列。

    Returns:
        float: 食い違いの最大。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> csv_gap(pd.Series([0.0123456789, 1e-9], index=idx), pd.Series([0.0123457, 0.0], index=idx)) < 1e-5
        True
    """
    s = saved.reindex(fresh.index)
    both = fresh.notna() & s.notna()
    if (fresh.notna() != s.notna()).any():
        return float("inf")
    f = fresh[both].to_numpy(dtype=float)
    v = s[both].to_numpy(dtype=float)
    if len(f) == 0:
        return 0.0
    diff = np.abs(f - v)
    rel = diff / np.maximum(np.abs(v), 1e-300)
    return float(np.minimum(diff, rel).max())


def identity_guards(
    weights: dict[str, pd.DataFrame], t014_score: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """ウェイトの完全一致の確認（README の確認 1・2・5）。

    - 確認 1: 各スコアの本来の帯の作り直しが、保存済みの本命のウェイトと一致するか（Part A の 9 スコアと
      t014）。一致しないスコアは、作り直したものを比べる相手にする（ここでは記録だけ）。
    - 確認 2: t014 の (0.90, 0.70) が t014 の、(0.80, 0.50) が t020 の保存済みのウェイトと一致するか。
    - 確認 5: :func:`path_portfolio` を帯一定で組むと ``hysteresis_portfolio`` と一致するか。

    Args:
        weights (dict[str, pd.DataFrame]): :func:`point_name` → ウェイト（本来の帯の 10 本と t014 の広い帯を含む）。
        t014_score (pd.DataFrame): t014 の本命のスコア。

    Returns:
        tuple[pd.DataFrame, dict[str, bool]]: 確認の表（行 = 確認、列 ``gap``・``ok``・``hard``）と、
        スコア → 保存済みの本命と一致したか。``hard`` が真の行（確認 2・5）が通らなければ誤り。

    Examples:
        >>> table, same = identity_guards(weights, scores["t014"])  # doctest: +SKIP
    """
    rows: dict[str, dict[str, object]] = {}
    same: dict[str, bool] = {}
    for k in (*PANEL, "t014"):
        gap = weights_gap(weights[point_name(k, *BASE)], saved_weights(k))
        same[k] = gap <= WEIGHT_TOL
        rows[f"rebuild_{k}_vs_saved"] = {
            "gap": gap,
            "ok": same[k],
            "hard": k == "t014",
        }
    gap = weights_gap(weights[point_name("t014", *WIDE)], saved_weights("t020"))
    rows["t014_wide_vs_t020_saved"] = {
        "gap": gap,
        "ok": gap <= WEIGHT_TOL,
        "hard": True,
    }
    for band in (BASE, WIDE):
        path = path_portfolio(t014_score, constant_schedule(*band))
        gap = weights_gap(path, weights[point_name("t014", *band)])
        rows[f"path_const_{band[0]:.2f}_{band[1]:.1f}_vs_hysteresis"] = {
            "gap": gap,
            "ok": gap <= WEIGHT_TOL,
            "hard": True,
        }
    return pd.DataFrame.from_dict(rows, orient="index"), same


def reproduction_guards(
    evals: dict[str, Evaluation], keys: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """作り直した本来の帯の評価が、保存済みの ``monthly.csv`` と一致するかの確認（README の確認 6）。

    Args:
        evals (dict[str, Evaluation]): :func:`point_name` → 評価（本来の帯を含む）。
        keys (Sequence[str]): 確かめるスコア。

    Returns:
        tuple[pd.DataFrame, dict[str, bool]]: 確認の表（行 = スコア、列 ``gap_at_excess_rs``・
        ``gap_at_excess``・``ok``）と、スコア → 一致したか。

    Examples:
        >>> table, ok = reproduction_guards(evals, PANEL)  # doctest: +SKIP
    """
    rows: dict[str, dict[str, object]] = {}
    ok: dict[str, bool] = {}
    for k in keys:
        fresh = evals[point_name(k, *BASE)].monthly
        saved = trial_monthly(k)
        g_rs = csv_gap(fresh["at_excess_rs"], saved["at_excess_rs"])
        g_old = csv_gap(fresh["at_excess"], saved["at_excess"])
        ok[k] = g_rs < CSV_TOL and g_old < CSV_TOL
        rows[k] = {"gap_at_excess_rs": g_rs, "gap_at_excess": g_old, "ok": ok[k]}
    return pd.DataFrame.from_dict(rows, orient="index"), ok


def base_monthly(
    key: str,
    evals: dict[str, Evaluation],
    same_weights: dict[str, bool],
    same_eval: dict[str, bool],
) -> pd.DataFrame:
    """Part A の比べる相手（本来の帯）の月次。

    確認 1・6 が通れば保存済みの ``monthly.csv``。通らなければ、作り直したウェイトの評価（計画どおり）。

    Args:
        key (str): スコアのトライ ID。
        evals (dict[str, Evaluation]): :func:`point_name` → 評価。
        same_weights (dict[str, bool]): スコア → 確認 1 が通ったか。
        same_eval (dict[str, bool]): スコア → 確認 6 が通ったか。

    Returns:
        pd.DataFrame: スコア月 × 系列。

    Examples:
        >>> base_monthly("t002", evals, {"t002": True}, {"t002": True})  # doctest: +SKIP
    """
    if same_weights.get(key, False) and same_eval.get(key, False):
        return trial_monthly(key)
    return evals[point_name(key, *BASE)].monthly


def pair_row(wide: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    """広い帯と本来の帯の、開発期間の比較（Part A の 1 行）。

    Args:
        wide (pd.DataFrame): 広い帯の月次。
        base (pd.DataFrame): 本来の帯の月次。

    Returns:
        dict[str, float]: 切り捨てた台帳（``*_rs``）と従来の台帳（``*_old``）の水準・差・t・勝ち数、
        サブ期間ごとの差（rs）、税（rs）、回転率、インパクト（2.5 億ドル）とその比、TE、保有数。単位は %/年
        （回転率は回/年、保有数は銘柄数）。

    Examples:
        >>> pair_row(evals["t002_e0.80_x0.5"].monthly, trial_monthly("t002"))["diff_rs"]  # doctest: +SKIP
    """
    mw = window_metrics(wide, config.EVAL_START, config.DEV_END)
    mb = window_metrics(base, config.EVAL_START, config.DEV_END)
    rs = compare_monthly(wide, base, "at_excess_rs")
    old = compare_monthly(wide, base)
    d = (wide["at_excess_rs"] - base["at_excess_rs"].reindex(wide.index)).loc[
        config.EVAL_START : config.DEV_END
    ]
    row = {
        "base_rs": mb["at_excess_rs"],
        "wide_rs": mw["at_excess_rs"],
        "diff_rs": rs["dev_diff_parent_rs"],
        "diff_rs_t": rs["dev_diff_parent_rs_t"],
        "wins_rs": rs["dev_sub_wins_rs"],
    }
    for label, (a, b) in config.SUB_PERIODS.items():
        row[f"diff_rs_{label}"] = float(d.loc[a:b].mean() * 1200)
    row.update(
        {
            "base_old": mb["at_excess"],
            "wide_old": mw["at_excess"],
            "diff_old": old["dev_diff_parent"],
            "diff_old_t": old["dev_diff_parent_t"],
            "wins_old": old["dev_sub_wins"],
            "tax_rs_base": mb["tax_drag_rs"],
            "tax_rs_wide": mw["tax_drag_rs"],
            "tax_rs_cut": mb["tax_drag_rs"] - mw["tax_drag_rs"],
            "turnover_base": mb["turnover"],
            "turnover_wide": mw["turnover"],
            "impact_base": mb["impact"],
            "impact_wide": mw["impact"],
            "impact_ratio": mw["impact"] / mb["impact"],
            "te_base": mb["te"],
            "te_wide": mw["te"],
            "n_hold_base": mb["n_hold"],
            "n_hold_wide": mw["n_hold"],
        }
    )
    return row


def mean_diff_series(
    wides: dict[str, pd.DataFrame], bases: dict[str, pd.DataFrame]
) -> pd.Series:
    """9 スコアの差（広い帯 − 本来の帯、``at_excess_rs``）を月ごとに平均した系列（開発期間）。

    Args:
        wides (dict[str, pd.DataFrame]): スコア → 広い帯の月次。
        bases (dict[str, pd.DataFrame]): スコア → 本来の帯の月次。

    Returns:
        pd.Series: スコア月 → 差の平均（月次の小数）。

    Examples:
        >>> mean_diff_series({"a": w}, {"a": b})  # doctest: +SKIP
    """
    diffs = pd.DataFrame(
        {
            k: (w["at_excess_rs"] - bases[k]["at_excess_rs"].reindex(w.index))
            for k, w in wides.items()
        }
    ).loc[config.EVAL_START : config.DEV_END]
    return diffs.mean(axis=1)


def sub_period_means(d: pd.Series) -> pd.Series:
    """月次の系列のサブ期間ごとの平均（%/年）。

    Args:
        d (pd.Series): スコア月 → 月次の小数。

    Returns:
        pd.Series: サブ期間の名前 → 平均 × 1200。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2021-12-31", freq=pd.offsets.MonthEnd())
        >>> sub_period_means(pd.Series(0.001, index=idx)).round(2).tolist()
        [1.2, 1.2, 1.2]
    """
    return pd.Series(
        {
            label: float(d.loc[a:b].mean() * 1200)
            for label, (a, b) in config.SUB_PERIODS.items()
        }
    )


def decide(
    part_a: pd.DataFrame, sub_means: pd.Series, bands: pd.DataFrame
) -> dict[str, object]:
    """採用の条件 (a)〜(d) を判定する（判断する変数は「広い帯は信頼できる」）。

    Args:
        part_a (pd.DataFrame): Part A の表（行 = 数える 9 スコア、列は :func:`pair_row`）。
        sub_means (pd.Series): 9 スコアの差の平均の、サブ期間ごとの平均（%/年）。
        bands (pd.DataFrame): 本命の walk-forward の選択（:func:`wf_bands`）。

    Returns:
        dict[str, object]: 条件ごとの値と合否、``adopted``（4 つすべて満たすか）。

    Examples:
        >>> decide(part_a, sub_means, bands)["adopted"]  # doctest: +SKIP
    """
    mean_diff = float(part_a["diff_rs"].mean())
    wins = int((part_a["diff_rs"] > 0).sum())
    a_ok = mean_diff > 0 and wins >= MIN_WINS_A
    n_sub = int((sub_means > 0).sum())
    b_ok = n_sub >= MIN_SUB_POS
    n_wide = int((bands["exit"] <= MAX_WIDE_EXIT + 1e-12).sum())
    c_ok = n_wide >= MIN_WIDE_YEARS
    tax_cut = float(part_a["tax_rs_cut"].mean())
    n_impact = int((part_a["impact_ratio"] <= MAX_IMPACT_RATIO).sum())
    d_ok = tax_cut >= MIN_TAX_CUT and n_impact >= MIN_IMPACT_OK
    return {
        "a_mean_diff_rs": mean_diff,
        "a_wins": wins,
        "a_n": len(part_a),
        "a_ok": a_ok,
        "b_sub_means": sub_means.to_dict(),
        "b_n_pos": n_sub,
        "b_ok": b_ok,
        "c_n_wide": n_wide,
        "c_n_years": len(bands),
        "c_ok": c_ok,
        "d_tax_cut": tax_cut,
        "d_n_impact_ok": n_impact,
        "d_ok": d_ok,
        "adopted": a_ok and b_ok and c_ok and d_ok,
    }


def insample_plateau(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """診断 1: 開発期間全体（2009-01〜2021-12）での、プールの平均の格子と台地（%/年、標本内）。

    Args:
        panel (pd.DataFrame): スコア月 × MultiIndex (``score``, ``enter``, ``exit``)。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 格子の平均と台地の高さ（行 = 入る、列 = 出る、%/年）。

    Examples:
        >>> grid, flat = insample_plateau(panel)  # doctest: +SKIP
    """
    win = panel.loc[config.EVAL_START : config.DEV_END]
    stat = win.mean().groupby(level=["enter", "exit"]).mean()
    table = to_grid(stat)
    return table * 1200, plateau_nan(table) * 1200


def write_decision(
    dec: dict[str, object],
    guards: pd.DataFrame,
    repro: pd.DataFrame,
    extra_guards: dict[str, bool],
    path_metrics: dict[str, float],
    t014_pair: dict[str, float],
    bands: pd.DataFrame,
    notes: Sequence[str],
    path: Path,
) -> str:
    """``decision.txt`` を書く（条件ごとの値と合否、確認の結果、報告するだけの値、採否）。

    Args:
        dec (dict[str, object]): :func:`decide` の結果。
        guards (pd.DataFrame): :func:`identity_guards` の表。
        repro (pd.DataFrame): :func:`reproduction_guards` の表。
        extra_guards (dict[str, bool]): そのほかの確認（名前 → 通ったか）。
        path_metrics (dict[str, float]): 本命の経路の指標（``finish_trial`` の評価。t014 との差を含む）。
        t014_pair (dict[str, float]): t014 の組（広い帯 − t014）の :func:`pair_row`。
        bands (pd.DataFrame): 本命の walk-forward の選択（:func:`wf_bands`）。
        notes (Sequence[str]): 末尾に足す行（診断など）。
        path (Path): 書き出し先。

    Returns:
        str: 書いた内容。

    Examples:
        >>> write_decision(dec, guards, repro, {}, ev.metrics, pair, bands, [], OUT / "decision.txt")  # doctest: +SKIP
    """
    subs = dec["b_sub_means"]
    pm = path_metrics
    lines = [
        "t029 band credibility (family (c); decision variable = wide band credible)",
        "guards:",
    ]
    for name, r in guards.iterrows():
        kind = "hard" if bool(r["hard"]) else "soft: fresh rebuild is the base if False"
        lines.append(
            f"  {name}: max|dw|={float(r['gap']):.3g} ok={bool(r['ok'])} ({kind})"
        )
    for name, r in repro.iterrows():
        lines.append(
            f"  reproduce_saved_monthly_{name}: gap_rs={float(r['gap_at_excess_rs']):.3g} "
            f"gap_old={float(r['gap_at_excess']):.3g} ok={bool(r['ok'])}"
        )
    for name, ok in extra_guards.items():
        lines.append(f"  {name}: ok={ok}")
    band_text = ", ".join(
        f"{int(r['year'])}:({r['enter']:.2f},{r['exit']:.1f})"
        for _, r in bands.iterrows()
    )
    lines += [
        (
            f"(a) part A: mean diff_rs={dec['a_mean_diff_rs']:+.4f} "
            f"wins={dec['a_wins']}/{dec['a_n']} "
            f"(need mean>0 and wins>={MIN_WINS_A}) pass={dec['a_ok']}"
        ),
        (
            "(b) 9-score mean diff_rs by sub-period: "
            + " ".join(f"{k}={v:+.4f}" for k, v in subs.items())
            + f" positive={dec['b_n_pos']}/3 (need >={MIN_SUB_POS}) pass={dec['b_ok']}"
        ),
        (
            f"(c) part B: exit<={MAX_WIDE_EXIT} in {dec['c_n_wide']}/{dec['c_n_years']} "
            f"December selections (need >={MIN_WIDE_YEARS}) pass={dec['c_ok']}"
        ),
        f"    December selections (year: (enter, exit)): {band_text}",
        (
            f"(d) mechanical: mean tax_rs cut={dec['d_tax_cut']:+.4f} "
            f"(need >={MIN_TAX_CUT}); impact ratio<={MAX_IMPACT_RATIO} in "
            f"{dec['d_n_impact_ok']}/{dec['a_n']} (need >={MIN_IMPACT_OK}) "
            f"pass={dec['d_ok']}"
        ),
        f"wide band credible (adopted)={dec['adopted']}",
        (
            "reported only (not decided; the yearly re-selection procedure itself "
            "is not adopted):"
        ),
        (
            f"  WF path: dev_at_excess_rs={pm['dev_at_excess_rs']:.4f} "
            f"(t={pm['dev_at_excess_rs_t']:.3f}) dev_at_excess={pm['dev_at_excess']:.4f}"
        ),
        (
            f"  WF path vs t014 (rs): diff={pm['dev_diff_parent_rs']:+.4f} "
            f"t={pm['dev_diff_parent_rs_t']:.3f} wins={pm['dev_sub_wins_rs']:.0f}"
        ),
        (
            f"  WF path vs t014 (legacy): diff={pm['dev_diff_parent']:+.4f} "
            f"t={pm['dev_diff_parent_t']:.3f} wins={pm['dev_sub_wins']:.0f}"
        ),
        (
            f"  t014 pair (wide - t014, not counted): diff_rs={t014_pair['diff_rs']:+.4f} "
            f"t={t014_pair['diff_rs_t']:.3f} wins={t014_pair['wins_rs']:.0f}"
        ),
        *notes,
    ]
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """コマンドラインの引数。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv[1:]``）。

    Returns:
        argparse.Namespace: ``reuse_grid``（保存済みの格子の評価を使い直すか）。

    Examples:
        >>> parse_args([]).reuse_grid
        False
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--reuse-grid",
        action="store_true",
        help="output/grid_evals.pkl があれば格子の評価を計算し直さない（途中で止まったときの再開用）",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Part A・Part B を計算し、採否を決め、t014 の walk-forward の経路を記録する。

    Args:
        argv (Sequence[str] | None): コマンドラインの引数。

    Returns:
        None

    Raises:
        RuntimeError: 必ず通るべき確認（t014・t020 の一致、経路の関数の一致、t014 の評価の再現、
            経路の 2010 年までの一致）が通らないとき。
    """
    args = parse_args(argv)
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    t014 = scores["t014"]

    # 1. 格子（プール 9 スコア × 24 点）と、t004 の広い帯・本来の帯を組む
    tasks = {
        point_name(k, en, ex): (k, en, ex) for k in POOL for en, ex in grid_points()
    }
    tasks[point_name("t004", *WIDE)] = ("t004", *WIDE)
    tasks[point_name("t004", *BASE)] = ("t004", *BASE)
    weights = build_many(tasks, scores)
    print(f"built {len(weights)} portfolios", flush=True)

    # 2. ウェイトの完全一致の確認（確認 1・2・5）
    guards, same_weights = identity_guards(weights, t014)
    print(guards.to_string(float_format=lambda x: f"{x:.3g}"), flush=True)
    if not guards.loc[guards["hard"].astype(bool), "ok"].astype(bool).all():
        raise RuntimeError("必ず通るべき確認が通りませんでした（README の確認 2・5）")

    # 3. 評価（途中で止まったときのために保存する）
    grid_pkl = OUT / "grid_evals.pkl"
    if args.reuse_grid and grid_pkl.exists():
        with open(grid_pkl, "rb") as fh:
            evals: dict[str, Evaluation] = pickle.load(fh)
        print(f"reused {len(evals)} evaluations from {grid_pkl.name}", flush=True)
    else:
        evals = evaluate_many(weights, n_jobs=N_JOBS)
        with open(grid_pkl, "wb") as fh:
            pickle.dump(evals, fh)
    missing = sorted(set(weights) - set(evals))
    if missing:
        raise RuntimeError(f"評価の無いポートフォリオがあります: {missing[:5]}")

    # 4. 評価の再現の確認（確認 6）
    repro, same_eval = reproduction_guards(evals, (*PANEL, "t014"))
    print(repro.to_string(float_format=lambda x: f"{x:.3g}"), flush=True)
    if not same_eval["t014"]:
        raise RuntimeError(
            "t014 の評価が保存済みの monthly.csv と一致しません（確認 6）"
        )

    # 5. Part A（9 スコアの広い帯 − 本来の帯）
    wides = {k: evals[point_name(k, *WIDE)].monthly for k in PANEL}
    bases = {k: base_monthly(k, evals, same_weights, same_eval) for k in PANEL}
    part_a = pd.DataFrame({k: pair_row(wides[k], bases[k]) for k in PANEL}).T
    t014_pair = pair_row(
        evals[point_name("t014", *WIDE)].monthly, trial_monthly(PARENT)
    )
    d_mean = mean_diff_series(wides, bases)
    sub_means = sub_period_means(d_mean)
    table_a = pd.concat(
        [
            part_a,
            part_a.mean().to_frame("mean_of_9").T,
            pd.DataFrame({"t014_ref_not_counted": t014_pair}).T,
        ]
    )
    table_a.round(4).to_csv(OUT / "part_a.csv")
    sub_table = pd.DataFrame(
        {
            "mean_diff_rs": sub_means,
            "n_scores_positive": pd.Series(
                {
                    label: float((part_a[f"diff_rs_{label}"] > 0).sum())
                    for label in config.SUB_PERIODS
                }
            ),
        }
    )
    sub_table.loc["dev"] = [
        float(d_mean.mean() * 1200),
        float((part_a["diff_rs"] > 0).sum()),
    ]
    sub_table["nw_t"] = np.nan
    sub_table.loc["dev", "nw_t"] = float(newey_west_t(d_mean, config.NW_LAGS))
    sub_table.round(4).to_csv(OUT / "part_a_sub.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table_a.round(2).to_string(), flush=True)
        print(sub_table.round(3).to_string(), flush=True)

    # 6. Part B: walk-forward の選択（本命と診断 2・3）、標本内の台地（診断 1）
    panel = panel_frame(evals, POOL, "at_excess_rs")
    panel_t014 = panel_frame(evals, ("t014",), "at_excess_rs")
    bands = wf_bands(panel)
    bands_t014 = wf_bands(panel_t014)
    bands_old = wf_bands(panel_frame(evals, POOL, "at_excess"))
    grid_in, flat_in = insample_plateau(panel)
    choice_in = pick(flat_in)
    dec2021 = wf_bands(panel, (2021,)).iloc[0]
    grid_in.round(4).to_csv(OUT / "plateau_insample_grid.csv")
    flat_in.round(4).to_csv(OUT / "plateau_insample.csv")
    t014_grid_in, t014_flat_in = insample_plateau(panel_t014)
    t014_grid_in.round(4).to_csv(OUT / "t014_grid_insample.csv")
    t014_flat_in.round(4).to_csv(OUT / "t014_plateau_insample.csv")
    band_table = (
        bands.set_index("year")[["enter", "exit", "plateau", "stat", "last_month"]]
        .join(bands_t014.set_index("year")[["enter", "exit"]].add_prefix("t014only_"))
        .join(bands_old.set_index("year")[["enter", "exit"]].add_prefix("legacy_"))
    )
    band_table.round(4).to_csv(OUT / "band_path.csv")
    print(band_table.round(3).to_string(), flush=True)
    print("in-sample pooled grid (%/yr):\n", grid_in.round(2).to_string(), flush=True)
    print(
        "in-sample pooled plateau (%/yr):\n", flat_in.round(2).to_string(), flush=True
    )
    notes = [
        "diagnostics (not used):",
        (
            "  (1) in-sample pooled plateau choice (2009-01..2021-12): "
            f"({choice_in[0]:.2f},{choice_in[1]:.1f}) "
            f"plateau={flat_in.loc[choice_in]:.4f}; "
            "Dec-2021 selection (2009-01..2021-11): "
            f"({dec2021['enter']:.2f},{dec2021['exit']:.1f})"
        ),
        "  (2) t014-only pool selections: "
        + ", ".join(
            f"{int(r['year'])}:({r['enter']:.2f},{r['exit']:.1f})"
            for _, r in bands_t014.iterrows()
        ),
        "  (3) legacy-ledger selections: "
        + ", ".join(
            f"{int(r['year'])}:({r['enter']:.2f},{r['exit']:.1f})"
            for _, r in bands_old.iterrows()
        ),
    ]

    # 7. 格子の全点の表
    grid_keys = [
        "dev_at_excess_rs",
        "dev_at_excess_rs_t",
        "dev_at_excess",
        "dev_tax_drag_rs",
        "dev_turnover",
        "dev_impact",
        "dev_te",
        "dev_n_hold",
    ]
    metrics_frame({k: evals[k] for k in tasks}, grid_keys).round(4).to_csv(
        OUT / "grid.csv"
    )

    # 8. 経路を組む（本命と診断 2・3）
    months = data.score_months()
    w_main = path_portfolio(t014, band_schedule(bands, months))
    early = months[months <= pd.Timestamp("2010-12-31")]
    gap_early = weights_gap(w_main.loc[early], saved_weights(PARENT).loc[early])
    extra_guards = {
        "main_path_equals_t014_through_2010_12": gap_early <= WEIGHT_TOL,
        "selection_windows_start_2009_01": all(
            selection_window(y)[0] == config.EVAL_START for y in (*YEARS, 2021)
        ),
    }
    if not all(extra_guards.values()):
        raise RuntimeError(
            f"経路の確認が通りませんでした: {extra_guards}（差 {gap_early}）"
        )
    diag_w = {
        "wf_t014only": path_portfolio(t014, band_schedule(bands_t014, months)),
        "wf_legacy": path_portfolio(t014, band_schedule(bands_old, months)),
    }
    diag_ev = evaluate_many(diag_w, n_jobs=2)

    # 9. 採否と記録（本命 = t014 の walk-forward の経路）
    dec = decide(part_a, sub_means, bands)
    variants = {
        point_name(k, en, ex): evals[point_name(k, en, ex)]
        for k in POOL
        for en, ex in grid_points()
    }
    variants[point_name("t004", *WIDE)] = evals[point_name("t004", *WIDE)]
    variants.update(diag_ev)
    ev_path = finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + ("（採用）" if dec["adopted"] else "（不採用）"),
        w_main,
        OUT,
        variants=variants,
        score=t014,
    )
    text = write_decision(
        dec,
        guards,
        repro,
        extra_guards,
        ev_path.metrics,
        t014_pair,
        bands,
        notes,
        OUT / "decision.txt",
    )
    print(text, flush=True)

    # 10. 経路の表（本命・診断・参考）
    base_t014 = trial_monthly(PARENT)
    path_evals = {
        "t014": evals[point_name("t014", *BASE)],
        "t020_wide": evals[point_name("t014", *WIDE)],
        "wf_main": ev_path,
        **diag_ev,
    }
    diffs = {
        name: {
            **compare_monthly(ev.monthly, base_t014),
            **compare_monthly(ev.monthly, base_t014, "at_excess_rs"),
        }
        for name, ev in path_evals.items()
    }
    paths = metrics_frame(path_evals, PATH_KEYS).join(pd.DataFrame(diffs).T)
    paths.round(4).to_csv(OUT / "paths.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(paths.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
