"""t026 の組み立て: 1 か月で買い切れない新規組入を、売買代金 20 日分までに小さくする。

t014 の判断をそのまま作り、その中の **新規の買い** だけに流動性の上限をかける。

1. **t014 の判断 w0**: ``cs_pct(score)`` の当月の値 → ``select_hysteresis(pct, 前月の保有, 0.90, 0.70, 30)``
   → 等ウェイトの目標 → ``band_rebalance(目標, ドリフト後, ∞)``（新規の倍率の下限 0.25）。
   :func:`auto_research.common.portfolio.hysteresis_portfolio` の ``rebalance="drift"`` と同じ手順。
2. **上限**: w0 にあって前月の保有に無い銘柄（新規の買い）``i`` に
   ``cap_i = min(日数 × ADV_i / 運用額, 5%)``。ADV は :func:`auto_research.common.evaluate.liquidity`
   の ``adv``（直近 60 営業日の売買代金の中央値、INR、有効日 20 日以上）を、t の月末の為替
   （:func:`auto_research.common.data.fx`）でドルにしたもの。ADV が無い（または 0 の）銘柄は上限 0
   （その月は買わない）。
3. **水位合わせ**（:func:`water_fill`）: 上限を超えた分を次の順に配る。

   1. 同じ月のほかの新規の買いに、同じ額ずつ（各自の上限と 5% まで）。
   2. 余りは、w0 でドリフト後より小さくされた継続保有を、削られた量に比例して戻す
      （ドリフト後のウェイトと 5% の小さい方まで）。
   3. まだ余れば、継続保有に w0 に比例して足す（買いだけ、売りはしない、5% まで）。

   配りきれない分が残れば、``run_builder`` の ``enforce_cap``（全体に比例して合計 1 に戻す）に任せる。
4. 継続保有は流動性では削らない。売りの判断・組入の閾値・ドリフト・30 銘柄以上・``enforce_cap``
   （5% の切り詰め）は t014 と同じ。上限 0 の銘柄を外すと 30 銘柄を下回る月だけ、その銘柄を候補から外して
   選び直す（``select_hysteresis`` が次の順位の銘柄で 30 銘柄まで埋める）。

``mode="off"`` は上限をかけない（t014 の判断そのもの。同一性の確認用）。``mode="exclude"`` は診断の変種で、
上限を超える新規の買いを小さくせずに買わない（上限 0 にして同じ手順で配る）。

日付の規約: 判断はスコア月 t の月末に、t までのデータ（ADV は t の月末までの 60 営業日）だけで行う。

Examples:
    >>> from auto_research.t026_feasibility_cap.cap import capped_portfolio
    >>> build = capped_portfolio(score)  # doctest: +SKIP
    >>> build.weights.shape  # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import liquidity
from auto_research.common.portfolio import (
    BuildState,
    band_rebalance,
    cs_pct,
    fallback_weights,
    run_builder,
    select_hysteresis,
)

#: 本命の日数（新規の買いの上限 = 売買代金の何営業日分か）
DAYS: float = 20.0
#: 上限を決める運用額（USD、全期間一定。2.5 億ドル）
AUM_USD: float = config.AUM_USD
#: 組み立ての方式
MODES: tuple[str, ...] = ("cap", "exclude", "off")
#: 仕組みの確認（毎月）の許容誤差
CHECK_TOL: float = 1e-12
#: これより小さい余りは配り終えたとみなす
EPS: float = 1e-15


@dataclass
class CapBuild:
    """:func:`capped_portfolio` の結果。

    Attributes:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト（``run_builder`` の出力。非保有は 0）。
        months (pd.DataFrame): スコア月ごとの記録（新規の買いの数・ウェイト、上限にかかった数、超過、
            配り先ごとの量、配りきれない量、選び直しの回数など）。``mode="off"`` では空。
        events (pd.DataFrame): 新規の買い 1 件ごとの記録（``t``、``bid``、``w0``、``limit``
            （日数 × ADV / 運用額）、``cap``、``w``（水位合わせの後）、``capped``、``zero``、``missing_adv``）。
            ``mode="off"`` では空。
    """

    weights: pd.DataFrame
    months: pd.DataFrame
    events: pd.DataFrame


@lru_cache(maxsize=1)
def adv_usd_panel() -> pd.DataFrame:
    """月末ごとの ADV（ドル）を返す。

    :func:`auto_research.common.evaluate.liquidity` の ``adv``（INR）を、その月末の為替（1 USD あたり INR、
    欠けた月は直前の値）で割る。インパクトの計算（``impact_series``）と t015 と同じ換算。

    Returns:
        pd.DataFrame: 月末 × 銘柄の ADV（USD）。売買代金のある日が足りない銘柄は NaN。

    Examples:
        >>> adv_usd_panel().loc["2015-06-30"].median() > 0  # doctest: +SKIP
        True
    """
    adv = liquidity()["adv"]
    fx = data.fx()
    fx = fx.reindex(fx.index.union(adv.index)).ffill().reindex(adv.index)
    return adv.div(fx, axis=0)


def liquidity_limit(
    adv_row: pd.Series, names: pd.Index, days: float, aum_usd: float
) -> pd.Series:
    """新規の買いの流動性の上限（ポートフォリオ比）``日数 × ADV / 運用額`` を返す。

    ADV が欠損か 0 以下の銘柄は 0（買わない）。``days`` が ``np.inf`` なら、ADV が正の銘柄は ``inf``。

    Args:
        adv_row (pd.Series): 銘柄 → 当月の ADV（USD）。
        names (pd.Index): 上限を求める銘柄。
        days (float): 売買代金の何営業日分を上限にするか。
        aum_usd (float): 運用額（USD）。

    Returns:
        pd.Series: 銘柄 → 上限（ポートフォリオ比、5% の切り詰め前）。

    Examples:
        >>> adv = pd.Series({"a": 1e6, "b": np.nan, "c": 0.0})
        >>> liquidity_limit(adv, pd.Index(["a", "b", "c"]), 20, 250e6).tolist()
        [0.08, 0.0, 0.0]
    """
    a = adv_row.reindex(names).astype(float)
    ok = a.gt(0.0)
    with np.errstate(all="ignore"):
        lim = days * a / aum_usd
    return lim.where(ok, 0.0)


def entry_caps(
    w0_new: pd.Series,
    limit: pd.Series,
    mode: str = "cap",
    max_weight: float = config.MAX_WEIGHT,
) -> pd.Series:
    """新規の買いの上限を返す。

    - ``"cap"``（本命）: ``min(limit, max_weight)``。
    - ``"exclude"``（診断）: 目標 ``w0`` が ``limit`` を超える銘柄は 0（買わない）。それ以外は
      ``min(limit, max_weight)``（水位合わせで受け取るときも流動性の上限を超えない）。

    Args:
        w0_new (pd.Series): 新規の買い → t014 の判断のウェイト。
        limit (pd.Series): 新規の買い → :func:`liquidity_limit`。
        mode (str): ``"cap"`` か ``"exclude"``。
        max_weight (float): 1 銘柄の上限。

    Returns:
        pd.Series: 新規の買い → 上限（ポートフォリオ比）。

    Raises:
        ValueError: ``mode`` が ``"cap"`` / ``"exclude"`` でないとき。

    Examples:
        >>> w0 = pd.Series({"a": 0.02, "b": 0.02})
        >>> lim = pd.Series({"a": 0.01, "b": 0.08})
        >>> entry_caps(w0, lim, "cap").tolist()
        [0.01, 0.05]
        >>> entry_caps(w0, lim, "exclude").tolist()
        [0.0, 0.05]
    """
    lim = limit.reindex(w0_new.index).astype(float)
    cap = np.minimum(lim, max_weight)
    if mode == "cap":
        return cap
    if mode == "exclude":
        return cap.where(~(w0_new > lim), 0.0)
    raise ValueError(mode)


def equal_increments(room: pd.Series, amount: float) -> pd.Series:
    """``amount`` を、各銘柄の空き ``room`` までの範囲で、同じ額ずつ配る（水位合わせ）。

    全員に同じ額 ``δ`` を足し、空きが ``δ`` より小さい銘柄は空きまで。``Σ min(δ, room_i) = amount`` と
    なる ``δ`` を求める。``amount`` が空きの合計以上なら、全員を空きいっぱいまで埋める。

    Args:
        room (pd.Series): 銘柄 → 空き（負は 0 とみなす）。
        amount (float): 配る量。

    Returns:
        pd.Series: 銘柄 → 足す量（合計は ``min(amount, Σroom)``）。

    Examples:
        >>> room = pd.Series({"a": 0.01, "b": 0.02, "c": 0.05})
        >>> equal_increments(room, 0.04).round(4).tolist()
        [0.01, 0.015, 0.015]
    """
    r = room.astype(float).clip(lower=0.0)
    total = float(r.sum())
    if amount <= 0 or total <= 0:
        return r * 0.0
    if amount >= total:
        return r.copy()
    vals = np.sort(r.to_numpy())
    n = len(vals)
    level = 0.0
    rem = float(amount)
    for k, v in enumerate(vals):
        active = n - k
        need = (float(v) - level) * active
        if rem <= need:
            level += rem / active
            break
        rem -= need
        level = float(v)
    return np.minimum(r, level)


def pro_rata_fill(base: pd.Series, room: pd.Series, amount: float) -> pd.Series:
    """``amount`` を ``base`` に比例して配る。各銘柄は空き ``room`` まで（あふれた分は残りに比例して配り直す）。

    Args:
        base (pd.Series): 銘柄 → 比例の基準（0 以下の銘柄には配らない）。
        room (pd.Series): 銘柄 → 空き（負は 0 とみなす）。
        amount (float): 配る量。

    Returns:
        pd.Series: 銘柄 → 足す量（合計は ``min(amount, 配れる空きの合計)``）。

    Examples:
        >>> base = pd.Series({"a": 0.04, "b": 0.02})
        >>> room = pd.Series({"a": 0.01, "b": 0.03})
        >>> pro_rata_fill(base, room, 0.02).round(4).tolist()
        [0.01, 0.01]
    """
    b = base.astype(float).clip(lower=0.0)
    r = room.reindex(b.index).astype(float).clip(lower=0.0)
    add = pd.Series(0.0, index=b.index)
    active = b.index[((b > 0) & (r > 0)).to_numpy()]
    rem = float(amount)
    while rem > EPS and len(active):
        share = b[active] / float(b[active].sum()) * rem
        free = r[active] - add[active]
        full = share >= free
        if not full.any():
            add[active] = add[active] + share
            break
        sat = active[full.to_numpy()]
        rem -= float(free[sat].sum())
        add[sat] = r[sat]
        active = active.difference(sat)
    return add


def water_fill(
    w0: pd.Series,
    pre: pd.Series,
    new: pd.Index,
    cap: pd.Series,
    max_weight: float = config.MAX_WEIGHT,
) -> tuple[pd.Series, dict[str, float]]:
    """新規の買いを上限まで小さくし、超えた分を決めた順に配り直す。

    1. 上限を超えた新規の買いを上限にする（超えた分の合計が ``excess``）。
    2. ほかの新規の買いに同じ額ずつ（:func:`equal_increments`、各自の ``min(上限, max_weight)`` まで）。
    3. 余りは、w0 でドリフト後より小さくされた継続保有に、削られた量（``min(ドリフト後, max_weight) − w0``）に
       比例して戻す。
    4. まだ余れば、継続保有に w0 に比例して足す（:func:`pro_rata_fill`、``max_weight`` まで）。

    上限にかかる新規の買いが無ければ、``w0`` をそのまま（同じオブジェクト）返す。

    Args:
        w0 (pd.Series): t014 の判断のウェイト（合計 1）。
        pre (pd.Series): 前月の保有のドリフト後のウェイト（保有銘柄のみ）。
        new (pd.Index): 新規の買い（w0 にあって ``pre`` に無い銘柄）。
        cap (pd.Series): 新規の買い → 上限（:func:`entry_caps`）。
        max_weight (float): 1 銘柄の上限。

    Returns:
        tuple[pd.Series, dict[str, float]]: 水位合わせの後のウェイト（合計は ``1 − leftover``）と、
        ``excess``（上限を超えた分）・``to_new``・``to_restore``・``to_cont``（配った先ごとの量）・
        ``leftover``（配りきれなかった量）。

    Examples:
        >>> w0 = pd.Series({"a": 0.5, "b": 0.3, "n1": 0.1, "n2": 0.1})
        >>> pre = pd.Series({"a": 0.5, "b": 0.5})
        >>> w, info = water_fill(w0, pre, pd.Index(["n1", "n2"]),
        ...                      pd.Series({"n1": 0.04, "n2": 0.12}), max_weight=1.0)
        >>> w.round(3).to_dict()
        {'a': 0.5, 'b': 0.34, 'n1': 0.04, 'n2': 0.12}
        >>> round(info["to_new"], 3), round(info["to_restore"], 3)
        (0.02, 0.04)
    """
    info = {
        "excess": 0.0,
        "to_new": 0.0,
        "to_restore": 0.0,
        "to_cont": 0.0,
        "leftover": 0.0,
    }
    new = w0.index.intersection(new)
    c = cap.reindex(new).astype(float)
    over = new[(w0.reindex(new) > c).to_numpy()]
    if len(over) == 0:
        return w0, info
    w = w0.astype(float).copy()
    excess = float((w0[over] - c[over]).sum())
    w[over] = c[over]
    left = excess
    # 1. ほかの新規の買いに同じ額ずつ
    others = new.difference(over)
    if len(others) and left > EPS:
        room = (np.minimum(c[others], max_weight) - w[others]).clip(lower=0.0)
        add = equal_increments(room, left)
        w[others] = w[others] + add
        info["to_new"] = float(add.sum())
        left -= info["to_new"]
    # 2. 削られた継続保有を、削られた量に比例して戻す
    cont = w0.index.intersection(pre.index)
    if len(cont) and left > EPS:
        p = pre.reindex(cont).astype(float)
        back = (np.minimum(p, max_weight) - w[cont]).clip(lower=0.0)
        back = back.where(w0[cont] < p, 0.0)
        add = pro_rata_fill(back, back, left)
        w[cont] = w[cont] + add
        info["to_restore"] = float(add.sum())
        left -= info["to_restore"]
    # 3. 継続保有に w0 に比例して足す（5% まで）
    if len(cont) and left > EPS:
        room = (max_weight - w[cont]).clip(lower=0.0)
        add = pro_rata_fill(w0[cont], room, left)
        w[cont] = w[cont] + add
        info["to_cont"] = float(add.sum())
        left -= info["to_cont"]
    info["excess"] = excess
    info["leftover"] = max(left, 0.0) if left > EPS else 0.0
    return w, info


def t014_decision(
    pct: pd.Series,
    pre: pd.Series,
    enter: float,
    exit: float,
    min_n: int = config.MIN_HOLDINGS,
) -> pd.Series:
    """t014 の判断 w0（等ウェイトの目標、継続保有はドリフト）を返す。

    ``hysteresis_portfolio(score, enter, exit, rebalance="drift")`` の判断関数と同じ手順
    （スコアが ``min_n`` 銘柄に満たない月の代わりの判断は呼び出し側で扱う）。

    Args:
        pct (pd.Series): 銘柄 → 当月のパーセンタイル（欠損は除いたもの）。
        pre (pd.Series): 前月の保有のドリフト後のウェイト。
        enter (float): 組入の閾値。
        exit (float): 売却の閾値。
        min_n (int): 最小銘柄数。

    Returns:
        pd.Series: 銘柄 → ウェイト（合計 1。5% の切り詰め前）。

    Examples:
        >>> pct = pd.Series({"a": 0.95, "b": 0.75, "c": 0.5, "d": 0.85})
        >>> t014_decision(pct, pd.Series(dtype=float), 0.8, 0.7, min_n=2).round(2).tolist()
        [0.5, 0.5]
    """
    chosen = select_hysteresis(pct, pre.index, enter, exit, min_n, None)
    tgt = pd.Series(1.0 / len(chosen), index=chosen)
    if pre.empty:
        return tgt
    return band_rebalance(tgt, pre, np.inf)


def _check(
    w0: pd.Series,
    w: pd.Series,
    pre: pd.Series,
    new: pd.Index,
    cap: pd.Series,
    leftover: float,
    max_weight: float,
) -> None:
    """水位合わせの約束（重さの保存・上限・継続保有を減らさない・5%）を確かめる（破れたら例外）。"""
    if abs(float(w.sum()) + leftover - float(w0.sum())) > CHECK_TOL:
        raise RuntimeError("水位合わせでウェイトの合計が保たれていない")
    if (w < -CHECK_TOL).any():
        raise RuntimeError("負のウェイト")
    if len(new) and (w.reindex(new) > cap.reindex(new) + CHECK_TOL).any():
        raise RuntimeError("新規の買いが上限を超えている")
    cont = w0.index.intersection(pre.index)
    if len(cont) and (w[cont] < w0[cont] - CHECK_TOL).any():
        raise RuntimeError("継続保有が減っている")
    up = w.index[(w > w0 + CHECK_TOL).to_numpy()]
    if len(up) and (w[up] > max_weight + CHECK_TOL).any():
        raise RuntimeError("配った先が 5% を超えている")


def apply_caps(
    w0: pd.Series,
    pre: pd.Series,
    adv_row: pd.Series,
    days: float = DAYS,
    aum_usd: float = AUM_USD,
    mode: str = "cap",
    max_weight: float = config.MAX_WEIGHT,
) -> tuple[pd.Series, dict[str, float], pd.DataFrame]:
    """1 か月分: w0 の新規の買いに上限をかけて水位合わせをし、約束を確かめる。

    Args:
        w0 (pd.Series): t014 の判断のウェイト。
        pre (pd.Series): 前月の保有のドリフト後のウェイト。
        adv_row (pd.Series): 銘柄 → 当月の ADV（USD）。
        days (float): 売買代金の何営業日分を上限にするか。
        aum_usd (float): 運用額（USD）。
        mode (str): ``"cap"`` か ``"exclude"``。
        max_weight (float): 1 銘柄の上限。

    Returns:
        tuple[pd.Series, dict[str, float], pd.DataFrame]: 水位合わせの後のウェイト、:func:`water_fill` の
        記録に数（``n_new``・``w_new``・``n_capped``・``w_capped0``・``n_zero``・``n_missing``）と、判断の
        最大ウェイト ``w_max`` を足したもの、新規の買いごとの表。``w_max`` が 5% を超える月（ドリフトで
        5% を超えた継続保有）は、``run_builder`` の ``enforce_cap`` が t014 と同じく切り詰めて全体に比例して
        配るので、上限にかかった新規の買いの最終のウェイトは上限をわずかに超えうる。

    Examples:
        >>> w, info, ev = apply_caps(w0, pre, adv_row)  # doctest: +SKIP
    """
    new = w0.index.difference(pre.index)
    limit = liquidity_limit(adv_row, new, days, aum_usd)
    cap = entry_caps(w0.reindex(new), limit, mode, max_weight)
    w, info = water_fill(w0, pre, new, cap, max_weight)
    _check(w0, w, pre, new, cap, info["leftover"], max_weight)
    w0n = w0.reindex(new)
    capped = (w0n > cap).to_numpy()
    zero = (cap <= 0).to_numpy()
    missing = adv_row.reindex(new).isna().to_numpy()
    events = pd.DataFrame(
        {
            "bid": new,
            "w0": w0n.to_numpy(),
            "limit": limit.to_numpy(),
            "cap": cap.to_numpy(),
            "w": w.reindex(new).to_numpy(),
            "capped": capped,
            "zero": zero,
            "missing_adv": missing,
        }
    )
    info = {
        **info,
        "n_new": float(len(new)),
        "w_new": float(w0n.sum()),
        "n_capped": float(capped.sum()),
        "w_capped0": float(w0n[capped].sum()),
        "n_zero": float(zero.sum()),
        "n_missing": float(missing.sum()),
        "w_max": float(w.max()),
    }
    return w, info, events


def capped_decision(
    pct: pd.Series,
    pre: pd.Series,
    adv_row: pd.Series,
    enter: float = 0.9,
    exit: float = 0.7,
    min_n: int = config.MIN_HOLDINGS,
    days: float = DAYS,
    aum_usd: float = AUM_USD,
    mode: str = "cap",
    max_weight: float = config.MAX_WEIGHT,
) -> tuple[pd.Series, dict[str, float], pd.DataFrame]:
    """1 か月分の判断: t014 の判断 → 上限 → 水位合わせ（30 銘柄を割るときだけ選び直す）。

    上限 0 の新規の買い（ADV が無い、``"exclude"`` では上限を超える）を外すと保有が ``min_n`` を割る月は、
    それらを候補から外して ``select_hysteresis`` で選び直す（次の順位の銘柄で ``min_n`` まで埋まる）。
    選び直しは、保有が ``min_n`` 以上になるか、外す銘柄が無くなるまで繰り返す。

    Args:
        pct (pd.Series): 銘柄 → 当月のパーセンタイル（欠損は除いたもの、``min_n`` 銘柄以上）。
        pre (pd.Series): 前月の保有のドリフト後のウェイト。
        adv_row (pd.Series): 銘柄 → 当月の ADV（USD）。
        enter (float): 組入の閾値。
        exit (float): 売却の閾値。
        min_n (int): 最小銘柄数。
        days (float): 売買代金の何営業日分を上限にするか。
        aum_usd (float): 運用額（USD）。
        mode (str): ``"cap"`` か ``"exclude"``。
        max_weight (float): 1 銘柄の上限。

    Returns:
        tuple[pd.Series, dict[str, float], pd.DataFrame]: ウェイト、記録（``reselect`` は選び直しの回数、
        ``n_dropped`` は選び直しで候補から外した銘柄の数。``n_zero``・``n_missing`` は外した銘柄も数える）、
        新規の買いごとの表（選び直しで外した銘柄は ``dropped=True``、``w=0``）。

    Examples:
        >>> w, info, ev = capped_decision(pct, pre, adv_row)  # doctest: +SKIP
    """
    excluded: list[str] = []
    dropped: list[pd.DataFrame] = []
    reselect = 0
    while True:
        p = pct if not excluded else pct.drop(excluded)
        w0 = t014_decision(p, pre, enter, exit, min_n)
        w, info, events = apply_caps(w0, pre, adv_row, days, aum_usd, mode, max_weight)
        zero = list(events.loc[events["zero"], "bid"])
        if int((w > 0).sum()) >= min_n or not zero or len(p) - len(zero) < min_n:
            break
        excluded.extend(zero)
        dropped.append(events[events["zero"]].assign(w=0.0))
        reselect += 1
    events = events.assign(dropped=False)
    if dropped:
        out = pd.concat(dropped, ignore_index=True).assign(dropped=True)
        events = pd.concat([events, out], ignore_index=True)
        info["n_zero"] = float(events["zero"].sum())
        info["n_missing"] = float(events["missing_adv"].sum())
    info["reselect"] = float(reselect)
    info["n_dropped"] = float(len(excluded))
    return w, info, events


def capped_portfolio(
    score: pd.DataFrame,
    enter: float = 0.9,
    exit: float = 0.7,
    days: float = DAYS,
    aum_usd: float = AUM_USD,
    mode: str = "cap",
    adv_usd: pd.DataFrame | None = None,
    min_n: int = config.MIN_HOLDINGS,
    max_weight: float = config.MAX_WEIGHT,
) -> CapBuild:
    """t014 の組み方に、新規の買いの流動性の上限を足して組む（``run_builder`` の判断関数）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。ユニバース内で順位を付ける。
        enter (float): 組入のパーセンタイル閾値（t014 は 0.90、t020 は 0.80）。
        exit (float): 売却のパーセンタイル閾値（t014 は 0.70、t020 は 0.50）。
        days (float): 新規の買いの上限（売買代金の何営業日分か。本命 20）。
        aum_usd (float): 上限を決める運用額（USD。本命 2.5 億ドル）。
        mode (str): ``"cap"``（本命）、``"exclude"``（診断: 上限を超える新規は買わない）、
            ``"off"``（上限なし = t014 の判断そのもの）。
        adv_usd (pd.DataFrame | None): 月末 × 銘柄の ADV（USD）。既定は :func:`adv_usd_panel`。
        min_n (int): 最小銘柄数。
        max_weight (float): 1 銘柄の上限。

    Returns:
        CapBuild: ウェイトと、月ごと・新規の買いごとの記録。

    Raises:
        ValueError: ``mode`` が :data:`MODES` に無いとき、または保有が ``min_n`` を割る月があるとき。

    Examples:
        >>> build = capped_portfolio(score, days=20, aum_usd=250e6)  # doctest: +SKIP
        >>> off = capped_portfolio(score, mode="off")  # doctest: +SKIP
    """
    if mode not in MODES:
        raise ValueError(mode)
    pct_all = cs_pct(score)
    adv = None
    if mode != "off":
        adv = adv_usd_panel() if adv_usd is None else adv_usd
    month_rows: list[dict[str, object]] = []
    event_frames: list[pd.DataFrame] = []

    def decide(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        if mode == "off":
            if len(pct) < min_n:
                return fallback_weights(s, min_n)
            return t014_decision(pct, s.pre, enter, exit, min_n)
        adv_row = adv.loc[s.t] if s.t in adv.index else pd.Series(dtype=float)
        if len(pct) < min_n:
            w0 = fallback_weights(s, min_n)
            w, info, events = apply_caps(
                w0, s.pre, adv_row, days, aum_usd, mode, max_weight
            )
            events = events.assign(dropped=False)
            info["reselect"] = 0.0
            info["n_dropped"] = 0.0
            info["fallback"] = 1.0
        else:
            w, info, events = capped_decision(
                pct,
                s.pre,
                adv_row,
                enter,
                exit,
                min_n,
                days,
                aum_usd,
                mode,
                max_weight,
            )
            info["fallback"] = 0.0
        month_rows.append({"t": s.t, **info})
        if len(events):
            event_frames.append(events.assign(t=s.t))
        return w

    weights = run_builder(decide, cap=max_weight, min_holdings=min_n)
    months = pd.DataFrame(month_rows).set_index("t") if month_rows else pd.DataFrame()
    events = (
        pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    )
    if len(events):
        events = events[["t", *[c for c in events.columns if c != "t"]]]
    return CapBuild(weights=weights, months=months, events=events)
