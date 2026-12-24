"""第 5 ラウンドの組み方: t014 の組み方（0.90 / 0.70、継続保有はドリフト）に、税を見る 2 つの規則を足す。

どちらの規則も使わない設定（``funding="default"``、``cliff=None``）では、
:func:`auto_research.common.portfolio.hysteresis_portfolio` の ``rebalance="drift"`` と完全に同じウェイトを返す
（``tests/test_round5.py`` で確かめる）。

1. **資金の作り方**（``funding``、t031）: 新規の買いが目標の ``min_scale``（25%）に届かない月だけ変える。
   - 今の規則（``band_rebalance`` の帯 ∞）は、届かないとき、目標から最も離れた継続保有（多くは大きく値上がりした
     勝ち銘柄）を目標の大きさまで戻し、その売りで資金を作る。
   - ``"tax"``: 新規を目標の ``min_scale`` 倍にそろえ、足りない分を、継続保有の先頭のロット（FIFO で最初に売られる分）の
     「1 単位売るときの税」の小さい順に、目標の ``floor`` 倍まで切り詰めて作る。損のロットは税が負なので先に使う。
   - ``"weight"``（診断）: 同じ仕組みで、切り詰めの順をウェイトの大きい順にする（税を見ない）。
   - ``"score"``（診断）: 切り詰めの順を順位の低い順にする。
   - ``"noscale"``（診断）: 切り詰めをせず、新規が目標の 5% まで小さくなることを許す。
   - 切り詰められる量の合計が足りない月は、今の規則に戻す（``BuildLog.fallback`` に数える）。
2. **組み直す頻度**（``every`` / ``offset``、t032）: ``every`` か月に 1 回だけ組み直し、ほかの月はドリフトのまま
   （ユニバースから外れた銘柄の売りと 5% の上限は毎月）。:func:`sleeve_build` は、組み直す月をずらした袖を
   袖の価値で加重して合わせる。
3. **長期になるまで待つ**（``cliff``）: 売る番の保有（順位 < ``exit``）で、短期の含み益が保有額の
   ``min_gain`` 以上あり、含み益のある短期のロットがすべて ``months`` か月以内に長期になり、順位が ``floor`` 以上なら、
   その月は売らない。実行前の点検で当たる回数が少なすぎると分かり、トライにはしなかった（回数の確認用に残す）。

判断の台帳は :class:`auto_research.common.portfolio.LotBook`（税・コスト控除前の近似 FIFO ロット）。

Examples:
    >>> from auto_research.common.taxbuild import CliffRule
    >>> CliffRule().months
    2
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.portfolio import (
    BuildState,
    LotBook,
    band_rebalance,
    cs_pct,
    fallback_weights,
    run_builder,
)

#: 短期・長期の譲渡益の税率（信託区分の現行税率）
RATE_SHORT: float = 0.2392
RATE_LONG: float = 0.1495
#: 資金の作り方の選択肢
FUNDINGS: tuple[str, ...] = ("default", "tax", "weight", "score", "noscale")


@dataclass(frozen=True)
class StopRule:
    """損切りの規則（t051）。

    判断月 t に、保有中の銘柄の「いまの保有期間の最初の月の月末から t までの累積リターン」が ``-loss`` 以下なら、
    順位に関係なく売る。売った銘柄は、その後 ``cool`` 回の判断月のあいだ、順位を ``cap`` 以下に抑えて新規に
    買わない（Han, Zhou & Zhu 2016 の損切りの月次版）。

    Attributes:
        loss (float): 損切りの下落率（0.15 なら −15%）。
        cool (int): 売った後に買い戻さない判断月の数（0 なら次の月から買える）。
        cap (float): 買い戻さない間に抑えるパーセンタイルの上限（買いの基準 0.90 未満）。

    Examples:
        >>> StopRule().loss, StopRule().cool
        (0.15, 3)
    """

    loss: float = 0.15
    cool: int = 3
    cap: float = 0.85


@dataclass(frozen=True, eq=False)
class SwapRule:
    """新規に買う銘柄のうち印の付いた銘柄を、同じ業種の印の無い銘柄に置き換える規則（t055・t056）。

    並行プロジェクトの i003（国有企業の置き換え）の「GICS だけ」の版と同じ手順。印の付いた銘柄 1 社の組入につき
    置き換えは 1 回で、その銘柄が元の規則なら保有され続ける間（パーセンタイルが売りの基準以上の間）は、もう置き換えない。

    Attributes:
        flag (pd.DataFrame): 月末 × 銘柄の真偽（国有企業なら True）。
        group (pd.DataFrame): 月末 × 銘柄の業種のコード（GICS 6 桁）。
        min_pct (float): 代わりの銘柄に求めるパーセンタイルの下限。
        replace (bool): False なら置き換えずに買わないだけ。
    """

    flag: pd.DataFrame
    group: pd.DataFrame
    min_pct: float = 0.5
    replace: bool = True


def swap_entries(
    pct: pd.Series,
    chosen: pd.Index,
    held: pd.Index,
    flag: pd.Series,
    group: pd.Series,
    slots: set[str],
    rule: SwapRule,
    exit: float,
    min_n: int = config.MIN_HOLDINGS,
) -> tuple[pd.Index, list[tuple[str, str]]]:
    """選んだ銘柄のうち、新規で印の付いた銘柄を置き換える（:class:`SwapRule`）。

    Args:
        pct (pd.Series): 銘柄 → パーセンタイル。
        chosen (pd.Index): 元の規則で選んだ銘柄。
        held (pd.Index): いまの保有銘柄。
        flag (pd.Series): 銘柄 → 印（無い銘柄は False とみなす）。
        group (pd.Series): 銘柄 → 業種のコード。
        slots (set[str]): 置き換え済みで、元の規則なら保有され続けている印の付いた銘柄（この関数が書き換える）。
        rule (SwapRule): 規則。
        exit (float): 売りの基準（``slots`` から外す基準）。
        min_n (int): 最小銘柄数（足りなければ印の無い銘柄を順位の高い順に足す）。

    Returns:
        tuple[pd.Index, list[tuple[str, str]]]: 置き換えた後の銘柄と、(元の銘柄, 代わりの銘柄) の一覧。

    Examples:
        >>> p = pd.Series({"psu": 0.95, "x": 0.8, "y": 0.6, "z": 0.9})
        >>> g = pd.Series({"psu": 1, "x": 1, "y": 1, "z": 2})
        >>> f = pd.Series({"psu": True})
        >>> rule = SwapRule(pd.DataFrame(), pd.DataFrame())
        >>> out, log = swap_entries(p, pd.Index(["psu", "z"]), pd.Index([]), f, g, set(), rule, 0.7, 1)
        >>> sorted(out), log
        (['x', 'z'], [('psu', 'x')])
    """
    is_f = flag.reindex(pct.index).fillna(False).astype(bool)
    slots.intersection_update(
        [b for b in slots if pct.get(b, 0.0) >= exit and is_f.get(b, False)]
    )
    new_f = [b for b in chosen if b not in held and is_f.get(b, False)]
    out = chosen.difference(new_f)
    log: list[tuple[str, str]] = []
    if rule.replace:
        code = group.reindex(pct.index)
        for b in sorted([b for b in new_f if b not in slots], key=lambda x: -pct[x]):
            pool = pct[
                (pct >= rule.min_pct)
                & ~is_f
                & ~pct.index.isin(out)
                & ~pct.index.isin(held)
            ]
            if pool.empty:
                continue
            slots.add(b)
            if pd.isna(code.get(b)):
                continue
            same = pool[code.reindex(pool.index) == code[b]]
            if len(same):
                sub = same.idxmax()
                out = out.union([sub])
                log.append((b, sub))
    if len(out) < min_n:
        rest = pct.drop(out, errors="ignore")
        rest = rest[~is_f.reindex(rest.index).fillna(False)].sort_values(
            ascending=False
        )
        out = out.union(rest.index[: min_n - len(out)])
    return out, log


def cum_log_returns() -> pd.DataFrame:
    """月次リターン（:func:`data.returns`）の対数の累積和（欠損は 0）を返す。

    行 t は月 t の末までの累積。月 a の末から月 b の末までのリターンは ``exp(c[b] − c[a]) − 1``。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> c = cum_log_returns()  # doctest: +SKIP
    """
    r = data.returns("rtn").clip(lower=-0.99)
    return np.log1p(r.fillna(0.0)).cumsum()


def return_since(
    cum: pd.DataFrame, since: dict[str, pd.Timestamp], t: pd.Timestamp, names: pd.Index
) -> pd.Series:
    """保有期間の最初の月の月末から t の月末までの累積リターンを返す。

    Args:
        cum (pd.DataFrame): :func:`cum_log_returns` の結果。
        since (dict[str, pd.Timestamp]): 銘柄 → 保有期間の最初の月。
        t (pd.Timestamp): 判断月。
        names (pd.Index): 対象の銘柄。

    Returns:
        pd.Series: 銘柄 → 累積リターン（分からなければ NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])
        >>> c = pd.DataFrame({"a": np.log([1.0, 0.9, 0.8])}, index=idx)
        >>> round(float(return_since(c, {"a": idx[0]}, idx[2], pd.Index(["a"]))["a"]), 2)
        -0.2
    """
    out = {}
    for n in names:
        a = since.get(n)
        if (
            a is None
            or n not in cum.columns
            or a not in cum.index
            or t not in cum.index
        ):
            out[n] = np.nan
            continue
        out[n] = float(np.expm1(cum.at[t, n] - cum.at[a, n]))
    return pd.Series(out, dtype=float)


@dataclass(frozen=True)
class CliffRule:
    """長期になるまで待つ規則。

    Attributes:
        months (int): 何か月以内に長期になるなら待つか。
        min_gain (float): 短期の含み益の下限（保有額比）。
        floor (float): 待つ保有の順位の下限（パーセンタイル）。
    """

    months: int = 2
    min_gain: float = 0.10
    floor: float = 0.50


@dataclass(frozen=True, eq=False)
class TimingRule:
    """短い期間のシグナルで、売買の時期だけをずらす規則（第 7 ラウンド、t041）。

    何を持つかは元のスコアで決め、1 か月先にだけ効くシグナルは「いつ売買するか」にだけ使う。

    Attributes:
        signal (pd.DataFrame): 月末 × 銘柄のシグナルのパーセンタイル（大きいほど翌月が良い）。
        sell_q (float): 売るはずの保有（順位が売りの基準未満）のうち、シグナルが上位 ``sell_q`` なら今月は売らない。
            0 なら使わない。
        buy_q (float): 新規に買うはずの銘柄（順位が買いの基準以上）のうち、シグナルが下位 ``buy_q`` なら今月は
            買わない。0 なら使わない。
        floor (float): 売りを遅らせる保有の順位の下限（これ未満に落ちた保有は遅らせずに売る）。
    """

    signal: pd.DataFrame
    sell_q: float = 0.2
    buy_q: float = 0.2
    floor: float = 0.5


@dataclass
class BuildLog:
    """組み立ての記録（月ごと）。

    Attributes:
        rows (dict[pd.Timestamp, dict[str, float]]): 月 → 記録。``short``（資金が足りなかったか）、
            ``fallback``（今の規則に戻したか）、``trim``（切り詰めた量、ウェイト）、``trim_cost``
            （切り詰めた先頭のロットの税の加重平均、保有額比）、``kept``（待った銘柄の数）、``kept_w``
            （待った銘柄のウェイト）。
    """

    rows: dict[pd.Timestamp, dict[str, float]] = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        """記録を表にする。

        Returns:
            pd.DataFrame: 月 × 記録。
        """
        return pd.DataFrame.from_dict(self.rows, orient="index").sort_index()


def first_lot_cost(book: LotBook, t: pd.Timestamp, names: pd.Index) -> pd.Series:
    """銘柄ごとに、先頭のロットを 1 単位売るときの税（保有額比）を返す。

    税 = 税率 × (価格 − 取得単価) / 価格。税率はロットが ``t`` で長期（取得から 12 か月超）なら
    :data:`RATE_LONG`、そうでなければ :data:`RATE_SHORT`。損なら負。

    Args:
        book (LotBook): 近似ロット台帳（``t`` の価格まで進めてある）。
        t (pd.Timestamp): 判断月。
        names (pd.Index): 銘柄。

    Returns:
        pd.Series: 銘柄 → 税（保有額比）。ロットの無い銘柄は 0。

    Examples:
        >>> first_lot_cost(book, pd.Timestamp("2015-06-30"), pd.Index(["a"]))  # doctest: +SKIP
    """
    out = {}
    for b in names:
        q = book.lots.get(b)
        if not q:
            out[b] = 0.0
            continue
        lot = q[0]
        p = float(book.price[b])
        long = t > lot.acq + pd.DateOffset(months=12)
        rate = RATE_LONG if long else RATE_SHORT
        out[b] = rate * (p - lot.price) / p if p > 0 else 0.0
    return pd.Series(out, dtype=float)


def cliff_keep(
    book: LotBook,
    t: pd.Timestamp,
    candidates: pd.Index,
    rule: CliffRule,
) -> pd.Index:
    """「長期になるまで待つ」に当たる銘柄を返す。

    含み益のある短期のロット（``t`` で取得から 12 か月以内）の益の合計が保有額の ``min_gain`` 以上で、
    それらがすべて ``t`` の ``months`` か月後の月末には長期になる銘柄。

    Args:
        book (LotBook): 近似ロット台帳。
        t (pd.Timestamp): 判断月。
        candidates (pd.Index): 売る番で、順位が ``floor`` 以上の保有銘柄。
        rule (CliffRule): 規則。

    Returns:
        pd.Index: 待つ銘柄。

    Examples:
        >>> cliff_keep(book, t, pd.Index(["a"]), CliffRule())  # doctest: +SKIP
    """
    later = t + pd.offsets.MonthEnd(rule.months)
    keep = []
    for b in candidates:
        q = book.lots.get(b)
        if not q:
            continue
        p = float(book.price[b])
        value = p * sum(lot.units for lot in q)
        if value <= 0:
            continue
        gain = 0.0
        ok = True
        for lot in q:
            if t > lot.acq + pd.DateOffset(months=12):
                continue
            g = (p - lot.price) * lot.units
            if g <= 0:
                continue
            gain += g
            if not later > lot.acq + pd.DateOffset(months=12):
                ok = False
        if ok and gain >= rule.min_gain * value and gain > 0:
            keep.append(b)
    return pd.Index(keep)


def select_with_keep(
    pct: pd.Series,
    held: pd.Index,
    enter: float,
    exit: float,
    extra_keep: pd.Index,
    min_n: int = config.MIN_HOLDINGS,
) -> pd.Index:
    """:func:`auto_research.common.portfolio.select_hysteresis` に、売らずに残す銘柄を足した版。

    ``extra_keep`` が空なら ``select_hysteresis(pct, held, enter, exit, min_n)`` と同じ結果を返す。

    Args:
        pct (pd.Series): 銘柄 → パーセンタイル。
        held (pd.Index): いまの保有銘柄。
        enter (float): 組入の閾値。
        exit (float): 売却の閾値。
        extra_keep (pd.Index): 順位が ``exit`` 未満でも残す保有銘柄。
        min_n (int): 最小銘柄数。

    Returns:
        pd.Index: 選んだ銘柄。

    Examples:
        >>> p = pd.Series({"a": 0.95, "b": 0.6, "c": 0.5})
        >>> sorted(select_with_keep(p, pd.Index(["b"]), 0.9, 0.7, pd.Index(["b"]), min_n=1))
        ['a', 'b']
    """
    pct = pct.dropna()
    keep = pct[(pct >= exit) & pct.index.isin(held)].index
    keep = keep.union(pct.index.intersection(extra_keep))
    new = pct[(pct >= enter) & ~pct.index.isin(held)].index
    chosen = keep.union(new)
    if len(chosen) < min_n:
        rest = pct.drop(chosen).sort_values(ascending=False)
        chosen = chosen.union(rest.index[: min_n - len(chosen)])
    return chosen


def fund(
    tgt: pd.Series,
    pre: pd.Series,
    order: pd.Series,
    min_scale: float = 0.25,
    floor: float = 0.5,
) -> tuple[pd.Series | None, float]:
    """新規の買いの資金が足りない月に、継続保有を ``order`` の小さい順に切り詰めて資金を作る。

    継続保有はドリフトのまま、売却で空いた分 ``rest`` を新規に配る。新規が目標の ``min_scale`` 倍に届かない
    （``rest < min_scale × Σ目標_新規``）ときだけ、足りない分を継続保有から切り詰める。各銘柄は目標の ``floor``
    倍までしか切り詰めない。

    Args:
        tgt (pd.Series): 選んだ銘柄 → 目標ウェイト（合計 1）。
        pre (pd.Series): 保有銘柄 → ドリフト後のウェイト。
        order (pd.Series): 継続保有 → 切り詰める順の鍵（小さいほど先）。
        min_scale (float): 新規の大きさの下限（目標比）。
        floor (float): 切り詰めの下限（目標比）。

    Returns:
        tuple[pd.Series | None, float]: ウェイト（合計 1）と切り詰めた量。資金が足りない月でなければ
        ``(None, 0.0)``（呼び出し側が今の規則を使う）。切り詰められる量が足りなければ ``(None, nan)``。

    Examples:
        >>> tgt = pd.Series(0.25, index=list("abcd"))
        >>> pre = pd.Series({"a": 0.6, "b": 0.2, "c": 0.2})
        >>> w, s = fund(tgt, pre, pd.Series({"a": 1.0, "b": 0.0, "c": 2.0}))
        >>> w.round(4).to_dict()
        {'a': 0.6, 'b': 0.1375, 'c': 0.2, 'd': 0.0625}
    """
    cont = tgt.index.intersection(pre.index)
    new = tgt.index.difference(cont)
    if len(new) == 0:
        return None, 0.0
    d = pre.reindex(cont).astype(float)
    rest = 1.0 - float(d.sum())
    need = min_scale * float(tgt[new].sum())
    if rest >= need:
        return None, 0.0
    short = need - rest
    room = (d - floor * tgt.reindex(cont)).clip(lower=0.0)
    if float(room.sum()) < short - 1e-12:
        return None, float("nan")
    keys = pd.DataFrame({"k": order.reindex(cont).fillna(0.0), "w": -d})
    seq = keys.sort_values(["k", "w"], kind="mergesort").index
    cut = pd.Series(0.0, index=cont)
    left = short
    for b in seq:
        if left <= 1e-15:
            break
        take = min(float(room[b]), left)
        cut[b] = take
        left -= take
    w = pd.concat([d - cut, tgt[new] * min_scale])
    return w.reindex(tgt.index), short


def tax_build(
    score: pd.DataFrame,
    enter: float = 0.9,
    exit: float = 0.7,
    funding: str = "default",
    cliff: CliffRule | None = None,
    min_scale: float = 0.25,
    floor: float = 0.5,
    every: int = 1,
    offset: int = 0,
    fast_exit: float | None = None,
    min_n: int = config.MIN_HOLDINGS,
    timing: TimingRule | None = None,
    sizer: Callable[[pd.Index, pd.Timestamp], pd.Series] | None = None,
    stop: StopRule | None = None,
    swap: SwapRule | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """t014 の組み方に、資金の作り方・組み直す頻度・長期待ちの規則を足してウェイトを作る。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        enter (float): 組入のパーセンタイル閾値。
        exit (float): 売却のパーセンタイル閾値。
        funding (str): 資金の作り方（:data:`FUNDINGS`）。
        cliff (CliffRule | None): 長期待ちの規則。``None`` なら待たない。
        min_scale (float): 新規の大きさの下限（目標比。今の規則と同じ 0.25）。
        floor (float): 切り詰めの下限（目標比）。
        every (int): 何か月に 1 回組み直すか（1 なら毎月）。
        offset (int): 組み直す月のずれ（判断月の通し番号 ``k`` が ``(k − offset) % every == 0`` の月に組み直す）。
            最初の月は必ず組む。
        fast_exit (float | None): 組み直さない月にも、順位がこの値未満の保有を売る（t034 の「速い売り」）。
            売った分は残りの保有に比例して配る。順位の無い保有は残す。``None`` なら売らない。
        min_n (int): 最小銘柄数。
        timing (TimingRule | None): 売買の時期をずらす規則（:class:`TimingRule`）。``None`` なら使わない。
        sizer (Callable[[pd.Index, pd.Timestamp], pd.Series] | None): (選んだ銘柄, 判断月) → 目標ウェイト
            （合計 1）。新規組入の大きさの比を決める（t044）。``None`` なら等ウェイト（今の規則）。
        stop (StopRule | None): 損切りの規則（:class:`StopRule`、t051）。``None`` なら使わない。
        swap (SwapRule | None): 新規の置き換えの規則（:class:`SwapRule`、t055・t056）。``None`` なら使わない。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア月 × 銘柄のウェイトと、月ごとの記録（:class:`BuildLog`）。
        ``swap_hit`` / ``swapped`` は、買うはずだった印の付いた銘柄のうち置き換えの対象になった数と、置き換えた数。
        記録の ``off`` は、組み直さなかった月なら 1。``sell_delayed`` / ``buy_delayed`` は時期をずらした銘柄の数。
        ``stopped`` / ``stopped_w`` は損切りで売った銘柄の数とウェイト、``stop_blocked`` は買い戻しを止めた銘柄の数。

    Raises:
        ValueError: ``funding`` が :data:`FUNDINGS` に無いとき。

    Examples:
        >>> w, log = tax_build(score, funding="tax", cliff=CliffRule())  # doctest: +SKIP
    """
    if funding not in FUNDINGS:
        raise ValueError(funding)
    pct_all = cs_pct(score)
    log = BuildLog()
    months = data.score_months()
    pos = {t: k for k, t in enumerate(months)}
    cum = cum_log_returns() if stop is not None else None
    block_until: dict[str, int] = {}
    slots: set[str] = set()

    def decide(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        rec = {
            "short": 0.0,
            "fallback": 0.0,
            "trim": 0.0,
            "trim_cost": np.nan,
            "kept": 0.0,
            "kept_w": 0.0,
            "off": 0.0,
            "fast_sold": 0.0,
            "fast_sold_w": 0.0,
            "sell_delayed": 0.0,
            "buy_delayed": 0.0,
            "stopped": 0.0,
            "stopped_w": 0.0,
            "stop_blocked": 0.0,
            "swap_hit": 0.0,
            "swapped": 0.0,
        }
        log.rows[s.t] = rec
        if every > 1 and not s.pre.empty and (pos[s.t] - offset) % every != 0:
            keep = s.pre[s.pre.index.isin(s.members)]
            if fast_exit is not None:
                p_keep = pct.reindex(keep.index)
                gone = p_keep[p_keep < fast_exit].index
                rec["fast_sold"] = float(len(gone))
                rec["fast_sold_w"] = float(keep.reindex(gone).sum())
                keep = keep.drop(gone)
            if len(keep) >= min_n:
                rec["off"] = 1.0
                return keep
        if len(pct) < min_n:
            return fallback_weights(s, min_n)
        held = s.pre.index
        extra = pd.Index([])
        if cliff is not None and not s.pre.empty:
            p_held = pct.reindex(held).dropna()
            cand = p_held[(p_held < exit) & (p_held >= cliff.floor)].index
            extra = cliff_keep(s.book, s.t, cand, cliff)
            rec["kept"] = float(len(extra))
            rec["kept_w"] = float(s.pre.reindex(extra).sum())
        pct_sel = pct
        if timing is not None:
            tp = (
                timing.signal.loc[s.t]
                if s.t in timing.signal.index
                else pd.Series(dtype=float)
            )
            if timing.sell_q > 0 and not s.pre.empty:
                p_held = pct.reindex(held).dropna()
                cand = p_held[(p_held < exit) & (p_held >= timing.floor)].index
                delay = cand[(tp.reindex(cand) >= 1.0 - timing.sell_q).to_numpy()]
                extra = extra.union(delay)
                rec["sell_delayed"] = float(len(delay))
            if timing.buy_q > 0:
                new_c = pct[(pct >= enter) & ~pct.index.isin(held)].index
                skip = new_c[(tp.reindex(new_c) <= timing.buy_q).to_numpy()]
                pct_sel = pct.drop(skip)
                rec["buy_delayed"] = float(len(skip))
        if stop is not None:
            k = pos[s.t]
            pct_sel = pct_sel.copy()
            if not s.pre.empty:
                rs = return_since(cum, s.since, s.t, held)
                hit = rs[rs <= -stop.loss].index.intersection(pct_sel.index)
                for n in hit:
                    block_until[n] = k + stop.cool
                pct_sel.loc[hit] = 0.0
                extra = extra.difference(hit)
                rec["stopped"] = float(len(hit))
                rec["stopped_w"] = float(s.pre.reindex(hit).sum())
            else:
                hit = pd.Index([])
            blocked = pd.Index(
                [n for n, u in block_until.items() if k <= u and n not in hit]
            ).intersection(pct_sel.index)
            pct_sel.loc[blocked] = np.minimum(pct_sel.loc[blocked], stop.cap)
            rec["stop_blocked"] = float(len(blocked))
        chosen = select_with_keep(pct_sel, held, enter, exit, extra, min_n)
        if swap is not None:
            empty = pd.Series(dtype=float)
            before = chosen
            chosen, swaps = swap_entries(
                pct_sel,
                chosen,
                held,
                swap.flag.loc[s.t] if s.t in swap.flag.index else empty,
                swap.group.loc[s.t] if s.t in swap.group.index else empty,
                slots,
                swap,
                exit,
                min_n,
            )
            rec["swap_hit"] = float(len(before.difference(chosen)))
            rec["swapped"] = float(len(swaps))
        if sizer is None:
            tgt = pd.Series(1.0 / len(chosen), index=chosen)
        else:
            tgt = sizer(chosen, s.t).reindex(chosen).fillna(0.0)
            tgt = tgt / float(tgt.sum())
        if s.pre.empty:
            return tgt
        if funding == "default":
            return band_rebalance(tgt, s.pre, np.inf)
        if funding == "noscale":
            return band_rebalance(tgt, s.pre, np.inf, min_scale=0.05)
        cont = tgt.index.intersection(s.pre.index)
        if funding == "tax":
            order = first_lot_cost(s.book, s.t, cont)
        elif funding == "weight":
            order = -s.pre.reindex(cont)
        else:
            order = pct.reindex(cont)
        w, short = fund(tgt, s.pre, order, min_scale, floor)
        if w is None:
            if np.isnan(short):
                rec["short"] = 1.0
                rec["fallback"] = 1.0
            return band_rebalance(tgt, s.pre, np.inf)
        rec["short"] = 1.0
        cut = (s.pre.reindex(cont) - w.reindex(cont)).clip(lower=0.0)
        rec["trim"] = float(cut.sum())
        if funding == "tax" and rec["trim"] > 0:
            rec["trim_cost"] = float((cut * order.reindex(cont)).sum() / cut.sum())
        return w

    weights = run_builder(decide, months=months)
    return weights, log.frame()


def combine_sleeves(sleeves: list[pd.DataFrame]) -> pd.DataFrame:
    """袖のウェイトを、袖の価値（税・コスト控除前）で加重して 1 つのポートフォリオにする。

    袖 ``s`` の価値は最初の月に ``1/n``、以後 ``V_s[k] = V_s[k−1] · (1 + Σ_i W_s[k−1, i] · r_{k, i})``
    （``r`` は判断月 ``k`` の月のリターン、欠損は 0）。全体のウェイトは ``Σ_s V_s W_s / Σ_s V_s``。
    袖の間で売買しないので、どの袖も組み直さない月の全体のウェイトは、前月の全体のドリフトに一致する。

    Args:
        sleeves (list[pd.DataFrame]): 袖ごとのスコア月 × 銘柄のウェイト（同じ月の並び）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト（合計 1）。

    Examples:
        >>> w = combine_sleeves([w0, w1, w2])  # doctest: +SKIP
    """
    cols = sleeves[0].columns
    for w in sleeves[1:]:
        cols = cols.union(w.columns)
    idx = sleeves[0].index
    arrs = [w.reindex(index=idx, columns=cols).fillna(0.0).to_numpy() for w in sleeves]
    rtn = data.returns("rtn").reindex(index=idx, columns=cols).fillna(0.0).to_numpy()
    n = len(sleeves)
    vals = np.full(n, 1.0 / n)
    out = np.zeros_like(arrs[0])
    for k in range(len(idx)):
        if k > 0:
            vals = vals * np.array([1.0 + float(a[k - 1] @ rtn[k]) for a in arrs])
        mix = sum(v * a[k] for v, a in zip(vals, arrs, strict=True))
        out[k] = mix / mix.sum()
    return pd.DataFrame(out, index=idx, columns=cols)


def sleeve_build(
    score: pd.DataFrame, n_sleeves: int = 3, **kwargs: object
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """組み直す月をずらした ``n_sleeves`` 個の袖（それぞれ ``n_sleeves`` か月に 1 回組み直す）を合わせる。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        n_sleeves (int): 袖の数（= 組み直す間隔の月数）。
        **kwargs (object): :func:`tax_build` に渡すほかの引数（``every`` と ``offset`` 以外）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 全体のウェイトと、袖ごとの記録を縦に並べた表（列 ``sleeve`` 付き）。

    Examples:
        >>> w, log = sleeve_build(score, 3)  # doctest: +SKIP
    """
    ws, logs = [], []
    for o in range(n_sleeves):
        w, lg = tax_build(score, every=n_sleeves, offset=o, **kwargs)  # type: ignore[arg-type]
        ws.append(w)
        logs.append(lg.assign(sleeve=o))
    return combine_sleeves(ws), pd.concat(logs)
