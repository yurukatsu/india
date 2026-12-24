"""ポートフォリオを月ごとに逐次組む部品（スコアの正規化、選択、ウェイト、ドリフト、近似ロット台帳）。

- :func:`cs_pct` / :func:`combine` でスコアをユニバース内の順位パーセンタイルにして合成する。
- :func:`run_builder` は月ごとに ``decide(state)`` を呼び、返った目標ウェイトに 5% 上限と正規化を
  かけて並べる。``state`` には前月からドリフトしたウェイト（``pre``）、保有開始月、近似ロット台帳
  （:class:`LotBook`）が入るので、税を意識した売りの判断に使える。
- :func:`hysteresis_portfolio` はよく使う「上位で入れ、下位に落ちたら出す」を 1 関数にしたもの。

日付の規約: ``decide`` はスコア月 ``t`` の月末に呼ばれ、``t`` までのデータだけを使う。返したウェイトは
月 ``t+1`` のリターンを得る。

Examples:
    >>> from auto_research.common.portfolio import hysteresis_portfolio
    >>> w = hysteresis_portfolio(score, enter=0.9, exit=0.7)  # doctest: +SKIP
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphaeval.quantile import cap_weights

from . import config, data


def cs_pct(panel: pd.DataFrame, universe_only: bool = True) -> pd.DataFrame:
    """各月の横断面で中央順位パーセンタイル ``(rank − 0.5) / N`` に変換する（高いほど上位）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄のスコア。
        universe_only (bool): ユニバース構成銘柄に絞ってから順位を付けるか。

    Returns:
        pd.DataFrame: 0〜1 のパーセンタイル（欠損は NaN）。

    Examples:
        >>> p = pd.DataFrame({"a": [1.0], "b": [2.0]}, index=pd.to_datetime(["2020-01-31"]))
        >>> cs_pct(p, universe_only=False).iloc[0].tolist()
        [0.25, 0.75]
    """
    x = data.mask_universe(panel) if universe_only else panel
    r = x.rank(axis=1, method="average")
    n = x.notna().sum(axis=1)
    return r.sub(0.5).div(n, axis=0)


def combine(
    parts: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
    min_valid: float = 0.5,
) -> pd.DataFrame:
    """パーセンタイルのパネルを加重平均して合成スコアにする（欠損は残りで再正規化）。

    Args:
        parts (dict[str, pd.DataFrame]): 名前 → パーセンタイル（:func:`cs_pct`、向きは揃えておく）。
        weights (dict[str, float] | None): 名前 → 重み（既定は等ウェイト）。
        min_valid (float): 有効な重みの合計がこの割合未満の銘柄は NaN。

    Returns:
        pd.DataFrame: 合成スコア（月末 × 銘柄）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> a = pd.DataFrame({"x": [0.2], "y": [0.8]}, index=idx)
        >>> b = pd.DataFrame({"x": [0.6], "y": [np.nan]}, index=idx)
        >>> combine({"a": a, "b": b}).iloc[0].round(2).tolist()
        [0.4, 0.8]
    """
    weights = weights or {k: 1.0 for k in parts}
    total = sum(abs(v) for v in weights.values())
    idx = None
    cols = None
    for p in parts.values():
        idx = p.index if idx is None else idx.union(p.index)
        cols = p.columns if cols is None else cols.union(p.columns)
    num = pd.DataFrame(0.0, index=idx, columns=cols)
    den = pd.DataFrame(0.0, index=idx, columns=cols)
    for k, p in parts.items():
        wk = weights.get(k, 0.0)
        if wk == 0:
            continue
        x = p.reindex(index=idx, columns=cols)
        if wk < 0:
            x = 1.0 - x
        ok = x.notna()
        num += x.fillna(0.0) * abs(wk)
        den += ok * abs(wk)
    out = num / den.where(den > 0)
    return out.where(den >= min_valid * total)


def enforce_cap(w: pd.Series, cap: float = config.MAX_WEIGHT) -> pd.Series:
    """非負に切り、合計 1 に正規化し、1 銘柄の上限をかける。

    Args:
        w (pd.Series): 銘柄 → 目標ウェイト（スケールは任意）。
        cap (float): 1 銘柄の上限。

    Returns:
        pd.Series: 正のウェイトだけの Series（合計 1、各 ``cap`` 以下）。

    Examples:
        >>> enforce_cap(pd.Series({"a": 10.0, "b": 1.0, "c": 1.0}), cap=0.5).round(2).tolist()
        [0.5, 0.25, 0.25]
    """
    w = w[w > 0].astype(float)
    if w.empty:
        return w
    w = w / w.sum()
    if (w > cap + 1e-12).any():
        w = cap_weights(w, cap).dropna()
        w = w[w > 0]
    return w / w.sum()


@dataclass
class _Lot:
    """近似ロット（取得月・数量・取得価格）。"""

    acq: pd.Timestamp
    units: float
    price: float


@dataclass
class LotBook:
    """税を意識した判断のための近似 FIFO ロット台帳（税控除前の価値で追う）。

    評価の台帳（``alphaeval.simulate_after_tax``）と同じく、価格は月次リターンから作った指数で、
    数量は ``w·V / P``。税・コストは価値から引かない（判断用の近似）。

    Attributes:
        value (float): ポートフォリオ価値（税控除前）。
        price (pd.Series): 銘柄 → 価格指数（当月末）。
        lots (dict[str, deque]): 銘柄 → ロットの deque（取得順）。
    """

    value: float = 1.0
    price: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    lots: dict[str, deque] = field(default_factory=dict)

    def advance(self, r: pd.Series) -> None:
        """1 か月進める（価格指数と価値を当月のリターンで更新する）。

        Args:
            r (pd.Series): 銘柄 → 当月のリターン（欠損は 0）。

        Returns:
            None
        """
        held = [b for b in self.lots if self.lots[b]]
        if not held:
            return
        rr = r.reindex(held).fillna(0.0)
        old_val = sum(self.units(b) * self.price[b] for b in held)
        for b in held:
            self.price[b] = self.price[b] * (1.0 + rr[b])
        new_val = sum(self.units(b) * self.price[b] for b in held)
        self.value = self.value * (new_val / old_val) if old_val > 0 else self.value

    def units(self, bid: str) -> float:
        """保有数量を返す。"""
        return float(sum(lot.units for lot in self.lots.get(bid, ())))

    def weights(self) -> pd.Series:
        """いまの保有ウェイト（価値比）を返す。"""
        vals = {b: self.units(b) * self.price[b] for b in self.lots if self.lots[b]}
        s = pd.Series(vals, dtype=float)
        tot = s.sum()
        return s / tot if tot > 0 else s

    def rebalance(self, t: pd.Timestamp, target: pd.Series) -> None:
        """目標ウェイトに合わせて売買する（売りは FIFO、買いは新ロット）。

        Args:
            t (pd.Timestamp): 判断月（月末）。
            target (pd.Series): 銘柄 → 目標ウェイト（合計 1）。

        Returns:
            None
        """
        names = set(target.index) | {b for b in self.lots if self.lots[b]}
        for b in names:
            if b not in self.price or not np.isfinite(self.price.get(b, np.nan)):
                self.price[b] = 1.0
            want = float(target.get(b, 0.0)) * self.value / self.price[b]
            have = self.units(b)
            delta = want - have
            if delta < -1e-15:
                self._sell(b, -delta)
            elif delta > 1e-15:
                self.lots.setdefault(b, deque()).append(
                    _Lot(t, delta, float(self.price[b]))
                )
        for b in [b for b in self.lots if not self.lots[b]]:
            del self.lots[b]

    def _sell(self, bid: str, units: float) -> None:
        """FIFO で数量を減らす。"""
        q = self.lots.get(bid, deque())
        while units > 1e-15 and q:
            lot = q[0]
            take = min(lot.units, units)
            lot.units -= take
            units -= take
            if lot.units <= 1e-15:
                q.popleft()

    def gain_profile(self, t: pd.Timestamp, horizon: int = 0) -> pd.DataFrame:
        """銘柄ごとに、全部売ったときの実現益の内訳（価値比）を返す。

        Args:
            t (pd.Timestamp): 判断月。
            horizon (int): 何か月後に売る想定か（長期判定をその月で行う）。

        Returns:
            pd.DataFrame: 銘柄 × ``value``（保有価値、ポートフォリオ比）、``st_gain`` / ``lt_gain``
            （短期 / 長期の損益、ポートフォリオ比、損は負）、``st_value``（短期ロットの価値）、
            ``gain_pct``（含み損益率）、``first_acq``（最古ロットの取得月）。

        Examples:
            >>> book.gain_profile(pd.Timestamp("2015-06-30"))  # doctest: +SKIP
        """
        sell_date = t + pd.offsets.MonthEnd(horizon)
        rows = {}
        for b, q in self.lots.items():
            if not q:
                continue
            p = float(self.price[b])
            st = lt = st_val = val = cost = 0.0
            for lot in q:
                g = (p - lot.price) * lot.units
                v = p * lot.units
                val += v
                cost += lot.price * lot.units
                if sell_date > lot.acq + pd.DateOffset(months=12):
                    lt += g
                else:
                    st += g
                    st_val += v
            rows[b] = {
                "value": val / self.value,
                "st_gain": st / self.value,
                "lt_gain": lt / self.value,
                "st_value": st_val / self.value,
                "gain_pct": val / cost - 1.0 if cost > 0 else 0.0,
                "first_acq": q[0].acq,
            }
        return pd.DataFrame.from_dict(rows, orient="index")


@dataclass
class BuildState:
    """:func:`run_builder` が ``decide`` に渡す状態。

    Attributes:
        t (pd.Timestamp): 判断月（月末）。
        pre (pd.Series): 前月の保有を当月のリターンでドリフトさせたウェイト（保有銘柄のみ）。
        since (dict[str, pd.Timestamp]): 保有銘柄 → いまの保有期間の最初の月。
        book (LotBook): 近似ロット台帳（当月末の価格まで進めてある）。
        members (pd.Index): 当月のユニバース構成銘柄。
    """

    t: pd.Timestamp
    pre: pd.Series
    since: dict[str, pd.Timestamp]
    book: LotBook
    members: pd.Index


def run_builder(
    decide: Callable[[BuildState], pd.Series],
    months: pd.DatetimeIndex | None = None,
    cap: float = config.MAX_WEIGHT,
    min_holdings: int = config.MIN_HOLDINGS,
) -> pd.DataFrame:
    """月ごとに ``decide`` を呼んでウェイトのパネルを作る。

    ``decide(state)`` は目標ウェイト（銘柄 → 非負の値）を返す。ここでユニバース外を落とし、
    :func:`enforce_cap` で上限と正規化をかける。保有が ``min_holdings`` に満たないと例外。

    Args:
        decide (Callable[[BuildState], pd.Series]): 判断関数。
        months (pd.DatetimeIndex | None): 判断月（既定は :func:`data.score_months`）。
        cap (float): 1 銘柄の上限。
        min_holdings (int): 保有銘柄数の下限。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト（非保有は 0）。

    Raises:
        ValueError: 保有が下限に満たない月があるとき。

    Examples:
        >>> w = run_builder(lambda s: pd.Series(1.0, index=s.members[:40]))  # doctest: +SKIP
    """
    months = data.score_months() if months is None else months
    rtn = data.returns("rtn")
    mem = data.members()
    book = LotBook()
    pre = pd.Series(dtype=float)
    since: dict[str, pd.Timestamp] = {}
    out: dict[pd.Timestamp, pd.Series] = {}
    for t in months:
        members = mem.columns[mem.loc[t].to_numpy()]
        state = BuildState(t=t, pre=pre, since=dict(since), book=book, members=members)
        target = decide(state)
        target = target[target.index.isin(members)]
        w = enforce_cap(target, cap)
        if len(w) < min_holdings:
            raise ValueError(f"{t:%Y-%m}: 保有 {len(w)} 銘柄（下限 {min_holdings}）")
        out[t] = w
        since = {b: since.get(b, t) for b in w.index}
        book.rebalance(t, w)
        nxt = t + pd.offsets.MonthEnd(1)
        r = rtn.loc[nxt] if nxt in rtn.index else pd.Series(dtype=float)
        rr = r.reindex(w.index).fillna(0.0)
        grown = w * (1.0 + rr)
        pre = grown / grown.sum() if grown.sum() > 0 else grown
        book.advance(r)
    return pd.DataFrame(out).T.fillna(0.0)


def select_hysteresis(
    pct: pd.Series,
    held: pd.Index,
    enter: float,
    exit: float,
    min_n: int = config.MIN_HOLDINGS,
    max_n: int | None = None,
) -> pd.Index:
    """「``enter`` 以上で入れ、``exit`` 未満で出す」で銘柄を選ぶ（数の上下限つき）。

    保有中の銘柄は ``exit`` 以上なら残し、新規は ``enter`` 以上を入れる。``min_n`` に満たなければ
    残りを順位の高い順に足し、``max_n`` を超えればパーセンタイルの低い順に落とす。

    Args:
        pct (pd.Series): 銘柄 → パーセンタイル（当月のユニバース、欠損は除く）。
        held (pd.Index): いまの保有銘柄。
        enter (float): 組入の閾値。
        exit (float): 売却の閾値（``enter`` 以下）。
        min_n (int): 最小銘柄数。
        max_n (int | None): 最大銘柄数。

    Returns:
        pd.Index: 選んだ銘柄。

    Examples:
        >>> p = pd.Series({"a": 0.95, "b": 0.75, "c": 0.5, "d": 0.85})
        >>> sorted(select_hysteresis(p, pd.Index(["b"]), 0.8, 0.7, min_n=1))
        ['a', 'b', 'd']
    """
    pct = pct.dropna()
    keep = pct[(pct >= exit) & pct.index.isin(held)].index
    new = pct[(pct >= enter) & ~pct.index.isin(held)].index
    chosen = keep.union(new)
    if len(chosen) < min_n:
        rest = pct.drop(chosen).sort_values(ascending=False)
        chosen = chosen.union(rest.index[: min_n - len(chosen)])
    if max_n is not None and len(chosen) > max_n:
        chosen = pct.reindex(chosen).sort_values(ascending=False).index[:max_n]
    return chosen


def hysteresis_portfolio(
    score: pd.DataFrame,
    enter: float = 0.8,
    exit: float = 0.8,
    min_n: int = config.MIN_HOLDINGS,
    max_n: int | None = None,
    weighting: str = "equal",
    rebalance: str = "full",
    band: float = 0.5,
    cap: float = config.MAX_WEIGHT,
    entry_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """スコア上位を「入りは厳しく出は緩く」で選び、等ウェイト（または順位比例）で組む。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。ユニバース内で順位を付ける。
        enter (float): 組入のパーセンタイル閾値。
        exit (float): 売却のパーセンタイル閾値。
        min_n (int): 最小銘柄数。
        max_n (int | None): 最大銘柄数。
        weighting (str): ``"equal"``（等ウェイト）、``"rank"``（パーセンタイル − exit に比例 + 小さな下駄）、
            ``"sqrt_cap"``（時価総額の平方根に比例）、``"cap"``（時価総額に比例）。新規組入と
            フルリバランスの目標に使う（ドリフトの継続保有は動かさない）。
        rebalance (str): ``"full"``（毎月目標に戻す）、``"drift"``（継続保有はドリフトのまま、新規だけ目標）、
            ``"band"``（目標から ±``band`` 倍を超えた継続保有だけ目標に戻す）。
        band (float): ``"band"`` の許容幅（目標比）。
        cap (float): 1 銘柄の上限。
        entry_mask (pd.DataFrame | None): 月末 × 銘柄の真偽。``False`` の銘柄は新規に組み入れない（保有中なら
            売りの判断は通常どおり）。流動性の足りない銘柄を新規の買いから外すときに使う。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> w = hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="band")  # doctest: +SKIP
    """
    pct_all = cs_pct(score)
    cap_panel = data.monthly("cap") if weighting in ("sqrt_cap", "cap") else None

    def decide(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        if entry_mask is not None:
            ok = (
                entry_mask.loc[s.t].reindex(pct.index)
                if s.t in entry_mask.index
                else None
            )
            ok = (
                ok.fillna(False).astype(bool)
                if ok is not None
                else pd.Series(False, index=pct.index)
            )
            pct = pct[ok | pct.index.isin(s.pre.index)]
        if len(pct) < min_n:
            return fallback_weights(s, min_n)
        chosen = select_hysteresis(pct, s.pre.index, enter, exit, min_n, max_n)
        if weighting == "equal":
            tgt = pd.Series(1.0 / len(chosen), index=chosen)
        elif weighting == "rank":
            base = (pct.reindex(chosen) - exit).clip(lower=0) + 0.02
            tgt = base / base.sum()
        elif weighting in ("sqrt_cap", "cap"):
            mcap = cap_panel.loc[s.t].reindex(chosen)
            mcap = mcap.fillna(mcap.median())
            base = np.sqrt(mcap) if weighting == "sqrt_cap" else mcap
            tgt = base / base.sum()
        else:
            raise ValueError(weighting)
        if rebalance == "full" or s.pre.empty:
            return tgt
        if rebalance == "drift":
            return band_rebalance(tgt, s.pre, np.inf)
        if rebalance == "band":
            return band_rebalance(tgt, s.pre, band)
        raise ValueError(rebalance)

    return run_builder(decide, cap=cap)


def tax_aware_portfolio(
    score: pd.DataFrame,
    enter: float = 0.9,
    exit: float = 0.7,
    exit_loss: float | None = 0.8,
    exit_defer: float | None = 0.5,
    defer_months: int = 3,
    min_n: int = config.MIN_HOLDINGS,
    cap: float = config.MAX_WEIGHT,
) -> pd.DataFrame:
    """含み損益と保有期間で売りの閾値を変えるヒステリシス（新規は等ウェイト、継続保有はドリフト）。

    売りの閾値を保有銘柄ごとに決める（判断は :class:`LotBook` の近似ロットで行う）。

    - 含み損の銘柄: ``exit_loss``（通常より高い）。売っても税がかからず、実現損は他の益と相殺できるので、
      広い保有の幅（税を避けるための幅）は要らない。
    - 含み益が短期で、``defer_months`` か月以内に全ロットが長期（保有 12 か月超）になる銘柄: ``exit_defer``
      （通常より低い）。長期になれば税率が 23.92% → 14.95% に下がるので、少し待つ。
    - その他: ``exit``。

    ``exit_loss`` と ``exit_defer`` が ``None`` なら、``hysteresis_portfolio(score, enter, exit,
    rebalance="drift")`` と同じになる。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。
        enter (float): 組入のパーセンタイル閾値。
        exit (float): 通常の売却閾値。
        exit_loss (float | None): 含み損の銘柄の売却閾値（``None`` で無効）。
        exit_defer (float | None): 長期化が近い短期の含み益銘柄の売却閾値（``None`` で無効）。
        defer_months (int): 長期化までの月数の上限。
        min_n (int): 最小銘柄数。
        cap (float): 1 銘柄の上限。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> w = tax_aware_portfolio(score, exit_loss=0.8, exit_defer=0.5)  # doctest: +SKIP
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
        held = s.pre.index
        thr = pd.Series(exit, index=held, dtype=float)
        if len(held) and (exit_loss is not None or exit_defer is not None):
            now = s.book.gain_profile(s.t).reindex(held)
            if exit_loss is not None:
                thr[now["gain_pct"] < 0] = max(exit, exit_loss)
            if exit_defer is not None:
                later = s.book.gain_profile(s.t, horizon=defer_months).reindex(held)
                near_lt = (
                    (now["st_gain"] > 0)
                    & (later["st_value"] <= 1e-12)
                    & (now["gain_pct"] > 0)
                )
                thr[near_lt.fillna(False)] = min(exit, exit_defer)
        p_held = pct.reindex(held)
        keep = held[(p_held >= thr).to_numpy()]
        new = pct[(pct >= enter) & ~pct.index.isin(held)].index
        chosen = keep.union(new)
        if len(chosen) < min_n:
            rest = pct.drop(chosen, errors="ignore").sort_values(ascending=False)
            chosen = chosen.union(rest.index[: min_n - len(chosen)])
        tgt = pd.Series(1.0 / len(chosen), index=chosen)
        if s.pre.empty:
            return tgt
        return band_rebalance(tgt, s.pre, np.inf)

    return run_builder(decide, cap=cap)


def fallback_weights(
    s: BuildState, min_n: int = config.MIN_HOLDINGS, n_cap: int = 60
) -> pd.Series:
    """スコアが足りない月の代わりのウェイト（前月の保有を続ける。無ければ時価総額上位の等ウェイト）。

    Args:
        s (BuildState): 当月の状態。
        min_n (int): 最小銘柄数。
        n_cap (int): 時価総額上位から取る銘柄数。

    Returns:
        pd.Series: 銘柄 → ウェイト。

    Examples:
        >>> fallback_weights(state)  # doctest: +SKIP
    """
    keep = s.pre[s.pre.index.isin(s.members)]
    if len(keep) >= min_n:
        return keep
    cap = (
        data.monthly("cap")
        .loc[s.t]
        .reindex(s.members)
        .dropna()
        .sort_values(ascending=False)
    )
    top = cap.index[: max(n_cap, min_n)]
    return pd.Series(1.0 / len(top), index=top)


def band_rebalance(
    target: pd.Series, pre: pd.Series, band: float, min_scale: float = 0.25
) -> pd.Series:
    """目標から ±``band`` 倍以内の継続保有は売買せず、残りで目標に近づける。

    継続保有のうちドリフト後のウェイトが目標の ``[1−band, 1+band]`` 倍に入る銘柄を「固定」とし、
    それ以外（新規・バンド外・売却で空いた分）を目標に比例して ``1 − Σ固定`` に配る。配った倍率が
    ``[max(1−band, min_scale), 1+band]`` から外れたら、目標から最も離れた固定銘柄を外してやり直す。

    Args:
        target (pd.Series): 選んだ銘柄 → 目標ウェイト（合計 1）。
        pre (pd.Series): 保有銘柄 → ドリフト後のウェイト。
        band (float): 許容幅（目標比）。``np.inf`` なら継続保有はすべて固定（ドリフト）。
        min_scale (float): 固定以外に配る倍率の下限（新規の買いが小さくなりすぎないように）。

    Returns:
        pd.Series: 銘柄 → ウェイト（合計 1）。

    Examples:
        >>> tgt = pd.Series({"a": 0.5, "b": 0.5})
        >>> band_rebalance(tgt, pd.Series({"a": 0.55, "b": 0.45}), 0.2).round(2).tolist()
        [0.55, 0.45]
        >>> band_rebalance(tgt, pd.Series({"a": 0.9, "b": 0.1}), 0.2).round(2).tolist()
        [0.5, 0.5]
    """
    cont = target.index.intersection(pre.index)
    d = pre.reindex(cont)
    dev = (d / target.reindex(cont) - 1.0).abs()
    fixed = dev[dev <= band].sort_values().index
    lo, hi = max(1.0 - band, min_scale), 1.0 + band
    while True:
        flex = target.index.difference(fixed)
        rest = 1.0 - float(d.reindex(fixed).sum())
        if len(flex) == 0:
            if abs(rest) < 1e-9 or len(fixed) == 0:
                break
        else:
            scale = rest / float(target[flex].sum())
            if lo <= scale <= hi or len(fixed) == 0:
                break
        fixed = fixed[:-1]
    flex = target.index.difference(fixed)
    parts = [d.reindex(fixed)]
    if len(flex):
        rest = 1.0 - float(d.reindex(fixed).sum())
        parts.append(target[flex] * (rest / float(target[flex].sum())))
    w = pd.concat(parts)
    return w.reindex(target.index)
