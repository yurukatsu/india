"""スコアから最上位分位（Q5）のロングオンリー・ポートフォリオを逐次に組み、税控除後で評価する小道具。

``comp_ew`` のスコアは変えずに「組み方」だけを変えたときの税控除後の Q5 超過を調べるために使う
（案 A-1「入るときは厳しく、出るときは緩く」、A-2「税ロットを意識した売り」、A-3「順位比例ウェイト」）。

- :func:`build_weights` はスコアのパネルから、月ごとの組入（組入閾値 ``enter`` と売却閾値 ``exit``、
  サイズ区分別の組入閾値、保有数の固定、税を意識した売りの先送り・損出し）とウェイト
  （等ウェイト／順位比例、毎月リセット／ドリフト／バンド付きドリフト）を逐次に計算する。
- :func:`evaluate` はウェイトから、``alphaeval.compute_alpha_report`` と同じ規約で
  対ベンチマーク超過（税控除前）・税控除後の超過・コストと税の負担・回転率・短期の実現益を返す。
- :func:`summary` は評価の系列を年率に直し、IS / OOS・サブ期間・基準との差の Newey–West t 値を付ける。
- :func:`summary_frame` は複数の設定の :func:`summary` を 1 つの表にまとめる。

再現性: ``weighting="equal"``・``rebalance="full"``・``tax_aware=None`` のとき、
``enter = exit = 0.8`` は ``compute_alpha_report(..., n_quantiles=5, buffer=0)`` の等ウェイト Q5 と、
``enter = 0.8, exit = 0.8 - 0.1`` は ``buffer=0.1`` と同じ組入・同じ数字になる
（``alphaeval`` は ``exit`` を ``0.8 - 0.1 = 0.7000000000000001`` で計算するので、パーセンタイルがちょうど 0.7 の
銘柄まで一致させたいときは ``exit=0.8 - 0.1`` と書く）。

日付の規約は ``alphaeval`` と同じ: ウェイトはスコア月 ``t`` の月末に組み、月 ``t+1`` のリターンを得る。
:func:`evaluate` の系列は税シミュレーションの行（日付 ``t`` = 区間 ``(t-1, t]`` のリターンと、``t`` のリバランスの
コスト・税）に日付が付く。:func:`summary` は全系列を 1 か月前の月末（スコア月）に付け替えて期間を区切る。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from q5_construction import build_weights, evaluate, summary
        w, diag = build_weights(comp, univ, enter=0.9, exit=0.6)
        res = evaluate(w, univ, bm, returns, schedule, 0.0015, 0.0025, burn_in=12)
        base_w, _ = build_weights(comp, univ)
        base = evaluate(base_w, univ, bm, returns, schedule, 0.0015, 0.0025, burn_in=12)
        summary(res, base)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from alphaeval.dates import add_months, ensure_datetime_index
from alphaeval.event import newey_west_t
from alphaeval.quantile import (
    cap_weights,
    portfolio_returns,
    rank_percentile,
    turnover,
)
from alphaeval.tax.ledger import (
    TaxSimulationResult,
    price_index_from_returns,
    simulate_after_tax,
)
from alphaeval.tax.schedule import TaxSchedule

#: ウェイトの付け方
WEIGHTINGS = ("equal", "rank")
#: リバランスの仕方
REBALANCES = ("full", "drift", "drift_band")
#: IS の最終月（スコア月）
IS_END = "2017-12-31"
#: Newey–West のラグ（ハウスルール）
NW_LAGS = 6
#: サブ期間（スコア月、両端を含む）
SUB_PERIODS: dict[str, tuple[str, str | None]] = {
    "2009-13": ("2009-01-01", "2013-12-31"),
    "2014-17": ("2014-01-01", "2017-12-31"),
    "2018-22": ("2018-01-01", "2022-12-31"),
    "2023-": ("2023-01-01", None),
}


@dataclass(frozen=True)
class TaxAwareRule:
    """税を意識した売りのルール（:func:`build_weights` の ``tax_aware``）。

    保有の開始日（いまの保有期間の最初の月末）と、そこからの累積リターン（取得単価の代わり）で判定する。

    Attributes:
        defer_ltcg (bool): 長期まで売りを待つか。売る予定の銘柄（``p < exit``、または保有数固定で外れる）が、
            含み益があり、保有 ``defer_from_months`` か月以上で、いま売ると短期になり、``p >= defer_floor`` なら、
            その月は売らずに持ち続ける（翌月に改めて判定する。売っても長期になる月が来れば通常どおり売る）。
        defer_from_months (int): 先送りを始める保有月数（例 9 なら 9〜12 か月目の含み益だけを待つ）。
        defer_floor (float): 先送りを許すパーセンタイルの下限（これを下回ればすぐ売る）。
        harvest (bool): 短期の含み損を先に実現するか。保有中で ``exit <= p < harvest_below``、含み損があり、
            いま売ると短期になる銘柄を売る。
        harvest_below (float): 損出しの対象にするパーセンタイルの上限。
        ltcg_months (int): 長期の判定月数。税シミュレーションと同じく
            ``売却日 > 開始日 + ltcg_months か月`` で長期とする（月末どうしだと 13 か月目から長期）。

    Examples:
        >>> TaxAwareRule.from_mapping({"defer_from_months": 9, "harvest": True}).harvest_below
        0.9
    """

    defer_ltcg: bool = True
    defer_from_months: int = 9
    defer_floor: float = 0.5
    harvest: bool = False
    harvest_below: float = 0.9
    ltcg_months: int = 12

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, object] | TaxAwareRule) -> TaxAwareRule:
        """辞書（またはそのまま :class:`TaxAwareRule`）からルールを作る。

        Args:
            cfg (Mapping[str, object] | TaxAwareRule): キーは属性名。省略したキーは既定値。

        Returns:
            TaxAwareRule: ルール。

        Raises:
            ValueError: 未知のキーがあるとき。

        Examples:
            >>> TaxAwareRule.from_mapping({}).defer_ltcg
            True
        """
        if isinstance(cfg, TaxAwareRule):
            return cfg
        known = {f.name for f in fields(cls)}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"tax_aware に未知のキーがあります: {sorted(unknown)}")
        return cls(**cfg)  # type: ignore[arg-type]


def _target_weights(
    member: np.ndarray,
    p: np.ndarray,
    exit_: float,
    weighting: str,
    weight_power: float,
    rank_eps: float,
    max_weight: float | None,
) -> np.ndarray:
    """組入とパーセンタイルから目標ウェイト（合計 1、非組入は 0）を作る。

    Args:
        member (np.ndarray): 銘柄の bool。
        p (np.ndarray): パーセンタイル。
        exit_ (float): 売却閾値（順位比例の基点）。
        weighting (str): ``"equal"`` または ``"rank"``。
        weight_power (float): 順位比例の指数。
        rank_eps (float): 順位比例の下駄。
        max_weight (float | None): 1 銘柄の上限（順位比例のみ）。

    Returns:
        np.ndarray: 目標ウェイト。
    """
    out = np.zeros(member.shape[0])
    n = int(member.sum())
    if n == 0:
        return out
    if weighting == "equal":
        out[member] = 1.0 / n
        return out
    base = (np.maximum(p[member] - exit_, 0.0) + rank_eps) ** weight_power
    w = base / base.sum()
    if max_weight is not None:
        w = cap_weights(pd.Series(w), max_weight).to_numpy(dtype=float)
    out[member] = w
    return out


def build_weights(
    score: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    enter: float = 0.8,
    exit: float = 0.8,
    size: pd.DataFrame | None = None,
    enter_by_size: Mapping[int, float] | None = None,
    target_count: int | None = None,
    weighting: str = "equal",
    weight_power: float = 1.0,
    rank_eps: float = 0.02,
    max_weight: float | None = None,
    rebalance: str = "full",
    drift_band: float = 0.5,
    tax_aware: Mapping[str, object] | TaxAwareRule | None = None,
    returns: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """スコアからロングオンリーの最上位ポートフォリオのウェイトを逐次に計算する。

    各月 ``t`` で :math:`p` = ``rank_percentile(score, universe)``（ユニバース内の中央順位パーセンタイル、
    ``alphaeval`` と同じ）とし、次の順に組入を決める。

    1. **強制売却**: 前月の保有のうち ``p`` が NaN（ユニバース外・スコア欠損）の銘柄は売る。
    2. **維持と組入**: 前月の保有で ``p >= exit`` なら維持、保有していない銘柄は ``p >= enter`` で組入
       （``enter_by_size`` があればサイズ区分ごとの ``enter``）。
    3. **損出し**（``tax_aware.harvest``）: 維持する銘柄のうち、含み損・いま売ると短期・``p < harvest_below`` を売る。
       インドには米国のウォッシュセール規則に当たる規定が無い前提（一般的な租税回避否認規定のリスクは別）。
       ただしウェイトは月末にしか持てないので、同じ日の買い戻しは表せない。損出しした銘柄は、
       その月は保有数固定の補充にも使わず、翌月以降に通常の規則（``p >= enter``）で再び入りうる。
    4. **保有数の固定**（``target_count``）: 銘柄数が多ければ ``p`` の低い順に外し、少なければ
       ``p >= exit`` の未保有銘柄から ``p`` の高い順に補う（それでも足りなければ不足のまま）。
    5. **長期まで待つ**（``tax_aware.defer_ltcg``）: 2・4 で外れた前月の保有（強制売却・損出しを除く）のうち、
       含み益・保有 ``defer_from_months`` か月以上・いま売ると短期・``p >= defer_floor`` の銘柄は持ち続ける
       （保有数固定のときはその分だけ銘柄数が増える）。売っても長期になる月には先送りしない。

    税の判定に使う「保有開始日」は、いまの保有期間が始まった月末（組入の月）、取得単価は
    その日の価格指数（``returns`` の欠損を 0 とした累積、税シミュレーションと同じ）で近似する。
    実際の FIFO ロットは毎月のリバランスの買い増しで複数になるので、これは最古のロットの近似である
    （``rebalance="full"`` では毎月の小さな買い増しロットが新しい短期ロットになる）。

    ウェイト:

    - ``weighting="equal"``: 組入銘柄に等ウェイト。
    - ``weighting="rank"``: :math:`w_i \\propto (\\max(p_i - \\mathrm{exit}, 0) + \\varepsilon)^{\\gamma}`
      （:math:`\\varepsilon` = ``rank_eps``、:math:`\\gamma` = ``weight_power``）。``p`` について単調増加で、
      ``exit`` 付近（維持帯の下端や先送り中の銘柄）は :math:`\\varepsilon^{\\gamma}` に比例する小さなウェイトになる。
      ``max_weight`` があれば ``alphaeval.quantile.cap_weights`` で上限を課す（``max_weight < 1/N`` の月は
      ``cap_weights`` の規約どおり 1/N、つまり等ウェイトまで緩む）。

    リバランス:

    - ``"full"``: 毎月、目標ウェイトに戻す（ハウスの規約）。
    - ``"drift"``: 続けて持つ銘柄はリターンでドリフトさせたウェイト
      :math:`w_{t-1}(1+r_i)/(1+r_p)` のまま、売る銘柄は全部売り、新規の銘柄は目標ウェイト（等ウェイトなら
      :math:`1/N_t`）で買う。合計を 1 にするため、続けて持つ銘柄をまとめて同じ比率
      :math:`(1 - \\sum_{新規} w)/\\sum_{継続} w^{drift}` で縮小（または拡大）する。つまり新規の買いの資金は
      売却代金で足りなければ継続銘柄から比例で、余れば継続銘柄へ比例で配る。継続銘柄どうしの相対ウェイトは
      変わらず、入替の無い月は一切売買しない。
    - ``"drift_band"``: ドリフトさせるが、継続銘柄のうちドリフト後のウェイトが目標から
      ``drift_band × 目標`` を超えて離れた銘柄だけ目標に戻す。残りの継続銘柄が合計を 1 にする調整を
      比例で受け持つ（調整で帯の外に出ても、その月はそのままにする）。

    ドリフト系の ``max_weight`` は目標ウェイトにだけ効く（ドリフトで上限を超えうる）。

    Args:
        score (pd.DataFrame): 日付 × 銘柄のスコア（高いほど良い）。
        universe (pd.DataFrame): ユニバース（非構成銘柄は NaN）。
        enter (float): 組入閾値 :math:`\\theta_{in}`（パーセンタイル）。
        exit (float): 売却閾値 :math:`\\theta_{out}`（``exit <= enter``）。
        size (pd.DataFrame | None): サイズ区分（1 = 大型、2 = 中型、3 = 小型）。``enter_by_size`` で必須。
        enter_by_size (Mapping[int, float] | None): サイズ区分 → 組入閾値。区分の無い銘柄は ``enter``。
        target_count (int | None): 保有数を固定するときの銘柄数。
        weighting (str): ``"equal"`` または ``"rank"``。
        weight_power (float): 順位比例の指数 :math:`\\gamma`（0 なら等ウェイト）。
        rank_eps (float): 順位比例の下駄 :math:`\\varepsilon`。
        max_weight (float | None): 1 銘柄の上限（順位比例のみ）。
        rebalance (str): ``"full"`` / ``"drift"`` / ``"drift_band"``。
        drift_band (float): ``"drift_band"`` の許容幅（目標ウェイトに対する比率）。
        tax_aware (Mapping[str, object] | TaxAwareRule | None): 税を意識した売りのルール
            （キーは :class:`TaxAwareRule` の属性）。``None`` なら使わない。
        returns (pd.DataFrame | None): 日付 × 銘柄のリターン。ドリフト系と ``tax_aware`` で必須
            （評価と同じ ``drtn`` を渡す）。

    Returns:
        tuple[pd.DataFrame, dict[str, pd.DataFrame]]: ウェイト（日付 × 銘柄、非保有は NaN、各行の合計は 1、
        保有の無い月は全て NaN）と診断。診断のキー:

        - ``"member"``: 組入の bool、``"percentile"``: パーセンタイル、
        - ``"deferred"`` / ``"harvested"``: 先送り・損出しした銘柄の bool、
        - ``"holding_months"``: 保有中の銘柄の保有月数（組入の月が 0）、
        - ``"counts"``: 月 × ``n_holdings`` / ``n_entries`` / ``n_exits`` / ``n_forced`` / ``n_deferred`` /
          ``n_harvested`` / ``n_trimmed`` / ``n_filled``。

    Raises:
        ValueError: 引数の組み合わせが不正なとき（``enter < exit``、必須のパネルが無い、未知の方式など）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> s = pd.DataFrame({c: [float(v)] * 2 for c, v in zip("ABCDEFGHIJ", range(10, 0, -1))}, index=idx)
        >>> u = s * 0 + 1
        >>> w, d = build_weights(s, u)
        >>> w.iloc[1].dropna().to_dict()
        {'A': 0.5, 'B': 0.5}
        >>> s.loc[idx[1], "B"] = 7.5  # B は 3 位（p = 0.75）に落ち、C（p = 0.85）が入る
        >>> build_weights(s, u)[0].iloc[1].dropna().index.tolist()
        ['A', 'C']
        >>> build_weights(s, u, exit=0.7)[0].iloc[1].dropna().index.tolist()  # B は維持帯で持ち続ける
        ['A', 'B', 'C']
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting は {WEIGHTINGS} のいずれかを指定してください")
    if rebalance not in REBALANCES:
        raise ValueError(f"rebalance は {REBALANCES} のいずれかを指定してください")
    if target_count is not None and target_count <= 0:
        raise ValueError("target_count は正の整数で指定してください")
    rule = None if tax_aware is None else TaxAwareRule.from_mapping(tax_aware)

    score = ensure_datetime_index(score)
    dates, codes = score.index, score.columns
    u = ensure_datetime_index(universe).reindex(index=dates, columns=codes)
    pct_df = rank_percentile(score, u)
    pct = pct_df.to_numpy(dtype=float)
    n_t, n_i = pct.shape

    enter_arr = np.full((n_t, n_i), float(enter))
    if enter_by_size:
        if size is None:
            raise ValueError("enter_by_size には size が必要です")
        sz = ensure_datetime_index(size).reindex(index=dates, columns=codes)
        sz_arr = sz.to_numpy(dtype=float)
        for cls, th in enter_by_size.items():
            enter_arr[sz_arr == float(cls)] = float(th)
    if (enter_arr < exit).any():
        raise ValueError("組入閾値（enter / enter_by_size）は exit 以上にしてください")

    needs_price = rebalance != "full" or rule is not None
    if needs_price and returns is None:
        raise ValueError("ドリフト系のリバランスと tax_aware には returns が必要です")
    price = (
        price_index_from_returns(returns, dates, codes).to_numpy(dtype=float)
        if needs_price
        else np.ones((n_t, n_i))
    )
    # 開始月 e に買った銘柄を「売っても長期」になる最初の月の位置
    ltcg = rule.ltcg_months if rule is not None else 12
    long_from = dates.searchsorted(
        pd.DatetimeIndex([add_months(d, ltcg) for d in dates]), side="right"
    )

    held = np.zeros(n_i, dtype=bool)
    entry = np.full(n_i, -1, dtype=int)
    w_prev = np.zeros(n_i)
    member_out = np.zeros((n_t, n_i), dtype=bool)
    deferred_out = np.zeros((n_t, n_i), dtype=bool)
    harvested_out = np.zeros((n_t, n_i), dtype=bool)
    hold_months = np.full((n_t, n_i), np.nan)
    w_out = np.zeros((n_t, n_i))
    counts: dict[str, list[int]] = {
        k: []
        for k in (
            "n_holdings",
            "n_entries",
            "n_exits",
            "n_forced",
            "n_deferred",
            "n_harvested",
            "n_trimmed",
            "n_filled",
        )
    }
    idx_all = np.arange(n_i)
    for t in range(n_t):
        p = pct[t]
        valid = ~np.isnan(p)
        p_safe = np.where(valid, p, -np.inf)
        ge_exit = p_safe >= exit
        forced = held & ~valid
        keep = held & ge_exit
        entrants = ~held & (p_safe >= enter_arr[t])

        # 税の判定（保有中の銘柄のみ意味を持つ）
        e_safe = np.where(entry >= 0, entry, 0)
        months = t - e_safe
        long_now = held & (t >= long_from[e_safe])
        short_now = held & ~long_now
        ratio = price[t] / np.where(
            price[e_safe, idx_all] > 0, price[e_safe, idx_all], 1.0
        )

        harvested = np.zeros(n_i, dtype=bool)
        if rule is not None and rule.harvest:
            harvested = keep & short_now & (ratio < 1.0) & (p_safe < rule.harvest_below)
            keep = keep & ~harvested
        member = keep | entrants

        n_trim = n_fill = 0
        if target_count is not None:
            n_now = int(member.sum())
            if n_now > target_count:
                cand = np.flatnonzero(member)
                order = cand[np.argsort(p_safe[cand], kind="stable")]
                n_trim = n_now - target_count
                member[order[:n_trim]] = False
            elif n_now < target_count:
                cand = np.flatnonzero(valid & ge_exit & ~member & ~harvested)
                order = cand[np.argsort(-p_safe[cand], kind="stable")]
                add = order[: target_count - n_now]
                n_fill = len(add)
                member[add] = True

        deferred = np.zeros(n_i, dtype=bool)
        if rule is not None and rule.defer_ltcg:
            dropped = held & valid & ~member & ~harvested
            deferred = (
                dropped
                & short_now
                & (ratio > 1.0)
                & (months >= rule.defer_from_months)
                & (p_safe >= rule.defer_floor)
            )
            member = member | deferred

        # ウェイト
        target = _target_weights(
            member, p_safe, exit, weighting, weight_power, rank_eps, max_weight
        )
        if rebalance == "full" or t == 0 or w_prev.sum() <= 0:
            w = target
        else:
            grown = w_prev * price[t] / np.where(price[t - 1] > 0, price[t - 1], 1.0)
            tot = grown.sum()
            drifted = grown / tot if tot > 0 else np.zeros(n_i)
            cont = member & held
            fixed = member & ~held
            if rebalance == "drift_band":
                fixed = fixed | (
                    cont & (np.abs(drifted - target) > drift_band * target)
                )
            free = cont & ~fixed
            w = np.where(fixed, target, 0.0)
            room = 1.0 - w.sum()
            s_free = drifted[free].sum()
            if free.any() and s_free > 0:
                w[free] = drifted[free] * (room / s_free)
            else:
                w = target

        new = member & ~held
        entry = np.where(new, t, np.where(member, entry, -1))
        hold_months[t, member] = t - entry[member]
        counts["n_holdings"].append(int(member.sum()))
        counts["n_entries"].append(int(new.sum()))
        counts["n_exits"].append(int((held & ~member).sum()))
        counts["n_forced"].append(int(forced.sum()))
        counts["n_deferred"].append(int(deferred.sum()))
        counts["n_harvested"].append(int(harvested.sum()))
        counts["n_trimmed"].append(n_trim)
        counts["n_filled"].append(n_fill)
        member_out[t] = member
        deferred_out[t] = deferred
        harvested_out[t] = harvested
        w_out[t] = w
        held = member
        w_prev = w

    member_df = pd.DataFrame(member_out, index=dates, columns=codes)
    weights = pd.DataFrame(w_out, index=dates, columns=codes).where(member_df)
    diag = {
        "member": member_df,
        "percentile": pct_df,
        "deferred": pd.DataFrame(deferred_out, index=dates, columns=codes),
        "harvested": pd.DataFrame(harvested_out, index=dates, columns=codes),
        "holding_months": pd.DataFrame(hold_months, index=dates, columns=codes),
        "counts": pd.DataFrame(counts, index=dates),
    }
    return weights, diag


def evaluate(
    weights: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark: pd.DataFrame,
    returns: Mapping[str, pd.DataFrame],
    schedule: TaxSchedule | None,
    cost_buy: float = 0.0,
    cost_sell: float = 0.0,
    burn_in: int = 12,
    tax_kind: str | None = None,
) -> dict[str, object]:
    """ウェイトから税控除前後の超過・負担・回転率を ``compute_alpha_report`` と同じ規約で計算する。

    - ``ret_{kind}`` = ``portfolio_returns(weights, r)``、``bm_{kind}`` = ``portfolio_returns(benchmark, r)``、
      ``excess_{kind}`` = その差（リターン月、バーンイン後）。``ew_excess`` は ``tax_kind`` の ``excess``。
    - 税: ``simulate_after_tax(weights, returns[tax_kind], schedule, cost_buy, cost_sell)``。
      ``after_tax_excess`` = ``ew_excess − (r_gross − r_net)``、``cost_drag`` = ``r_gross − r_net_tc``、
      ``tax_drag`` = ``r_net_tc − r_net``（どちらも税シミュレーションの行の日付、超過系列の日付に合わせて
      欠損は 0）。
    - ``turnover`` = ``alphaeval.quantile.turnover(weights, returns[tax_kind])``（リバランス月）。
    - ``gain_short`` / ``gain_long``: 月ごとの実現損益（短期 / 長期、ポートフォリオ価値の単位）。
      短期比率は :func:`summary` で正の月の合計から計算する（``summary_table`` と同じ）。
    - ``n_holdings``: その日付（リターン月）のリターンを得た保有銘柄数（前のウェイト日に組んだ銘柄数）。

    Args:
        weights (pd.DataFrame): :func:`build_weights` のウェイト。
        universe (pd.DataFrame): ユニバース（保有がユニバース内であることの確認に使う）。
        benchmark (pd.DataFrame): ベンチマークウェイト。
        returns (Mapping[str, pd.DataFrame]): リターン種別 → 日付 × 銘柄のリターン
            （例 ``{"drtn": ..., "srtn": ...}``）。
        schedule (TaxSchedule | None): 税率スケジュール。``None`` なら税控除後 = 税控除前。
        cost_buy (float): 買付コスト率。
        cost_sell (float): 売却コスト率。
        burn_in (int): 先頭から除外する月数（``compute_alpha_report`` と同じ）。
        tax_kind (str | None): 税シミュレーションに使う種別（既定は ``returns`` の最初のキー）。

    Returns:
        dict[str, object]: 上記の月次系列（``pd.Series``）と ``"tax"``（``TaxSimulationResult`` または ``None``）、
        ``"tax_kind"``（str）。

    Raises:
        ValueError: ユニバース外の銘柄にウェイトがあるとき。

    Examples:
        >>> res = evaluate(w, univ, bm, {"drtn": rtn}, india_tax_schedule("trust"), 0.0015, 0.0025)  # doctest: +SKIP
        >>> res["after_tax_excess"].mean() * 1200  # doctest: +SKIP
    """
    kinds = list(returns)
    tax_kind = tax_kind or kinds[0]
    w = ensure_datetime_index(weights)
    u = ensure_datetime_index(universe).reindex(index=w.index, columns=w.columns)
    if (w.fillna(0.0).ne(0.0) & u.isna()).to_numpy().any():
        raise ValueError("ユニバース外の銘柄にウェイトがあります")
    out: dict[str, object] = {"tax_kind": tax_kind}
    ret_tax = pd.Series(dtype=float)
    for kind in kinds:
        r = returns[kind]
        ret = portfolio_returns(w, r)
        if kind == tax_kind:
            ret_tax = ret
        bm_ret = portfolio_returns(benchmark, r).reindex(ret.index)
        out[f"ret_{kind}"] = ret.iloc[burn_in:]
        out[f"bm_{kind}"] = bm_ret.iloc[burn_in:]
        out[f"excess_{kind}"] = (ret - bm_ret).iloc[burn_in:]
    gross: pd.Series = out[f"excess_{tax_kind}"]  # type: ignore[assignment]
    out["ew_excess"] = gross
    tax: TaxSimulationResult | None = None
    zero = pd.Series(0.0, index=gross.index)
    if schedule is not None:
        tax = simulate_after_tax(
            w, returns[tax_kind], schedule, cost_buy=cost_buy, cost_sell=cost_sell
        )
        m = tax.monthly.iloc[1:]
        drag = (m["r_gross"] - m["r_net"]).reindex(gross.index).fillna(0.0)
        out["after_tax_excess"] = gross - drag
        out["cost_drag"] = (
            (m["r_gross"] - m["r_net_tc"]).reindex(gross.index).fillna(0.0)
        )
        out["tax_drag"] = (m["r_net_tc"] - m["r_net"]).reindex(gross.index).fillna(0.0)
        out["gain_short"] = m["gain_short"].reindex(gross.index).fillna(0.0)
        out["gain_long"] = m["gain_long"].reindex(gross.index).fillna(0.0)
    else:
        out["after_tax_excess"] = gross.copy()
        for k in ("cost_drag", "tax_drag", "gain_short", "gain_long"):
            out[k] = zero.copy()
    out["turnover"] = turnover(w, returns[tax_kind]).iloc[burn_in:]
    # リターン月 t_k の保有数 = 前のウェイト日 t_{k-1} に組んだ銘柄数（portfolio_returns と同じ対応）
    n_formed = w.fillna(0.0).gt(0.0).sum(axis=1).astype(float).to_numpy()
    out["n_holdings"] = pd.Series(
        n_formed[: len(ret_tax)], index=ret_tax.index, dtype=float
    ).reindex(gross.index)
    out["tax"] = tax
    return out


def _by_score_month(s: pd.Series) -> pd.Series:
    """日付を 1 か月前の月末（スコア月）に付け替える。

    Args:
        s (pd.Series): 月末の日付を持つ系列。

    Returns:
        pd.Series: 日付を付け替えた系列。
    """
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index) - pd.offsets.MonthEnd(1)
    return out


def _window(s: pd.Series, start: str | None, end: str | None) -> pd.Series:
    """スコア月の系列を ``[start, end]`` で切り出す。"""
    x = s
    if start is not None:
        x = x.loc[pd.Timestamp(start) :]
    if end is not None:
        x = x.loc[: pd.Timestamp(end)]
    return x


def _period_stats(res: Mapping[str, pd.Series]) -> dict[str, float]:
    """1 つの期間（スコア月で切り出し済み）の指標。単位は %/年・回/年・銘柄数。"""
    at = res["after_tax_excess"].dropna()
    ex = res["ew_excess"].dropna()
    cum = at.cumsum() * 100
    dd = cum - np.maximum.accumulate(np.r_[0.0, cum.to_numpy()])[1:]
    gs, gl = res["gain_short"].clip(lower=0).sum(), res["gain_long"].clip(lower=0).sum()
    te = float(ex.std() * np.sqrt(12) * 100)
    te_at = float(at.std() * np.sqrt(12) * 100)
    at_ann = float(at.mean() * 1200)
    return {
        "pretax_excess": float(ex.mean() * 1200),
        "after_tax_excess": at_ann,
        "drag": float((ex.mean() - at.mean()) * 1200),
        "cost_drag": float(res["cost_drag"].mean() * 1200),
        "tax_drag": float(res["tax_drag"].mean() * 1200),
        "turnover": float(res["turnover"].mean() * 12),
        "n_holdings": float(res["n_holdings"].mean()),
        "short_ratio": float(gs / (gs + gl)) if gs + gl > 0 else np.nan,
        "te": te,
        "te_after_tax": te_at,
        "ir_after_tax": at_ann / te_at if te_at > 0 else np.nan,
        "maxdd_after_tax": float(dd.min()) if len(dd) else np.nan,
        "worst12m_after_tax": float(at.rolling(12).sum().min() * 100),
        "n_months": float(len(at)),
    }


SERIES_KEYS = (
    "ew_excess",
    "after_tax_excess",
    "cost_drag",
    "tax_drag",
    "turnover",
    "n_holdings",
    "gain_short",
    "gain_long",
)


def summary(
    series: Mapping[str, object],
    baseline_series: Mapping[str, object] | None = None,
    is_end: str = IS_END,
    eval_start: str | None = None,
) -> dict[str, float]:
    """:func:`evaluate` の系列を年率に直し、IS / OOS・サブ期間・基準との差の NW t 値を付ける。

    全系列を 1 か月前の月末（スコア月）に付け替えてから区切る。IS はスコア月 ``<= is_end``、
    OOS はその翌月以降。単位は超過・負担が %/年、TE が %/年、最大ドローダウンと最悪 12 か月が %
    （税控除後超過の累和）、回転率が回/年。

    Args:
        series (Mapping[str, object]): :func:`evaluate` の戻り値。
        baseline_series (Mapping[str, object] | None): 基準の :func:`evaluate` の戻り値。
            指定時は税控除後・税控除前の超過の月次差（スコア月）の平均と NW t 値（ラグ 6）を付ける。
        is_end (str): IS の最終月（スコア月）。
        eval_start (str | None): 評価開始（スコア月）。``None`` なら系列の最初から。

    Returns:
        dict[str, float]: キーは ``{指標}``（全期間）・``{指標}_IS``・``{指標}_OOS``、サブ期間の
        ``after_tax_excess_{2009-13 など}`` / ``pretax_excess_{...}``、基準との差の
        ``d_after_tax`` / ``d_after_tax_t`` / ``d_after_tax_IS`` / ``d_after_tax_IS_t`` /
        ``d_after_tax_OOS`` / ``d_after_tax_OOS_t`` と同じ形の ``d_pretax*``。指標は
        ``pretax_excess`` / ``after_tax_excess`` / ``drag`` / ``cost_drag`` / ``tax_drag`` / ``turnover`` /
        ``n_holdings`` / ``short_ratio`` / ``te`` / ``te_after_tax`` / ``ir_after_tax`` /
        ``maxdd_after_tax`` / ``worst12m_after_tax`` / ``n_months``。

    Examples:
        >>> summary(res, base)["d_after_tax_OOS"]  # doctest: +SKIP
    """
    sm = {k: _by_score_month(series[k]) for k in SERIES_KEYS}  # type: ignore[arg-type]
    if eval_start is not None:
        sm = {k: _window(v, eval_start, None) for k, v in sm.items()}
    oos_start = (pd.Timestamp(is_end) + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
    windows = {"": (None, None), "_IS": (None, is_end), "_OOS": (oos_start, None)}
    out: dict[str, float] = {}
    for suffix, (a, b) in windows.items():
        st = _period_stats({k: _window(v, a, b) for k, v in sm.items()})
        out.update({f"{k}{suffix}": v for k, v in st.items()})
    for name, (a, b) in SUB_PERIODS.items():
        out[f"after_tax_excess_{name}"] = float(
            _window(sm["after_tax_excess"], a, b).mean() * 1200
        )
        out[f"pretax_excess_{name}"] = float(
            _window(sm["ew_excess"], a, b).mean() * 1200
        )
    if baseline_series is not None:
        for key, lab in (
            ("after_tax_excess", "d_after_tax"),
            ("ew_excess", "d_pretax"),
        ):
            base = _by_score_month(baseline_series[key])  # type: ignore[arg-type]
            d = (sm[key] - base.reindex(sm[key].index)).dropna() * 100
            for suffix, (a, b) in windows.items():
                x = _window(d, a, b)
                out[f"{lab}{suffix}"] = float(x.mean() * 12)
                out[f"{lab}{suffix}_t"] = newey_west_t(x, NW_LAGS)
    return out


def summary_frame(
    results: Mapping[str, Mapping[str, object]],
    baselines: Mapping[str, Mapping[str, object]] | None = None,
    is_end: str = IS_END,
    eval_start: str | None = None,
) -> pd.DataFrame:
    """複数の設定の :func:`summary` を 1 つの表にまとめる。

    Args:
        results (Mapping[str, Mapping[str, object]]): 設定名 → :func:`evaluate` の戻り値。
        baselines (Mapping[str, Mapping[str, object]] | None): 基準名 → :func:`evaluate` の戻り値。
            基準ごとに差の列の頭に ``{基準名}:`` を付ける（例 ``b0:d_after_tax_OOS``）。
        is_end (str): IS の最終月（スコア月）。
        eval_start (str | None): 評価開始（スコア月）。

    Returns:
        pd.DataFrame: 行 = 設定、列 = 指標。

    Examples:
        >>> summary_frame({"enter0.9_exit0.6": res}, {"b0": base0, "b0.1": base1})  # doctest: +SKIP
    """
    rows: dict[str, dict[str, float]] = {}
    for name, res in results.items():
        row = summary(res, None, is_end, eval_start)
        for bname, base in (baselines or {}).items():
            full = summary(res, base, is_end, eval_start)
            row.update(
                {f"{bname}:{k}": v for k, v in full.items() if k.startswith("d_")}
            )
        rows[name] = row
    return pd.DataFrame(rows).T
