"""拡張した FIFO 税台帳: 税の履歴の切り捨て（評価用）と、損出し（売って同日に買い戻す、トライ用）。

``alphaeval.tax.ledger.simulate_after_tax`` を写して、2 つの手順を足した。どちらも使わない設定では、
元の関数と完全に同じ結果を返す（``tests/test_round4.py`` で確かめる）。

1. **税の履歴の切り捨て**（``reset_at``）: 評価の初めに、それまでの税の履歴を捨てる。
   - ウェイトは ``BUILD_START``（2008-01）から作り、最初の 12 か月を税台帳の助走にしている。ところが 2008 年の
     暴落で、助走の間に初期資産の 6 割ほどの短期の損が実現し、その繰越が 2009〜2014 年 3 月の益をすべて
     消していた（開発期間の 4 割の月で税が 0）。これは助走の副作用で、これから始めるファンドには無い。
   - ``reset_at`` 以降で最初のリバランス日の売買の前に、(a) 全ロットの取得単価をその日の価格に付け替え
     （取得日は残すので、長期・短期の判定は続く）、(b) 繰越損失を捨て、(c) 年度内の累計損益と納税額を 0 に戻す。
2. **損出し**（``rule``）: 通常の売買の後、税額の計算の前に、含み損のロットを売って同じ数量を買い戻す。
   - インドの上場株は FIFO で充当されるので、銘柄ごとに先頭のロットから順に見る。先頭のロットが
     「短期（``include_long`` なら長期も）」かつ「時価が取得単価の ``1 − threshold`` 倍以下」なら売り、
     次のロットに進む。条件を満たさないロットで止める（含み益のロットを売ると益が実現するため）。
   - 売った数量の合計を、同じ日に同じ価格で買い戻す（新しいロット）。保有数量・ウェイトは変わらない。
     売りと買いのコスト（``cost_sell + cost_buy``）を払う。
   - ``rebuy_gap`` を与えると、翌営業日の終値で買い戻す（1 日の値動きの分を払う）。翌営業日のリターンが
     無い銘柄（売買停止や、封印の外）は損出ししない。``rebuy_date`` を与えると、買い戻したロットの
     取得日を翌営業日にする（長期になる時期がその分遅れる）。

Examples:
    >>> from auto_research.common.ledger import HarvestRule, simulate_after_tax_ext
    >>> HarvestRule().threshold
    0.1
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaeval.dates import add_months, ensure_datetime_index
from alphaeval.tax.ledger import (
    TaxSimulationResult,
    _active_carry,
    _annual_summary,
    _apply_offsets,
    _LossPool,
    _Lot,
    _rebuild_pools,
    price_index_from_returns,
)
from alphaeval.tax.schedule import TaxSchedule


@dataclass(frozen=True, eq=False)
class HarvestRule:
    """損出しの規則。

    Attributes:
        threshold (float): 含み損の閾値（取得単価比）。0.10 なら、時価が取得単価の 90% 以下のロットを損出しする。
        include_long (bool): 長期（保有 12 か月超）のロットも損出しするか。長期の損は長期の益とだけ相殺でき、
            買い戻したロットは短期に戻るので、既定は短期だけ。
        rebuy_gap (pd.DataFrame | None): 翌営業日に買い戻すときの、判断日の終値から翌営業日の終値までの
            リターン（リバランス日 × 銘柄）。``None`` なら同じ日に同じ価格で買い戻す。与えると、買い戻しの
            取得単価は ``価格 × (1 + gap)`` になり、1 日の値動きの分（``数量 × 価格 × gap``、上がれば損）を
            コストに足す。FPI は受け渡しを伴う売買しかできず、同じ日の売りと買いは清算で相殺されうるため、
            現実的なのはこちら。欠損（翌営業日のリターンが無い）の銘柄・日は損出ししない。
        rebuy_date (pd.Series | None): リバランス日 → 買い戻す日（翌営業日）。与えると、買い戻したロットの
            取得日をこの日にする。``None`` ならリバランス日。
    """

    threshold: float = 0.10
    include_long: bool = False
    rebuy_gap: pd.DataFrame | None = None
    rebuy_date: pd.Series | None = None


def simulate_after_tax_ext(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    schedule: TaxSchedule,
    cost_buy: float = 0.0,
    cost_sell: float = 0.0,
    rule: HarvestRule | None = None,
    reset_at: pd.Timestamp | None = None,
    initial_value: float = 1.0,
    price_index: pd.DataFrame | None = None,
    charge_initial_costs: bool = True,
) -> TaxSimulationResult:
    """FIFO 税台帳（:func:`alphaeval.tax.ledger.simulate_after_tax` の写しに、税の履歴の切り捨てと損出しを足した版）。

    Args:
        weights (pd.DataFrame): リバランス日 × 銘柄のリバランス後ウェイト（非保有は NaN / 0）。
        returns (pd.DataFrame): 日付 × 銘柄の期間リターン（小数）。価格指数の生成に使う。
        schedule (TaxSchedule): 税率スケジュールと課税ルール。
        cost_buy (float): 買付コスト率（約定金額比）。
        cost_sell (float): 売却コスト率。
        rule (HarvestRule | None): 損出しの規則。``None`` なら損出しをせず、元の関数と同じ結果になる。
        reset_at (pd.Timestamp | None): 税の履歴を切り捨てる日。この日以降で最初のリバランス日の、売買の前に、
            (a) 全ロットの取得単価をその日の価格に付け替え（取得日は残す）、(b) 繰越損失を捨て、
            (c) 年度内の累計損益と納税額を 0 に戻す。バーンイン（2008 年）の損失の繰越が評価期間の税を
            消してしまう偏りを除くための診断用。``None`` なら何もしない。
        initial_value (float): 初期ポートフォリオ価値。
        price_index (pd.DataFrame | None): リバランス日 × 銘柄の価格。``None`` なら ``returns`` から作る。
        charge_initial_costs (bool): 初回構築時の買付コストを計上するか。

    Returns:
        TaxSimulationResult: 元の関数と同じ形。``monthly`` に損出しの列
        ``harvest_value``（損出しで売買した時価、片道）、``harvest_loss``（実現した損失、≤ 0）、
        ``harvest_cost``（損出しの売買コスト）、``harvest_gap``（翌営業日に買い戻すときの 1 日の値動きの分。
        上がれば正で、``cost`` にも含む）を足す。``realized`` に列 ``harvest``（真偽）、
        ``trades`` に列 ``harvest``（真偽）を足す。

    Examples:
        >>> res = simulate_after_tax_ext(w, rtn, sched, 0.0015, 0.0025, HarvestRule(0.10))  # doctest: +SKIP
        >>> res.monthly["harvest_value"].sum() > 0  # doctest: +SKIP
        True
    """
    weights = ensure_datetime_index(weights).fillna(0.0).astype(float)
    weights = weights.loc[:, (weights != 0).any(axis=0)]
    dates = weights.index
    codes = weights.columns
    if price_index is None:
        prices = price_index_from_returns(returns, dates, codes)
    else:
        prices = ensure_datetime_index(price_index).reindex(index=dates, columns=codes)
        if prices.isna().to_numpy().any():
            raise ValueError("price_index にリバランス日 × 保有銘柄の欠損があります")
    w_arr = weights.to_numpy()
    p_arr = prices.to_numpy(dtype=float)
    n_codes = len(codes)
    gap_arr = (
        ensure_datetime_index(rule.rebuy_gap)
        .reindex(index=dates, columns=codes)
        .to_numpy(dtype=float)
        if rule is not None and rule.rebuy_gap is not None
        else None
    )
    rebuy_dates = (
        ensure_datetime_index(rule.rebuy_date).reindex(dates)
        if rule is not None and rule.rebuy_date is not None
        else None
    )

    lots: list[deque[_Lot]] = [deque() for _ in range(n_codes)]
    pools: list[_LossPool] = []
    qty = np.zeros(n_codes)
    value = float(initial_value)
    lot_counter = 0
    fy_current: int | None = None
    cum_short = cum_long = 0.0
    tax_bar_prev = 0.0
    monthly_rows: list[dict[str, float]] = []
    realized_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    carry_in_by_fy: dict[int, tuple[float, float]] = {}
    carry_out_by_fy: dict[int, tuple[float, float]] = {}
    reset_done = False

    for k, date in enumerate(dates):
        w = w_arr[k]
        price = p_arr[k]
        value_prev = value
        # (1) グロスリターン
        if k == 0:
            r_gross = np.nan
            value_minus = value
            w_minus = np.zeros(n_codes)
        else:
            r_stock = price / p_arr[k - 1] - 1.0
            w_prev = w_arr[k - 1]
            r_gross = float((w_prev * r_stock).sum())
            value_minus = value * (1.0 + r_gross)
            grown = w_prev * (1.0 + r_stock)
            w_minus = grown / grown.sum() if grown.sum() > 0 else np.zeros(n_codes)
        turnover = 0.5 * float(np.abs(w - w_minus).sum()) if k > 0 else np.nan

        # (1b) 税の履歴の切り捨て（reset_at 以降で最初のリバランス日、売買の前）
        if reset_at is not None and not reset_done and date >= reset_at:
            for i, book in enumerate(lots):
                if np.isfinite(price[i]) and price[i] > 0:
                    for lot in book:
                        lot.unit_cost = float(price[i])
            pools = []
            cum_short = cum_long = 0.0
            tax_bar_prev = 0.0
            if fy_current is not None:
                carry_in_by_fy[fy_current] = (0.0, 0.0)
            reset_done = True

        # (2) 売買数量・コスト
        target = np.where(price > 0, w * value_minus / price, 0.0)
        delta = target - qty
        sells = np.maximum(0.0, -delta)
        buys = np.maximum(0.0, delta)
        cost = float(((cost_sell * sells + cost_buy * buys) * price).sum())
        if k == 0 and not charge_initial_costs:
            cost = 0.0

        # (3) FIFO 充当と実現損益
        gain_short = gain_long = 0.0
        for i in np.flatnonzero(sells > 1e-15):
            remaining = sells[i]
            book = lots[i]
            trade_rows.append(
                {
                    "date": date,
                    "code": codes[i],
                    "side": "sell",
                    "qty": remaining,
                    "price": price[i],
                    "cost": cost_sell * remaining * price[i],
                }
            )
            while remaining > 1e-15 and book:
                lot = book[0]
                used = min(lot.qty, remaining)
                gain = (price[i] - lot.unit_cost) * used
                is_long = date > add_months(lot.acq_date, schedule.ltcg_months)
                if is_long:
                    gain_long += gain
                else:
                    gain_short += gain
                realized_rows.append(
                    {
                        "date": date,
                        "code": codes[i],
                        "lot_id": lot.lot_id,
                        "acq_date": lot.acq_date,
                        "holding_days": (date - lot.acq_date).days,
                        "qty": used,
                        "unit_cost": lot.unit_cost,
                        "sell_price": price[i],
                        "gain": gain,
                        "class": "L" if is_long else "S",
                    }
                )
                lot.qty -= used
                remaining -= used
                if lot.qty <= 1e-15:
                    book.popleft()
        for i in np.flatnonzero(buys > 1e-15):
            lots[i].append(_Lot(lot_counter, date, buys[i], price[i]))
            lot_counter += 1
            trade_rows.append(
                {
                    "date": date,
                    "code": codes[i],
                    "side": "buy",
                    "qty": buys[i],
                    "price": price[i],
                    "cost": cost_buy * buys[i] * price[i],
                }
            )

        # (3b) 損出し: FIFO の先頭から、条件を満たす含み損のロットを売り、同じ数量を同じ価格で買い戻す
        h_value = h_loss = h_cost = h_gap = 0.0
        if rule is not None:
            for i in range(n_codes):
                book = lots[i]
                p_i = price[i]
                if not book or not np.isfinite(p_i) or p_i <= 0:
                    continue
                if gap_arr is not None and not np.isfinite(gap_arr[k, i]):
                    continue
                sold = 0.0
                while book:
                    lot = book[0]
                    is_long = date > add_months(lot.acq_date, schedule.ltcg_months)
                    if is_long and not rule.include_long:
                        break
                    if p_i > lot.unit_cost * (1.0 - rule.threshold):
                        break
                    gain = (p_i - lot.unit_cost) * lot.qty
                    if is_long:
                        gain_long += gain
                    else:
                        gain_short += gain
                    h_loss += gain
                    realized_rows.append(
                        {
                            "date": date,
                            "code": codes[i],
                            "lot_id": lot.lot_id,
                            "acq_date": lot.acq_date,
                            "holding_days": (date - lot.acq_date).days,
                            "qty": lot.qty,
                            "unit_cost": lot.unit_cost,
                            "sell_price": p_i,
                            "gain": gain,
                            "class": "L" if is_long else "S",
                            "harvest": True,
                        }
                    )
                    sold += lot.qty
                    book.popleft()
                if sold > 1e-15:
                    g = gap_arr[k, i] if gap_arr is not None else 0.0
                    rebuy = p_i * (1.0 + g)
                    acq = date
                    if rebuy_dates is not None and pd.notna(rebuy_dates.iloc[k]):
                        acq = pd.Timestamp(rebuy_dates.iloc[k])
                    book.append(_Lot(lot_counter, acq, sold, rebuy))
                    lot_counter += 1
                    c = cost_sell * sold * p_i + cost_buy * sold * rebuy
                    cost += c + sold * p_i * g
                    h_cost += c
                    h_gap += sold * p_i * g
                    h_value += sold * p_i
                    for side, rate, px in (
                        ("sell", cost_sell, p_i),
                        ("buy", cost_buy, rebuy),
                    ):
                        trade_rows.append(
                            {
                                "date": date,
                                "code": codes[i],
                                "side": side,
                                "qty": sold,
                                "price": px,
                                "cost": rate * sold * px,
                                "harvest": True,
                            }
                        )

        # (4) 税額（年度内通算・繰越）
        fy = schedule.fiscal_year(date)
        if fy != fy_current:
            if fy_current is not None:
                carry_s, carry_l = _active_carry(
                    pools, fy_current, schedule.loss_carry_years
                )
                _, _, s_loss, l_loss = _apply_offsets(
                    cum_short - carry_s, cum_long - carry_l, schedule
                )
                pools = _rebuild_pools(
                    pools, s_loss, l_loss, fy_current, schedule.loss_carry_years
                )
                carry_out_by_fy[fy_current] = (abs(s_loss), abs(l_loss))
            fy_current = fy
            cum_short = cum_long = 0.0
            tax_bar_prev = 0.0
            carry_in_by_fy[fy] = _active_carry(pools, fy, schedule.loss_carry_years)
        cum_short += gain_short
        cum_long += gain_long
        carry_s, carry_l = _active_carry(pools, fy, schedule.loss_carry_years)
        s_tax, l_tax, _, _ = _apply_offsets(
            cum_short - carry_s, cum_long - carry_l, schedule
        )
        stcg_rate, ltcg_rate = schedule.rate_at(date)
        tax_bar = stcg_rate * s_tax + ltcg_rate * l_tax
        tax = tax_bar - tax_bar_prev
        tax_bar_prev = tax_bar

        # (5) 税控除後の価値
        value = value_minus - cost - tax
        qty = target

        # 未実現損益（期末保有ロット）
        unreal_short = unreal_long = 0.0
        n_lots = 0
        for i, book in enumerate(lots):
            for lot in book:
                n_lots += 1
                g = (price[i] - lot.unit_cost) * lot.qty
                if date > add_months(lot.acq_date, schedule.ltcg_months):
                    unreal_long += g
                else:
                    unreal_short += g
        monthly_rows.append(
            {
                "r_gross": r_gross,
                "r_net_tc": r_gross - cost / value_prev if k > 0 else np.nan,
                "r_net": r_gross - (cost + tax) / value_prev if k > 0 else np.nan,
                "turnover": turnover,
                "cost": cost,
                "tax": tax,
                "gain_short": gain_short,
                "gain_long": gain_long,
                "unrealized_short": unreal_short,
                "unrealized_long": unreal_long,
                "liquidation_tax": stcg_rate * max(unreal_short, 0.0)
                + ltcg_rate * max(unreal_long, 0.0),
                "value": value,
                "stcg_rate": stcg_rate,
                "ltcg_rate": ltcg_rate,
                "fiscal_year": float(fy),
                "n_holdings": float((w > 0).sum()),
                "n_lots": float(n_lots),
                "harvest_value": h_value,
                "harvest_loss": h_loss,
                "harvest_cost": h_cost,
                "harvest_gap": h_gap,
            }
        )

    if fy_current is not None:
        carry_s, carry_l = _active_carry(pools, fy_current, schedule.loss_carry_years)
        _, _, s_loss, l_loss = _apply_offsets(
            cum_short - carry_s, cum_long - carry_l, schedule
        )
        carry_out_by_fy[fy_current] = (abs(s_loss), abs(l_loss))

    monthly = pd.DataFrame(monthly_rows, index=dates)
    realized = pd.DataFrame(
        realized_rows,
        columns=[
            "date",
            "code",
            "lot_id",
            "acq_date",
            "holding_days",
            "qty",
            "unit_cost",
            "sell_price",
            "gain",
            "class",
            "harvest",
        ],
    )
    realized["harvest"] = realized["harvest"].eq(True)
    trades = pd.DataFrame(
        trade_rows,
        columns=["date", "code", "side", "qty", "price", "cost", "harvest"],
    )
    trades["harvest"] = trades["harvest"].eq(True)
    annual = _annual_summary(monthly, carry_in_by_fy, carry_out_by_fy)
    return TaxSimulationResult(
        monthly=monthly, realized=realized, trades=trades, annual=annual
    )
