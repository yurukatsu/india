"""a09: 配当の税（FPI）を入れた場合の税後超過の変化（開発期間）。

今の評価は、GEMLT の総リターン（配当込み）で価格指数を作り、配当もキャピタルゲインとして売却時に課税している。
実際の FPI は、配当を受け取った時点で課税される（信託区分 23.92%、租税条約で 10% など）。

- 配当の額は、判断月 ``t`` の配当利回り（過去 12 か月、%、``monthly_dy``）× ウェイト ÷ 12 で近似する
  （その月に実際に支払われたかではなく、平均の受け取り）。利回りの欠損は、その月のユニバースの中央値で補う。
- **上限の見積もり**: 配当の税をそのまま足す（``rate × dy``）。今の評価が配当にかけているキャピタルゲインの税を
  差し引かないので、大きめに出る。
- **純の見積もり**: ``(rate − τ_eff) × dy``。``τ_eff`` は、そのポートフォリオの実効のキャピタルゲインの税率
  （切り捨てた台帳の税の負担 ÷ ポートフォリオの総リターン、開発期間の平均）。配当を価格に含めて後で課税している分を
  差し引いた近似。
- BM（MSCI India）も同じように配当の税がかかるとみなすと（配当課税後の指数と比べる）、超過の変化は
  ``rate × (dy_port − dy_bm)``（上限）になる。

実行: ``uv run python -m auto_research.analysis.a09_dividend_tax.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data

OUT = Path(__file__).resolve().parent / "output"
RATES = {"no_treaty": 0.2392, "treaty10": 0.10}
TRIALS = ("t014", "t020", "t022", "t031", "t032", "t062")


def portfolio_dy(weights: pd.DataFrame, dy: pd.DataFrame) -> pd.Series:
    """ポートフォリオの配当利回り（%、判断月ごと、欠損はユニバースの中央値で補う）。

    Args:
        weights (pd.DataFrame): 判断月 × 銘柄のウェイト。
        dy (pd.DataFrame): 月末 × 銘柄の配当利回り（%）。

    Returns:
        pd.Series: 判断月 → 加重平均の配当利回り（%）。

    Examples:
        >>> portfolio_dy(w, data.monthly("dy")).mean()  # doctest: +SKIP
    """
    med = data.mask_universe(dy).median(axis=1)
    d = dy.reindex(index=weights.index, columns=weights.columns)
    d = d.apply(lambda col: col.fillna(med.reindex(weights.index)))
    return (weights.fillna(0.0) * d).sum(axis=1)


def main() -> None:
    """候補と BM の配当利回りと、配当の税を入れた場合の税後超過の変化を表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    dy = data.monthly("dy")
    months = data.score_months()
    dev = (months >= config.EVAL_START) & (months <= config.DEV_END)
    bm_w = data.benchmark().reindex(index=months).fillna(0.0)
    dy_bm = portfolio_dy(bm_w, dy).loc[dev].mean()
    rows = {}
    for k in TRIALS:
        w = pd.read_pickle(min(config.AR_DIR.glob(f"{k}_*/output/weights.pkl")))
        m = pd.read_csv(
            min(config.AR_DIR.glob(f"{k}_*/output/monthly.csv")),
            index_col=0,
            parse_dates=True,
        ).loc[config.EVAL_START : config.DEV_END]
        held = w.loc[dev]
        cover = float(
            (held.where(held > 0) * 0 + dy.reindex_like(held).notna())
            .where(held > 0)
            .mul(held)
            .sum(axis=1)
            .mean()
        )
        dy_p = float(portfolio_dy(w, dy).loc[dev].mean())
        port_ret = float(m["port"].mean() * 1200)
        tax_rs = float(m["tax_drag_rs"].mean() * 1200)
        tau = tax_rs / port_ret if port_ret > 0 else float("nan")
        row = {
            "at_excess_rs": float(m["at_excess_rs"].mean() * 1200),
            "dy_port": dy_p,
            "dy_bm": float(dy_bm),
            "dy_covered_weight": cover,
            "port_return": port_ret,
            "tax_drag_rs": tax_rs,
            "tau_eff": tau,
        }
        for name, rate in RATES.items():
            row[f"upper_{name}"] = rate * dy_p
            row[f"net_{name}"] = (rate - tau) * dy_p
            row[f"rel_upper_{name}"] = rate * (dy_p - dy_bm)
            row[f"at_excess_rs_net_{name}"] = row["at_excess_rs"] - row[f"net_{name}"]
        rows[k] = row
    table = pd.DataFrame(rows).T
    table.to_csv(OUT / "dividend_tax.csv", float_format="%.4f")
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    main()
