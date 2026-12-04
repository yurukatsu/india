"""競合ファンド（eVestment の月次リターン）と ``comp_ew`` の最適化ポートフォリオを比べるための小道具。

``experiments/peer_comparison/01_comp_ew_vs_peers.ipynb`` から使う。

入力:

- ``data/funds/*.xlsx``: eVestment からの書き出し。``Returns`` シートに月次リターン（USD、小数）、
  シェアクラス AUM、ベンチマーク（多くは MSCI India-ND）の列がある。``Analysis`` シートの末尾の注記に
  ビークル種別と手数料の扱い（``Gross of Fees`` / ``Net of Fees``）が書かれている。
- ``bax/output/comp_ew``: ``comp_ew`` を最適化したバックテスト（USD、取引コスト控除後、手数料・税の控除前）。

日付の規約: すべて **リターン月の月末** の ``Timestamp`` にそろえる（eVestment の ``2026-09-01`` は 2026 年 9 月の
リターンなので ``2026-09-30`` にする）。bax の ``st_prfm`` の行も月末 = その月のリターンで、MSCI India-ND と同じ月で
相関 0.9998 になることを確認済み。

ベンチマークの調整: bax の BM は配当課税前（GD 相当）で、ND より年 0.4% ほど高い。競合のリターンは配当の
源泉税を引かれた後なので、``comp_ew`` は「ND + bax の超過リターン」に置き換えて比べる（:func:`comp_ew_series`）。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from peer_funds import load_peers, comp_ew_series, window_table
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import ols_newey_west

#: 共通の比較用ベンチマーク
ND_NAME = "MSCI India-ND"
#: Newey–West のラグ（ハウスルール）
NW_LAGS = 6


@dataclass(frozen=True)
class PeerFund:
    """eVestment から読んだ 1 本の競合ファンド。

    Attributes:
        key (str): ファイル名の stem（表示名）。
        firm (str): 運用会社名。
        product (str): 商品名。
        vehicle (str): ビークル種別の注記（``SA - Composite`` など）。
        fee_basis (str): ``"gross"`` / ``"net"``（手数料控除前 / 後）。
        benchmark (str): ファイルに載っているベンチマーク名。
        returns (pd.Series): 月末 × 月次リターン（USD、小数）。
        benchmark_returns (pd.Series): 同じ月のベンチマークリターン。
        aum (pd.Series): シェアクラス AUM（百万 USD、報告のある月だけ）。
    """

    key: str
    firm: str
    product: str
    vehicle: str
    fee_basis: str
    benchmark: str
    returns: pd.Series
    benchmark_returns: pd.Series
    aum: pd.Series


def _to_number(values: pd.Series) -> pd.Series:
    """``"---"`` などを NaN にして数値へ変換する。

    Args:
        values (pd.Series): 文字列・数値の混ざった列。

    Returns:
        pd.Series: float の列。

    Examples:
        >>> _to_number(pd.Series(["0.1", "---", 2])).tolist()
        [0.1, nan, 2.0]
    """
    return pd.to_numeric(values, errors="coerce").astype(float)


def parse_fee_basis(note: str) -> str:
    """ビークルの注記から手数料の扱いを読む。

    Args:
        note (str): ``Analysis`` シート末尾の ``Vehicle Type: ...`` の文。

    Returns:
        str: ``"gross"`` / ``"net"`` / ``"unknown"``。

    Examples:
        >>> parse_fee_basis("Vehicle Type: SA - Composite - X - Gross of Fees.  Monthly")
        'gross'
        >>> parse_fee_basis("Vehicle Type: CYM - PF - EC - Y - Net of Fees.")
        'net'
    """
    low = note.lower()
    if "gross of fees" in low:
        return "gross"
    if "net of fees" in low:
        return "net"
    return "unknown"


def load_evestment(path: str | Path) -> PeerFund:
    """eVestment の書き出し（xlsx）を 1 本読む。

    Args:
        path (str | Path): ``data/funds/{name}.xlsx``。

    Returns:
        PeerFund: リターンとメタ情報。

    Raises:
        ValueError: ``Returns`` シートの見出しが想定と違うとき。

    Examples:
        >>> f = load_evestment("data/funds/Amundi.xlsx")  # doctest: +SKIP
        >>> f.fee_basis, f.benchmark  # doctest: +SKIP
        ('gross', 'MSCI India-ND')
    """
    path = Path(path)
    book = pd.ExcelFile(path)
    analysis = pd.read_excel(book, "Analysis", header=None)
    raw = pd.read_excel(book, "Returns", header=None)
    header_row = raw.index[raw[0].astype(str).str.strip().eq("Date")]
    if len(header_row) == 0:
        raise ValueError(f"{path.name}: Returns シートに Date 見出しがありません")
    h = int(header_row[0])
    header = [str(v).strip() for v in raw.iloc[h]]
    if header[:2] != ["Date", "Return"]:
        raise ValueError(f"{path.name}: 想定外の見出し {header[:6]}")
    body = raw.iloc[h + 1 :].copy()
    dates = pd.to_datetime(body[0], errors="coerce")
    body = body[dates.notna()]
    index = pd.DatetimeIndex(dates[dates.notna()]) + pd.offsets.MonthEnd(0)
    bm_col = next(i for i, c in enumerate(header) if c.startswith(("MSCI", "S&P")))
    aum_col = header.index("Share Class AUM (Million)")
    notes = [str(v) for v in analysis[0].dropna() if str(v).startswith("Vehicle Type")]
    vehicle = notes[0] if notes else ""
    returns = pd.Series(_to_number(body[1]).to_numpy(), index=index).sort_index()
    bench = pd.Series(_to_number(body[bm_col]).to_numpy(), index=index).sort_index()
    aum = pd.Series(_to_number(body[aum_col]).to_numpy(), index=index).sort_index()
    return PeerFund(
        key=path.stem,
        firm=str(analysis.iloc[0, 0]).strip(),
        product=str(analysis.iloc[1, 0]).strip(),
        vehicle=vehicle.replace("Vehicle Type: ", "").split(".")[0],
        fee_basis=parse_fee_basis(vehicle),
        benchmark=header[bm_col],
        returns=returns.rename(path.stem),
        benchmark_returns=bench.rename(header[bm_col]),
        aum=aum.dropna().rename(path.stem),
    )


def load_peers(
    fund_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """``fund_dir`` の全 xlsx を読み、リターンの表・メタ情報・MSCI India-ND を返す。

    ND は、ND をベンチマークに持つファイルの値の中央値を取る（ファイル間で同じ値のはずなので、ずれは検査用に
    ``meta["nd_max_abs_diff"]`` に残す）。

    Args:
        fund_dir (str | Path): ``data/funds``。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.Series]: ``(returns, meta, nd)``。

        - ``returns``: 月末 × ファンドの月次リターン（USD、小数）。
        - ``meta``: ファンドごとの ``firm`` ``product`` ``vehicle`` ``fee_basis`` ``benchmark``
          ``start`` ``end`` ``n_months`` ``aum_latest`` ``nd_max_abs_diff``。
        - ``nd``: 月末 × MSCI India-ND のリターン。

    Examples:
        >>> ret, meta, nd = load_peers("data/funds")  # doctest: +SKIP
        >>> meta.loc["Q", "fee_basis"]  # doctest: +SKIP
        'net'
    """
    funds = [load_evestment(p) for p in sorted(Path(fund_dir).glob("*.xlsx"))]
    if not funds:
        raise FileNotFoundError(f"{fund_dir} に xlsx がありません")
    nd_panel = pd.DataFrame(
        {f.key: f.benchmark_returns for f in funds if f.benchmark == ND_NAME}
    )
    nd = nd_panel.median(axis=1).rename(ND_NAME)
    returns = pd.DataFrame({f.key: f.returns for f in funds}).sort_index()
    rows = {}
    for f in funds:
        r = f.returns.dropna()
        diff = (
            (f.benchmark_returns - nd).abs().max() if f.benchmark == ND_NAME else np.nan
        )
        rows[f.key] = {
            "firm": f.firm,
            "product": f.product,
            "vehicle": f.vehicle,
            "fee_basis": f.fee_basis,
            "benchmark": f.benchmark,
            "start": r.index.min(),
            "end": r.index.max(),
            "n_months": len(r),
            "aum_latest": f.aum.iloc[-1] if len(f.aum) else np.nan,
            "nd_max_abs_diff": diff,
        }
    return returns, pd.DataFrame(rows).T, nd


def comp_ew_series(
    bax_dir: str | Path,
    input_root: str | Path,
    nd: pd.Series,
    fpi_type: str = "trust",
    burn_in: int = 12,
    risk_model: str = "GEMLT",
) -> pd.DataFrame:
    """``comp_ew`` の最適化ポートフォリオの月次リターンを、競合と比べられる形で返す。

    - ``pre_tax``: :math:`ND_t + (r^{fund}_t - r^{bm}_t)`。bax の超過リターン（取引コスト控除後）を
      ND に乗せ、配当源泉税の分だけ BM をそろえる。
    - ``after_tax``: 上から、``alphaeval.bax.after_tax``（INR 建ての譲渡益に FIFO で課税）の税額を引いたもの。
    - ``bax_fund`` / ``bax_bm``: bax のファンドと BM のリターン（参考）。

    Args:
        bax_dir (str | Path): ``bax/output/comp_ew``。
        input_root (str | Path): ``input/msci_india_imi``（INR リターンの読み込みに使う）。
        nd (pd.Series): 月末 × MSCI India-ND。
        fpi_type (str): 税率区分（``"trust"`` / ``"company"``）。
        burn_in (int): 税シミュレーションの先頭の除外月数（初期構築の同一取得日を避ける）。
        risk_model (str): INR リターンを取るリスクモデル名。

    Returns:
        pd.DataFrame: 月末 × ``pre_tax`` ``after_tax`` ``tax`` ``bax_fund`` ``bax_bm`` ``turnover``。
        ``after_tax`` は ``burn_in`` の後から値が入る。

    Examples:
        >>> ce = comp_ew_series("bax/output/comp_ew", "input/msci_india_imi", nd)  # doctest: +SKIP
        >>> list(ce.columns)[:2]  # doctest: +SKIP
        ['pre_tax', 'after_tax']
    """
    from alphaeval import InputStore, india_tax_schedule
    from alphaeval.bax import BaxOutput, after_tax

    out = BaxOutput(str(bax_dir))
    perf = out.performance().dropna(subset=["fund_rtn"])
    store = InputStore(str(input_root))
    _, tax = after_tax(
        out,
        india_tax_schedule(fpi_type),
        returns=store.returns(risk_model, "rtn"),
        burn_in=burn_in,
    )
    excess = perf["fund_rtn"] - perf["bm_rtn"]
    pre = nd.reindex(perf.index) + excess
    tax_rate = tax["tax"].reindex(perf.index)
    return pd.DataFrame(
        {
            "pre_tax": pre,
            "after_tax": pre - tax_rate,
            "tax": tax_rate,
            "bax_fund": perf["fund_rtn"],
            "bax_bm": perf["bm_rtn"],
            "turnover": perf["rot"],
        }
    )


def drawdown(returns: pd.Series) -> float:
    """累積リターンの最大ドローダウン（負の値）。

    Args:
        returns (pd.Series): 月次リターン（欠損は除く）。

    Returns:
        float: 最大ドローダウン。

    Examples:
        >>> round(drawdown(pd.Series([0.1, -0.5, 0.2])), 2)
        -0.5
    """
    w = (1 + returns.dropna()).cumprod()
    return float((w / w.cummax() - 1).min())


def summary_stats(r: pd.Series, bm: pd.Series) -> pd.Series:
    """1 本のリターンの要約（ベンチマーク対比を含む）。

    Args:
        r (pd.Series): 月次リターン。
        bm (pd.Series): 同じ月のベンチマーク。

    Returns:
        pd.Series: ``ann_return``（幾何）、``excess``（年率の幾何リターンの差）、``excess_arith``
        （超過の年率算術平均）、``te``、``ir``（``excess_arith / te``）、``beta``、``vol``、``max_dd``、
        ``max_dd_rel``（BM 比の累積の最大ドローダウン）、``up_capture``、``down_capture``、``hit``
        （超過 > 0 の月の割合）、``n``。

    Examples:
        >>> r = pd.Series([0.02, -0.01, 0.03, 0.01])
        >>> b = pd.Series([0.01, -0.02, 0.02, 0.0])
        >>> s = summary_stats(r, b)
        >>> round(s["excess_arith"], 3), round(s["hit"], 2)
        (0.12, 1.0)
    """
    d = pd.concat([r, bm], axis=1, keys=["r", "b"]).dropna()
    n = len(d)
    if n < 2:
        return pd.Series(dtype=float)
    ex = d["r"] - d["b"]
    ann = (1 + d["r"]).prod() ** (12 / n) - 1
    ann_b = (1 + d["b"]).prod() ** (12 / n) - 1
    te = ex.std() * np.sqrt(12)
    up, dn = d["b"] > 0, d["b"] < 0
    return pd.Series(
        {
            "ann_return": ann,
            "excess": ann - ann_b,
            "excess_arith": ex.mean() * 12,
            "te": te,
            "ir": ex.mean() * 12 / te if te > 0 else np.nan,
            "beta": (
                np.cov(d["r"], d["b"])[0, 1] / d["b"].var()
                if d["b"].var() > 0
                else np.nan
            ),
            "vol": d["r"].std() * np.sqrt(12),
            "max_dd": drawdown(d["r"]),
            "max_dd_rel": drawdown((1 + d["r"]) / (1 + d["b"]) - 1),
            "up_capture": d["r"][up].mean() / d["b"][up].mean() if up.any() else np.nan,
            "down_capture": (
                d["r"][dn].mean() / d["b"][dn].mean() if dn.any() else np.nan
            ),
            "hit": float((ex > 0).mean()),
            "n": float(n),
        }
    )


def window_table(
    returns: pd.DataFrame,
    bm: pd.Series,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    min_coverage: float = 1.0,
) -> pd.DataFrame:
    """期間 ``[start, end]`` で各列の :func:`summary_stats` を並べ、超過と IR の順位を付ける。

    期間内の月の ``min_coverage`` 以上にリターンがない列は落とす（途中から始まるファンドを混ぜないため）。

    Args:
        returns (pd.DataFrame): 月末 × ファンド（``comp_ew`` の列を含めてよい）。
        bm (pd.Series): ベンチマーク。
        start (str | pd.Timestamp): 期間の最初の月末。
        end (str | pd.Timestamp): 期間の最後の月末。
        min_coverage (float): 必要な月のカバー率。

    Returns:
        pd.DataFrame: 行 = ファンド、列 = :func:`summary_stats` の項目 + ``rank_excess`` ``rank_ir``
        （1 = 最良）、``pct_excess``（:math:`(rank-1)/(n-1)`、0 = 最良、eVestment と同じ向き）。超過の降順。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=24, freq="M")
        >>> rng = np.random.default_rng(0)
        >>> b = pd.Series(rng.normal(0.01, 0.05, 24), index=idx)
        >>> df = pd.DataFrame({"a": b + 0.002, "b": b - 0.001}, index=idx)
        >>> window_table(df, b, idx[0], idx[-1])["rank_excess"].tolist()
        [1.0, 2.0]
    """
    sl = returns.loc[start:end]
    need = int(np.ceil(len(sl) * min_coverage))
    cols = [c for c in sl.columns if sl[c].notna().sum() >= need]
    tbl = pd.DataFrame({c: summary_stats(sl[c], bm.loc[start:end]) for c in cols}).T
    tbl["rank_excess"] = tbl["excess"].rank(ascending=False)
    tbl["rank_ir"] = tbl["ir"].rank(ascending=False)
    n = len(tbl)
    tbl["pct_excess"] = (tbl["rank_excess"] - 1) / max(n - 1, 1)
    return tbl.sort_values("excess", ascending=False)


def trailing_table(
    returns: pd.DataFrame,
    bm: pd.Series,
    end: str | pd.Timestamp,
    years: Sequence[int] = (1, 3, 5, 7, 10),
    target: str = "comp_ew",
) -> pd.DataFrame:
    """``end`` までの直近 ``years`` 年の年率超過で、``target`` の順位とピアの分布を並べる。

    Args:
        returns (pd.DataFrame): 月末 × ファンド（``target`` を含む）。
        bm (pd.Series): ベンチマーク。
        end (str | pd.Timestamp): 最後の月末。
        years (Sequence[int]): 窓の年数。
        target (str): 順位を見る列。

    Returns:
        pd.DataFrame: 行 = 窓、列 = ``target`` の ``excess`` ``ir``、``rank`` / ``n``、ピアの超過の
        ``peer_top_q``（上位 25% の境 = 超過の 75 パーセンタイル）``peer_median`` ``peer_bottom_q``
        （下位 25% の境）。ピアは ``target`` を除く。

    Examples:
        >>> idx = pd.date_range("2015-01-31", periods=60, freq="M")
        >>> b = pd.Series(0.01, index=idx)
        >>> df = pd.DataFrame({"comp_ew": b + 0.001, "x": b, "y": b - 0.001})
        >>> trailing_table(df, b, idx[-1], years=(1,))["rank"].tolist()
        [1.0]
    """
    end = pd.Timestamp(end)
    rows = {}
    for y in years:
        start = end - pd.offsets.MonthEnd(12 * y - 1)
        if returns[target].loc[start:end].notna().sum() < 12 * y:
            continue
        t = window_table(returns, bm, start, end)
        peers = t.drop(index=target)["excess"]
        rows[f"{y} 年"] = {
            "excess": t.loc[target, "excess"],
            "ir": t.loc[target, "ir"],
            "rank": t.loc[target, "rank_excess"],
            "n": float(len(t)),
            "peer_top_q": peers.quantile(0.75),
            "peer_median": peers.median(),
            "peer_bottom_q": peers.quantile(0.25),
        }
    return pd.DataFrame(rows).T


def calendar_excess(
    returns: pd.DataFrame, bm: pd.Series, min_months: int = 12
) -> pd.DataFrame:
    """暦年ごとの超過（年間の複利リターンの差）。

    Args:
        returns (pd.DataFrame): 月末 × ファンド。
        bm (pd.Series): ベンチマーク。
        min_months (int): その年に必要な月数（足りない年は NaN）。

    Returns:
        pd.DataFrame: 年 × ファンドの超過。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=12, freq="M")
        >>> b = pd.Series(0.0, index=idx)
        >>> round(calendar_excess(pd.DataFrame({"a": b + 0.01}), b).loc[2020, "a"], 4)
        0.1268
    """

    def year_ret(r: pd.Series) -> pd.Series:
        years = pd.Index(r.index.year, name="year")
        growth = np.log1p(r).groupby(years).sum(min_count=1)
        count = r.notna().groupby(years).sum()
        return np.expm1(growth).where(count >= min_months)

    b = year_ret(bm)
    return pd.DataFrame({c: year_ret(returns[c]) - b for c in returns.columns})


def rolling_rank(
    returns: pd.DataFrame,
    bm: pd.Series,
    window: int = 36,
    target: str = "comp_ew",
) -> pd.DataFrame:
    """``window`` か月ローリングの年率超過で、``target`` の順位を月ごとに付ける。

    各月、窓の全月にリターンがあるファンドだけを比べる。

    Args:
        returns (pd.DataFrame): 月末 × ファンド（``target`` を含む）。
        bm (pd.Series): ベンチマーク。
        window (int): 窓の月数。
        target (str): 順位を見る列。

    Returns:
        pd.DataFrame: 月末 × ``excess``（``target`` の年率超過、幾何）、``peer_median``、``rank``、``n``、
        ``pct``（0 = 最良）。

    Examples:
        >>> idx = pd.date_range("2015-01-31", periods=40, freq="M")
        >>> b = pd.Series(0.01, index=idx)
        >>> df = pd.DataFrame({"comp_ew": b + 0.001, "x": b})
        >>> rolling_rank(df, b, window=36)["rank"].dropna().unique().tolist()
        [1.0]
    """
    lb = np.log1p(bm)
    lr = np.log1p(returns)
    full = lr.rolling(window).count() == window
    ann = np.expm1(lr.rolling(window).sum() * 12 / window).where(full)
    ann_b = np.expm1(lb.rolling(window).sum() * 12 / window)
    ex = ann.sub(ann_b, axis=0)
    rank = ex.rank(axis=1, ascending=False)
    n = ex.notna().sum(axis=1)
    out = pd.DataFrame(
        {
            "excess": ex[target],
            "peer_median": ex.drop(columns=target).median(axis=1),
            "rank": rank[target],
            "n": n.astype(float),
        }
    )
    out["pct"] = (out["rank"] - 1) / (out["n"] - 1)
    return out.dropna(subset=["excess"])


def style_regression(
    excess: pd.DataFrame,
    market: pd.Series,
    styles: pd.DataFrame,
    lags: int = NW_LAGS,
) -> dict[str, pd.DataFrame]:
    """超過リターンを市場とスタイルのリターンに回帰する（Newey–West の t 値）。

    :math:`r_{i,t} - b_t = \\alpha_i + \\beta_i b_t + \\sum_k \\gamma_{i,k} f_{k,t} + e_{i,t}`。
    :math:`\\beta_i` は BM に対するベータ − 1、:math:`f_k` はスタイルの Q5−Q1（インドのユニバース、現地通貨）。

    Args:
        excess (pd.DataFrame): 月末 × ファンドの超過リターン。
        market (pd.Series): ベンチマークのリターン（:math:`b_t`）。
        styles (pd.DataFrame): 月末 × スタイルのリターン。
        lags (int): Newey–West のラグ。

    Returns:
        dict[str, pd.DataFrame]: ``coef`` と ``t``（行 = ファンド、列 = ``alpha``（年率）・``market``・
        各スタイル）、``fit``（行 = ファンド、列 = ``r2`` ``resid_te`` ``n``）。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=120, freq="M")
        >>> rng = np.random.default_rng(1)
        >>> f = pd.DataFrame({"s": rng.normal(0, 0.03, 120)}, index=idx)
        >>> m = pd.Series(rng.normal(0.01, 0.05, 120), index=idx)
        >>> ex = pd.DataFrame({"a": 0.5 * f["s"] + rng.normal(0, 0.005, 120)})
        >>> round(style_regression(ex, m, f)["coef"].loc["a", "s"], 1)
        0.5
    """
    x = pd.concat([market.rename("market"), styles], axis=1)
    coef, tval, fit = {}, {}, {}
    for c in excess.columns:
        y = excess[c].dropna()
        xx = x.reindex(y.index).dropna()
        y = y.reindex(xx.index)
        if len(y) < 24:
            continue
        res = ols_newey_west(y, xx, lags=lags)
        b = res["coef"].rename({"const": "alpha"})
        t = res["t"].rename({"const": "alpha"})
        b["alpha"] *= 12
        coef[c], tval[c] = b, t
        fitted = (
            res.loc["const", "coef"]
            + xx.to_numpy() @ res["coef"].drop("const").to_numpy()
        )
        resid = y - fitted
        fit[c] = {
            "r2": 1 - resid.var() / y.var(),
            "resid_te": resid.std() * np.sqrt(12),
            "n": float(len(y)),
        }
    return {
        "coef": pd.DataFrame(coef).T,
        "t": pd.DataFrame(tval).T,
        "fit": pd.DataFrame(fit).T,
    }


def excess_correlation(excess: pd.DataFrame, min_overlap: int = 36) -> pd.DataFrame:
    """超過リターンの相関（共通の月が ``min_overlap`` 未満の組は NaN）。

    Args:
        excess (pd.DataFrame): 月末 × ファンドの超過リターン。
        min_overlap (int): 必要な共通月数。

    Returns:
        pd.DataFrame: ファンド × ファンドの相関。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=40, freq="M")
        >>> x = pd.Series(np.arange(40.0), index=idx)
        >>> excess_correlation(pd.DataFrame({"a": x, "b": 2 * x})).loc["a", "b"]
        1.0
    """
    return excess.corr(min_periods=min_overlap)


def label_map(
    meta: pd.DataFrame, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """表示用のラベル（net のファンドには ``(net)`` を付ける）。

    Args:
        meta (pd.DataFrame): :func:`load_peers` の ``meta``。
        extra (Mapping[str, str] | None): 追加のラベル（``comp_ew`` など）。

    Returns:
        dict[str, str]: 列名 → ラベル。

    Examples:
        >>> m = pd.DataFrame({"fee_basis": ["gross", "net"]}, index=["A", "Q"])
        >>> label_map(m)
        {'A': 'A', 'Q': 'Q (net)'}
    """
    out = {
        k: f"{k} (net)" if meta.loc[k, "fee_basis"] == "net" else k for k in meta.index
    }
    if extra:
        out.update(extra)
    return out
