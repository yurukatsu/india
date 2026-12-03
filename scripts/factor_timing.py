"""ファクタータイミング（Neuhierl–Randl–Reschenhofer–Zechner 2024 "Timing the Factor Zoo"）のインド版。

手順（定式化は ``experiments/factor_timing/README.md``）:

1. ファクターのパネル（:func:`build_factor_panel`）: 月末 :math:`t` のユニバース内でスコアのパーセンタイル
   :math:`p=(\\mathrm{rank}-0.5)/N` を取り、:math:`Q5=\\{p\\ge0.8\\}` をロング、:math:`Q1=\\{p<0.2\\}` をショートとする。
   翌月の ``drtn``（配当込み）の等ウェイト平均の差を月次ロングショート :math:`f_{t+1}`、
   同じ構成を翌月の各営業日に固定した日次の差を日次ロングショートとする（``experiments/market_basics/05`` と同じ定義）。
   あわせて、各脚の特性（B/P・E/P・配当利回り・agnostic の割安度・自身のスコア・株式の純発行）を月末 :math:`t` に記録する。
2. タイミングシグナル（:func:`build_signals`）: 論文の 6 クラス 39 本をインドのデータで作れる形に置き換えたもの
   （モメンタム 16、ボラ 6、バリュエーション 6 + agnostic 4、特性スプレッド 2、リバーサル 2、発行−買戻し 3）。
   いずれも月末 :math:`t` までの情報だけで作り、翌月のファクターリターン :math:`f_{t+1}` を予測する。
3. 予測（:func:`expanding_forecasts`, :func:`pooled_forecasts`）: ファクターごとに PLS（成分数 k）を拡大窓で推定し、
   1 か月先を予測する。比較の基準は拡大窓の過去平均（論文の naive）。
4. 評価（:func:`timing_table`, :func:`quantile_sort`, :func:`single_signal_table`）: OOS :math:`R^2`、
   Clark–West の t 値、符号タイミング、予測リターンによる多ファクター五分位ソート、単一シグナルのアルファ。

出力（``build``）: ``data/factor_timing/``

- ``ret.pkl``: リターン月 × ファクターの月次 Q5−Q1（行 :math:`t` は月 :math:`t` のリターン）
- ``q5x.pkl``: 同じく Q5 − ユニバース等ウェイト（ロングオンリーの近似）
- ``daily.pkl``: 営業日 × ファクターの日次 Q5−Q1（価格リターン）
- ``daily_q5x.pkl``: 営業日 × ファクターの日次 Q5 − ユニバース EW（ロングオンリーのシグナル用）
- ``chars.pkl``: ``{特性名: スコア月 × ファクター}``（脚の特性のスプレッド、Q5 − Q1）
- ``chars_lo.pkl``: 同じく Q5 − ユニバース（ロングオンリーのシグナル用）
- ``market.pkl``: 日次の市場リターン（``cw_imi``）
- ``meta.csv``: ファクター名、グループ、カテゴリー、期間

Examples:
    パネルを作る（10 分ほど）::

        uv run python scripts/factor_timing.py

    一部のグループだけ::

        uv run python scripts/factor_timing.py --groups core style
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_market_panel import daily_membership, load_panel  # noqa: E402
from build_style_dtw import build_style_scores  # noqa: E402

from alphaeval.io import InputStore  # noqa: E402

logger = logging.getLogger("factor_timing")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_PANEL_DIR = Path("data") / "market_panel_px"
DEFAULT_OUT_DIR = Path("data") / "factor_timing"
DEFAULT_CORE_YAML = Path("data") / "factor" / "core.yaml"
START, END = (
    200712,
    202606,
)  # スコア月（ユニバースが 200 銘柄を超えるのは 2007-12 以降）
TOP, BOTTOM = 0.8, 0.2  # Q5 / Q1 のパーセンタイル境界
MIN_STOCKS = 50  # スコアのある銘柄がこれ未満の月は欠損
MIN_DAYS = 10  # 実現分散に必要な最小営業日数
TRADING_DAYS = 261  # 日次ボラの年率化
ISSUER_12M, REPURCHASER_12M = (
    0.05,
    -0.01,
)  # 12 か月の純発行（対数）による発行者・買戻し者の閾値
ISSUER_36M = 0.10  # 36 か月の純発行の発行者の閾値

#: インド固有（制度・市場構造由来）のファクター。
INDIA_FACTORS: tuple[str, ...] = (
    *(f"cgo/cgo_{m}m" for m in (1, 3, 6, 12, 24, 36, 60)),
    *(
        f"shareholdings/{n}"
        for n in (
            "cmpy_pct", "d12_ff", "d12_foreign", "d12_invst", "d12_promoter", "d3_ff",
            "d3_promoter", "emply_pct", "ff_pct", "foreign_pct", "govt_pct", "invst_pct",
            "promoter_pct",
        )
    ),
)  # fmt: skip

#: 参照用（タイミングの対象ではなく、比較のために同じ定義でリターンを作る）。
REF_FACTORS: tuple[str, ...] = (
    "composite/comp_ew",
    "composite/sleeve_a",
    "composite/sleeve_b",
    "composite/sleeve_d",
    "agnostic/afa_ts",
    "agnostic/afa_ridge",
)

#: 脚の特性。``afa_*`` は agnostic の割安度（Blom、高いほど割安）。
CHAR_NAMES: tuple[str, ...] = (
    "bp",
    "ep",
    "dy",
    "afa_ts",
    "afa_ridge",
    "score",
    "iss12",
    "iss36",
)

#: シグナル → クラス（論文 Table B.1 の分類。``AFA`` は agnostic の割安度で追加したクラス）。
SIGNAL_CLASS: dict[str, str] = {
    **{f"MOM{i}": "MOM" for i in range(1, 9)},
    **{f"MOM{i}": "MOM_sign" for i in range(9, 13)},
    **{f"TSMOM{i}": "TSMOM" for i in range(1, 5)},
    **{f"VOL{i}": "VOL" for i in range(1, 7)},
    **{f"VAL{i}": "VAL" for i in range(1, 7)},
    **{f"AFA{i}": "AFA" for i in range(1, 5)},
    "CS1": "CS",
    "CS2": "CS",
    "REV1": "REV",
    "REV2": "REV",
    **{f"IPS{i}": "IPS" for i in range(1, 4)},
}

#: 単一シグナルのタイミングで、シグナル値をそのままウェイトに使うもの（それ以外は ±2 で打ち切った z をウェイトにする）。
WEIGHT_AS_IS: frozenset[str] = frozenset(
    [*(f"MOM{i}" for i in range(1, 13)), *(f"TSMOM{i}" for i in range(1, 5))]
    + [f"VOL{i}" for i in range(1, 6)]
    + ["REV1", "REV2"]
)


# ---------------------------------------------------------------------------- パネル


def leg_masks(
    score: pd.DataFrame,
    universe: pd.DataFrame,
    top: float = TOP,
    bottom: float = BOTTOM,
    min_stocks: int = MIN_STOCKS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月末ユニバース内の Q5（ロング）/ Q1（ショート）の真偽値を返す。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほどロング）。``universe`` と同じ形にそろえてあること。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値（ユニバースの構成）。
        top (float): ロングのパーセンタイル下限。
        bottom (float): ショートのパーセンタイル上限。
        min_stocks (int): スコアのある銘柄がこれ未満の月は両脚とも空にする。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (ロング, ショート) の真偽値。

    Examples:
        >>> s = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]])
        >>> u = s.notna()
        >>> top, bot = leg_masks(s, u, min_stocks=1)
        >>> top.iloc[0].tolist(), bot.iloc[0].tolist()
        ([False, False, False, False, True], [True, False, False, False, False])
    """
    s = score.where(universe)
    n = s.notna().sum(axis=1)
    p = s.rank(axis=1).sub(0.5).div(n, axis=0)
    ok = (n >= min_stocks).to_numpy()[:, None]
    return (p >= top) & ok, (p < bottom) & ok


def net_issuance(
    shares: pd.DataFrame, price: pd.DataFrame, adj_price: pd.DataFrame, months: int
) -> pd.DataFrame:
    """分割調整済みの純発行 :math:`\\Delta\\log(\\text{shares}\\times P) - \\Delta\\log P^{adj}` を返す。

    発行済株式数 × 非調整株価（＝浮動株調整前の時価総額）の変化から、調整済み株価の変化を差し引く。
    株式分割・無償増資は両方に同じだけ現れて相殺される。

    Args:
        shares (pd.DataFrame): 月末 × 銘柄の発行済株式数。
        price (pd.DataFrame): 月末 × 銘柄の非調整株価。
        adj_price (pd.DataFrame): 月末 × 銘柄の分割調整済み株価。
        months (int): 変化を測る月数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の純発行（対数）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> sh = pd.DataFrame({"A": [10.0, 20.0, 22.0]}, index=idx)  # 1 か月目に 2:1 分割、2 か月目に 10% 発行
        >>> px = pd.DataFrame({"A": [100.0, 50.0, 50.0]}, index=idx)
        >>> adj = pd.DataFrame({"A": [50.0, 50.0, 50.0]}, index=idx)
        >>> net_issuance(sh, px, adj, 1)["A"].round(4).tolist()
        [nan, 0.0, 0.0953]
    """
    mcap = np.log((shares * price).where((shares > 0) & (price > 0)))
    lp = np.log(adj_price.where(adj_price > 0))
    return (mcap - mcap.shift(months)) - (lp - lp.shift(months))


def month_end_values(daily: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """日次の値の各月最終営業日の値（月末の暦日ラベル）を返す。

    Args:
        daily (pd.DataFrame): 営業日 × 銘柄。
        months (pd.DatetimeIndex): 月末の暦日。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> d = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"]))
        >>> month_end_values(d, pd.to_datetime(["2020-01-31", "2020-02-29"]))["A"].tolist()
        [2.0, 3.0]
    """
    out = daily.groupby(daily.index.to_period("M")).last()
    out.index = out.index.to_timestamp(how="end").normalize()
    return out.reindex(months)


def _leg_mean(x: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    return x.where(mask).mean(axis=1)


def _leg_median(x: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    return x.where(mask).median(axis=1)


def leg_characteristics(
    score: pd.DataFrame,
    top: pd.DataFrame,
    bot: pd.DataFrame,
    stock_chars: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
) -> dict[str, pd.Series]:
    """ロング脚とショート脚の特性のスプレッド（月末 :math:`t`）を返す。

    | キー | 定義 |
    | --- | --- |
    | ``bp`` | :math:`\\log(\\mathrm{med}\\,BP_{L} / \\mathrm{med}\\,BP_{S})` |
    | ``ep`` | :math:`\\mathrm{med}\\,EP_{L} - \\mathrm{med}\\,EP_{S}`（赤字を含むので差） |
    | ``dy`` | 配当利回り（%）の平均の差 |
    | ``afa_ts`` / ``afa_ridge`` | agnostic の割安度（Blom）の平均の差。高いほどロング側が割安 |
    | ``score`` | 自身のスコアの平均の差 / ユニバース内の標準偏差（特性スプレッド） |
    | ``iss12`` | 発行者の割合の差 − 買戻し者の割合の差（12 か月の純発行） |
    | ``iss36`` | 発行者の割合の差（36 か月の純発行） |

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        top (pd.DataFrame): ロング脚の真偽値。
        bot (pd.DataFrame): ショート脚の真偽値。
        stock_chars (Mapping[str, pd.DataFrame]): ``bp`` / ``ep`` / ``dy`` / ``afa_ts`` / ``afa_ridge`` /
            ``ni12`` / ``ni36``（月末 × 銘柄、``score`` と同じ形）。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。

    Returns:
        dict[str, pd.Series]: 特性名 → 月末の系列。
    """
    out: dict[str, pd.Series] = {}
    bp = stock_chars["bp"]
    out["bp"] = np.log(_leg_median(bp, top) / _leg_median(bp, bot))
    out["ep"] = _leg_median(stock_chars["ep"], top) - _leg_median(
        stock_chars["ep"], bot
    )
    out["dy"] = _leg_mean(stock_chars["dy"], top) - _leg_mean(stock_chars["dy"], bot)
    for k in ("afa_ts", "afa_ridge"):
        out[k] = _leg_mean(stock_chars[k], top) - _leg_mean(stock_chars[k], bot)
    s = score.where(universe)
    out["score"] = (_leg_mean(s, top) - _leg_mean(s, bot)) / s.std(axis=1)
    ni12, ni36 = stock_chars["ni12"], stock_chars["ni36"]
    iss = (ni12 > ISSUER_12M).astype(float).where(ni12.notna())
    rep = (ni12 < REPURCHASER_12M).astype(float).where(ni12.notna())
    out["iss12"] = (_leg_mean(iss, top) - _leg_mean(iss, bot)) - (
        _leg_mean(rep, top) - _leg_mean(rep, bot)
    )
    iss3 = (ni36 > ISSUER_36M).astype(float).where(ni36.notna())
    out["iss36"] = _leg_mean(iss3, top) - _leg_mean(iss3, bot)
    ok = top.any(axis=1)
    return {k: v.where(ok) for k, v in out.items()}


def factor_returns(
    top: pd.DataFrame,
    bot: pd.DataFrame,
    fwd: pd.DataFrame,
    universe: pd.DataFrame,
    ret_d: pd.DataFrame,
    univ_daily: pd.Series | None = None,
) -> dict[str, pd.Series]:
    """月次 Q5−Q1、Q5 − ユニバース EW（リターン月のラベル）と日次の同じ 2 本を返す。

    Args:
        top (pd.DataFrame): 月末 × 銘柄のロング脚。
        bot (pd.DataFrame): 月末 × 銘柄のショート脚。
        fwd (pd.DataFrame): 月末 × 銘柄の翌月リターン（行 :math:`t` = 月 :math:`t+1` のリターン）。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        univ_daily (pd.Series | None): 営業日のユニバース等ウェイトのリターン（省略時は ``universe`` から計算）。

    Returns:
        dict[str, pd.Series]: ``ls`` / ``q5x``（リターン月 × 1）と ``daily`` / ``daily_q5x``（営業日 × 1）。
    """
    ok = top.any(axis=1)
    r5 = fwd.where(top).mean(axis=1)
    r1 = fwd.where(bot).mean(axis=1)
    ru = fwd.where(universe).mean(axis=1)
    td = daily_membership(top.astype(float).where(top), ret_d.index).notna()
    bd = daily_membership(bot.astype(float).where(bot), ret_d.index).notna()
    if univ_daily is None:
        univ_daily = universe_daily_return(universe, ret_d)
    d5 = ret_d.where(td).mean(axis=1)
    d = d5 - ret_d.where(bd).mean(axis=1)

    def to_return_month(s: pd.Series) -> pd.Series:
        s = s.where(ok).copy()
        s.index = s.index + pd.offsets.MonthEnd(1)
        return s

    return {
        "ls": to_return_month(r5 - r1),
        "q5x": to_return_month(r5 - ru),
        "daily": d.where(td.any(axis=1) & bd.any(axis=1)),
        "daily_q5x": (d5 - univ_daily).where(td.any(axis=1)),
    }


def universe_daily_return(universe: pd.DataFrame, ret_d: pd.DataFrame) -> pd.Series:
    """月末ユニバースを翌月の各営業日に固定した等ウェイトの日次リターン。

    Args:
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。

    Returns:
        pd.Series: 営業日のリターン。
    """
    ud = daily_membership(universe.astype(float).where(universe), ret_d.index).notna()
    return ret_d.where(ud).mean(axis=1)


def core_categories(core_yaml: Path) -> dict[str, str]:
    """``core.yaml`` からファクター → スタイルの対応を作る（どのスタイルにも属さないものは ``-``）。

    Args:
        core_yaml (Path): ``data/factor/core.yaml``。

    Returns:
        dict[str, str]: 小文字のファクター名 → スタイル名。
    """
    with open(core_yaml) as f:
        spec = yaml.safe_load(f)
    return {m.lower(): style for style, members in spec.items() for m in members}


def alt_category(name: str) -> str:
    """``alt/{id}_{name}`` の id からカテゴリーを返す。

    Args:
        name (str): ``alt/`` 以下のディレクトリ名（``{id}_{name}``）。

    Returns:
        str: ``alt_review`` / ``alt_controversy`` / ``alt_esg`` / ``alt_revision`` / ``alt_tvl``。

    Examples:
        >>> alt_category("11_controversy_score_ms"), alt_category("400_tvl")
        ('alt_controversy', 'alt_tvl')
    """
    fid = int(name.split("_", 1)[0])
    if fid < 10:
        return "alt_review"
    if fid < 20:
        return "alt_controversy"
    if fid < 100:
        return "alt_revision"
    if fid < 400:
        return "alt_esg"
    return "alt_tvl"


def factor_specs(
    store: InputStore, groups: Sequence[str], core_yaml: Path
) -> pd.DataFrame:
    """対象ファクターの一覧（名前・グループ・カテゴリー）を返す。

    Args:
        store (InputStore): 入力ストア。
        groups (Sequence[str]): ``core`` / ``alt`` / ``india`` / ``style`` / ``ref`` のうち使うもの。
        core_yaml (Path): ``core.yaml``。

    Returns:
        pd.DataFrame: 列 ``name``（``group/score``）, ``group``, ``category``。
    """
    alphas = store.list_alphas()
    cats = core_categories(core_yaml)
    rows: list[dict[str, str]] = []
    if "core" in groups:
        for a in sorted(x for x in alphas if x.startswith("core/")):
            rows.append(
                {"name": a, "group": "core", "category": cats.get(a.split("/")[1], "-")}
            )
    if "alt" in groups:
        for a in sorted(x for x in alphas if x.startswith("alt/")):
            rows.append(
                {"name": a, "group": "alt", "category": alt_category(a.split("/")[1])}
            )
    if "india" in groups:
        for a in INDIA_FACTORS:
            rows.append({"name": a, "group": "india", "category": a.split("/")[0]})
    if "style" in groups:
        for s in (
            "Stock Value", "Flow Value", "Profitability", "Growth", "Shareholder Return",
            "Momentum", "Volatility", "Financial Quality", "Size",
        ):  # fmt: skip
            rows.append({"name": f"style/{s}", "group": "style", "category": s})
    if "ref" in groups:
        for a in REF_FACTORS:
            rows.append({"name": a, "group": "ref", "category": a.split("/")[0]})
    return pd.DataFrame(rows)


def build_factor_panel(
    specs: pd.DataFrame,
    load_score: Callable[[str], pd.DataFrame],
    universe: pd.DataFrame,
    fwd: pd.DataFrame,
    ret_d: pd.DataFrame,
    stock_chars: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    """全ファクターの月次・日次ロングショートと脚の特性を作る。

    Args:
        specs (pd.DataFrame): :func:`factor_specs` の出力。
        load_score (Callable[[str], pd.DataFrame]): ファクター名 → 月末 × 銘柄のスコア
            （``universe`` と同じ形にそろえたもの）。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。
        fwd (pd.DataFrame): 月末 × 銘柄の翌月リターン。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        stock_chars (Mapping[str, pd.DataFrame]): :func:`leg_characteristics` の銘柄特性。

    Returns:
        dict[str, object]: ``ret`` / ``q5x`` / ``daily`` / ``daily_q5x``（DataFrame）、
            ``chars``（Q5 − Q1 の特性名 → DataFrame）、``chars_lo``（Q5 − ユニバースの特性名 → DataFrame）。
    """
    ls, q5x, daily, daily_q5x = {}, {}, {}, {}
    chars: dict[str, dict[str, pd.Series]] = {k: {} for k in CHAR_NAMES}
    chars_lo: dict[str, dict[str, pd.Series]] = {k: {} for k in CHAR_NAMES}
    univ_daily = universe_daily_return(universe, ret_d)
    for i, name in enumerate(specs["name"]):
        score = load_score(name)
        top, bot = leg_masks(score, universe)
        r = factor_returns(top, bot, fwd, universe, ret_d, univ_daily)
        ls[name], q5x[name], daily[name] = r["ls"], r["q5x"], r["daily"]
        daily_q5x[name] = r["daily_q5x"]
        for k, v in leg_characteristics(score, top, bot, stock_chars, universe).items():
            chars[k][name] = v
        ok = top.any(axis=1).to_numpy()[:, None]
        lo = leg_characteristics(score, top, universe & ok, stock_chars, universe)
        for k, v in lo.items():
            chars_lo[k][name] = v
        if (i + 1) % 20 == 0:
            logger.info("%d / %d ファクター", i + 1, len(specs))
    return {
        "ret": pd.DataFrame(ls),
        "q5x": pd.DataFrame(q5x),
        "daily": pd.DataFrame(daily),
        "daily_q5x": pd.DataFrame(daily_q5x),
        "chars": {k: pd.DataFrame(v) for k, v in chars.items()},
        "chars_lo": {k: pd.DataFrame(v) for k, v in chars_lo.items()},
    }


def build(
    input_root: Path,
    panel_dir: Path,
    out_dir: Path,
    groups: Sequence[str],
    core_yaml: Path = DEFAULT_CORE_YAML,
    start: int = START,
    end: int = END,
    negate: bool = True,
) -> None:
    """パネルを作って ``out_dir`` に保存する。

    ``negate`` のとき、``core`` / ``alt`` / ``india`` の各ファクターの向きを反転した版（名前の先頭に ``-``）も作る。
    Q5−Q1 は符号が反転するだけだが、ロングオンリーの Q5 − ユニバース（反転版では元の Q1 − ユニバース）は別の系列になる。

    Args:
        input_root (Path): ``input/msci_india_imi``。
        panel_dir (Path): 共有パネル（``data/market_panel_px``）。
        out_dir (Path): 出力先。
        groups (Sequence[str]): 使うファクターのグループ。
        core_yaml (Path): ``core.yaml``。
        start (int): 開始スコア月（YYYYMM）。
        end (int): 終了スコア月（YYYYMM）。
        negate (bool): 向きを反転した版も作るか。
    """
    store = InputStore(input_root)
    univ_w = store.universe(start, end)
    months, cols = univ_w.index, univ_w.columns
    univ = univ_w.notna()
    panel = load_panel(panel_dir, fields=("ret", "close"))
    fwd = panel.monthly["drtn"].shift(-1).reindex(index=months, columns=cols)
    first_day = months[0] + pd.Timedelta(days=1)
    ret_d = panel.daily["ret"].loc[first_day:].reindex(columns=cols)

    def mon(df: pd.DataFrame) -> pd.DataFrame:
        return df.reindex(index=months, columns=cols)

    pbr, per = panel.monthly["pbr"], panel.monthly["per"]
    s_start = int((months[0] - pd.DateOffset(months=40)).strftime("%Y%m"))
    shares = store.alpha("attributes/shares", s_start, end)
    price = store.alpha("attributes/price", s_start, end)
    adj = month_end_values(panel.daily["close"], shares.index).reindex(
        columns=shares.columns
    )
    shares, price = shares.reindex(adj.index), price.reindex(adj.index)
    stock_chars = {
        "bp": mon(1.0 / pbr.where((pbr > 0) & (pbr <= 1000))),
        "ep": mon((1.0 / per.where(per.abs() >= 1)).clip(-1, 1)),
        "dy": mon(panel.monthly["dy"].where(lambda x: (x >= 0) & (x <= 50))),
        "afa_ts": mon(store.alpha("agnostic/afa_ts", start, end)),
        "afa_ridge": mon(store.alpha("agnostic/afa_ridge", start, end)),
        "ni12": mon(net_issuance(shares, price, adj, 12)),
        "ni36": mon(net_issuance(shares, price, adj, 36)),
    }
    del panel

    specs = factor_specs(store, groups, core_yaml)
    specs["negated"] = False
    if negate:
        neg = specs[specs["group"].isin(["core", "alt", "india"])].copy()
        neg["name"] = "-" + neg["name"]
        neg["negated"] = True
        specs = pd.concat([specs, neg], ignore_index=True)
    style_scores: dict[str, pd.DataFrame] = {}
    if "style" in groups:
        style_scores = build_style_scores(store, univ_w)

    def load_score(name: str) -> pd.DataFrame:
        if name.startswith("-"):
            return -load_score(name[1:])
        if name.startswith("style/"):
            return style_scores[name.split("/", 1)[1]].reindex(
                index=months, columns=cols
            )
        return mon(store.alpha(name, start, end))

    res = build_factor_panel(specs, load_score, univ, fwd, ret_d, stock_chars)
    out_dir.mkdir(parents=True, exist_ok=True)
    res["ret"].to_pickle(out_dir / "ret.pkl")
    res["q5x"].to_pickle(out_dir / "q5x.pkl")
    res["daily"].astype("float32").to_pickle(out_dir / "daily.pkl")
    res["daily_q5x"].astype("float32").to_pickle(out_dir / "daily_q5x.pkl")
    pd.to_pickle(res["chars"], out_dir / "chars.pkl")
    pd.to_pickle(res["chars_lo"], out_dir / "chars_lo.pkl")
    mkt = load_panel(panel_dir, fields=()).daily_index["cw_imi"]
    mkt.loc[first_day:].to_pickle(out_dir / "market.pkl")
    ret = res["ret"]
    specs["first"] = [ret[n].first_valid_index() for n in specs["name"]]
    specs["last"] = [ret[n].last_valid_index() for n in specs["name"]]
    specs["n_months"] = [int(ret[n].count()) for n in specs["name"]]
    specs.to_csv(out_dir / "meta.csv", index=False)
    logger.info("保存: %s（%d ファクター）", out_dir, len(specs))


def load_factor_panel(out_dir: str | Path = DEFAULT_OUT_DIR) -> dict[str, object]:
    """:func:`build` の出力を読む。

    Args:
        out_dir (str | Path): 出力先（ノートブックからは ``../../data/factor_timing``）。

    Returns:
        dict[str, object]: ``ret`` / ``q5x`` / ``daily`` / ``daily_q5x`` / ``chars`` / ``chars_lo`` /
            ``market`` / ``meta``。

    Examples:
        >>> p = load_factor_panel("../../data/factor_timing")  # doctest: +SKIP
    """
    d = Path(out_dir)
    return {
        "ret": pd.read_pickle(d / "ret.pkl"),
        "q5x": pd.read_pickle(d / "q5x.pkl"),
        "daily": pd.read_pickle(d / "daily.pkl").astype("float64"),
        "daily_q5x": pd.read_pickle(d / "daily_q5x.pkl").astype("float64"),
        "chars": pd.read_pickle(d / "chars.pkl"),
        "chars_lo": pd.read_pickle(d / "chars_lo.pkl"),
        "market": pd.read_pickle(d / "market.pkl"),
        "meta": pd.read_csv(d / "meta.csv", parse_dates=["first", "last"]),
    }


# ---------------------------------------------------------------------------- シグナル


def expanding_z(x: pd.DataFrame, min_periods: int = 36) -> pd.DataFrame:
    """拡大窓の平均・標準偏差で標準化する（:math:`t` 時点の値を含む）。

    Args:
        x (pd.DataFrame): 月 × ファクター。
        min_periods (int): 最小の観測数。

    Returns:
        pd.DataFrame: 同じ形の z。

    Examples:
        >>> x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        >>> expanding_z(x, 2)["a"].round(3).tolist()
        [nan, 0.707, 1.0]
    """
    m = x.expanding(min_periods).mean()
    s = x.expanding(min_periods).std()
    return (x - m) / s


def rolling_z(x: pd.DataFrame, window: int = 60, min_periods: int = 36) -> pd.DataFrame:
    """移動窓の平均・標準偏差で標準化する（:math:`t` 時点の値を含む）。

    Args:
        x (pd.DataFrame): 月 × ファクター。
        window (int): 窓の長さ（月）。
        min_periods (int): 最小の観測数。

    Returns:
        pd.DataFrame: 同じ形の z。
    """
    m = x.rolling(window, min_periods=min_periods).mean()
    s = x.rolling(window, min_periods=min_periods).std()
    return (x - m) / s


def momentum_signals(ret: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """モメンタム系のシグナル（MOM1–12）。

    - MOM1–6（Gupta–Kelly）: 過去 :math:`n=1,3,6,12,36,60` か月の平均（年率）/ 月次ボラ（年率）を ±2 で打ち切り。
      ボラは :math:`n\\le12` で直近 36 か月（最低 24）、:math:`n\\ge36` で直近 60 か月（最低 36。論文は 10 年）。
    - MOM7: :math:`t-11..t-1`（直近 1 か月を除く）、MOM8: :math:`t-59..t-12`。
    - MOM9–12（Ehsani–Linnainmaa）: 過去 :math:`n=1,3,6,12` か月の和の符号。

    Args:
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 月 × ファクター。

    Examples:
        >>> r = pd.DataFrame({"a": [0.01, -0.02, 0.03]})
        >>> momentum_signals(r)["MOM9"]["a"].tolist()
        [1.0, -1.0, 1.0]
    """
    vol36 = ret.rolling(36, min_periods=24).std() * np.sqrt(12)
    vol60 = ret.rolling(60, min_periods=36).std() * np.sqrt(12)
    out: dict[str, pd.DataFrame] = {}
    for i, n in enumerate((1, 3, 6, 12, 36, 60), start=1):
        m = ret.rolling(n, min_periods=n).mean() * 12
        out[f"MOM{i}"] = (m / (vol36 if n <= 12 else vol60)).clip(-2, 2)
    m7 = ret.shift(1).rolling(11, min_periods=11).mean() * 12
    out["MOM7"] = (m7 / vol36).clip(-2, 2)
    m8 = ret.shift(12).rolling(48, min_periods=48).mean() * 12
    out["MOM8"] = (m8 / vol60).clip(-2, 2)
    for i, n in enumerate((1, 3, 6, 12), start=9):
        out[f"MOM{i}"] = np.sign(ret.rolling(n, min_periods=n).sum())
    return out


def monthly_realized(
    daily: pd.DataFrame, months: pd.DatetimeIndex, min_days: int = MIN_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月ごとの実現分散（日次リターンの二乗和）と営業日数を返す。

    Args:
        daily (pd.DataFrame): 営業日 × ファクターの日次リターン。
        months (pd.DatetimeIndex): 月末の暦日。
        min_days (int): 営業日数がこれ未満の月は欠損。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (実現分散, 営業日数)。
    """
    g = daily.groupby(daily.index.to_period("M"))
    rv, nd = (daily**2).groupby(daily.index.to_period("M")).sum(min_count=1), g.count()
    rv.index = rv.index.to_timestamp(how="end").normalize()
    nd.index = rv.index
    rv = rv.where(nd >= min_days)
    return rv.reindex(months), nd.reindex(months)


def ar1_log_forecast(x: pd.DataFrame, min_periods: int = 24) -> pd.DataFrame:
    """:math:`\\log x` の AR(1) を拡大窓で推定し、1 期先の :math:`\\exp(\\widehat{\\log x}_{t+1})` を返す。

    Args:
        x (pd.DataFrame): 月 × ファクターの正の系列（実現分散）。
        min_periods (int): 推定に使うペアの最小数。

    Returns:
        pd.DataFrame: 行 :math:`t` に :math:`t` までの情報で作った :math:`t+1` の予測。

    Examples:
        >>> x = pd.DataFrame({"a": np.exp(np.arange(30) * 0.1)})
        >>> float(np.log(ar1_log_forecast(x, 5)["a"].iloc[-1]).round(3))
        3.0
    """
    y = np.log(x.where(x > 0))
    xl = y.shift(1)
    ok = y.notna() & xl.notna()
    yy, xx = y.where(ok), xl.where(ok)
    n = ok.cumsum()
    sx, sy = xx.fillna(0).cumsum(), yy.fillna(0).cumsum()
    sxx, sxy = (xx**2).fillna(0).cumsum(), (xx * yy).fillna(0).cumsum()
    b = (sxy - sx * sy / n) / (sxx - sx**2 / n)
    a = (sy - b * sx) / n
    f = a + b * y
    return np.exp(f.where(n >= min_periods))


def volatility_signals(
    ret: pd.DataFrame, daily: pd.DataFrame, market: pd.Series
) -> dict[str, pd.DataFrame]:
    """ボラティリティ系のシグナル（VOL1–6）と TSMOM1–4。

    - VOL1（Moreira–Muir）: :math:`\\overline{RV}_{\\le t} / RV_t`。VOL2 は標準偏差版。
      VOL3 は :math:`\\log RV` の AR(1) 予測で割る。VOL4 は営業日数で補正した RV（:math:`RV\\cdot21/n`）。
    - VOL5: 市場（``cw_imi``）の RV の逆数（過去平均で基準化）。全ファクター共通。
    - VOL6: 市場の実現ボラの水準（拡大窓 z。VIX の代わり）。全ファクター共通。論文の VOL7（SKEW）は作れないので無い。
    - TSMOM1–4（Moskowitz–Ooi–Pedersen）: :math:`\\mathrm{sign}(r_{t-n+1:t})\\cdot0.40/\\hat\\sigma^{EWMA}_t`
      （日次の指数加重、重心 60 日、年率）。:math:`n=1,3,6,12`。

    Args:
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン。
        daily (pd.DataFrame): 営業日 × ファクターの日次リターン。
        market (pd.Series): 営業日の市場リターン。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 月 × ファクター。
    """
    months = ret.index
    rv, nd = monthly_realized(daily, months)
    rv = rv.reindex(columns=ret.columns)
    nd = nd.reindex(columns=ret.columns)
    out: dict[str, pd.DataFrame] = {}
    out["VOL1"] = rv.expanding(12).mean() / rv
    sd = np.sqrt(rv)
    out["VOL2"] = sd.expanding(12).mean() / sd
    out["VOL3"] = rv.expanding(12).mean() / ar1_log_forecast(rv)
    rv4 = rv * 21.0 / nd
    out["VOL4"] = rv4.expanding(12).mean() / rv4
    mrv, _ = monthly_realized(market.to_frame("m"), months)
    m = mrv["m"]
    w5 = m.expanding(12).mean() / m
    out["VOL5"] = pd.DataFrame(
        np.repeat(w5.to_numpy()[:, None], ret.shape[1], axis=1),
        index=months,
        columns=ret.columns,
    )
    z6 = expanding_z(np.sqrt(m * 12).to_frame("m"), 24)["m"]
    out["VOL6"] = pd.DataFrame(
        np.repeat(z6.to_numpy()[:, None], ret.shape[1], axis=1),
        index=months,
        columns=ret.columns,
    )
    ew = daily.ewm(com=60, min_periods=60).std() * np.sqrt(TRADING_DAYS)
    ew = month_end_values(ew, months).reindex(columns=ret.columns)
    for i, n in enumerate((1, 3, 6, 12), start=1):
        sgn = np.sign(ret.rolling(n, min_periods=n).sum())
        out[f"TSMOM{i}"] = sgn * 0.40 / ew
    return out


def spread_signals(chars: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """脚の特性のスプレッドから作るシグナル（VAL1–6、AFA1–4、CS1–2、IPS1–3）。

    特性は月末 :math:`t` のスコア月ラベル。リターン月のラベルに合わせるため呼び出し側で
    同じ月末に並べる（スコア月 :math:`t` の特性 → 月 :math:`t+1` のリターンを予測）。

    | シグナル | 特性 | 標準化 |
    | --- | --- | --- |
    | VAL1 / VAL2 | B/P | 拡大窓 / 60 か月 |
    | VAL3 / VAL4 | E/P | 拡大窓 / 60 か月 |
    | VAL5 / VAL6 | 配当利回り | 拡大窓 / 60 か月 |
    | AFA1 / AFA2 | agnostic（Theil–Sen） | 拡大窓 / 60 か月 |
    | AFA3 / AFA4 | agnostic（Ridge） | 拡大窓 / 60 か月 |
    | CS1 / CS2 | 自身のスコア | 拡大窓 / 60 か月 |
    | IPS1 / IPS2 | 発行 − 買戻し（12 か月） | 拡大窓 / 60 か月 |
    | IPS3 | 発行（36 か月） | 拡大窓 |

    Args:
        chars (Mapping[str, pd.DataFrame]): :func:`build_factor_panel` の ``chars``。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 月 × ファクター。
    """
    pairs = {
        "VAL1": ("bp", "exp"),
        "VAL2": ("bp", "roll"),
        "VAL3": ("ep", "exp"),
        "VAL4": ("ep", "roll"),
        "VAL5": ("dy", "exp"),
        "VAL6": ("dy", "roll"),
        "AFA1": ("afa_ts", "exp"),
        "AFA2": ("afa_ts", "roll"),
        "AFA3": ("afa_ridge", "exp"),
        "AFA4": ("afa_ridge", "roll"),
        "CS1": ("score", "exp"),
        "CS2": ("score", "roll"),
        "IPS1": ("iss12", "exp"),
        "IPS2": ("iss12", "roll"),
        "IPS3": ("iss36", "exp"),
    }
    out: dict[str, pd.DataFrame] = {}
    for name, (c, how) in pairs.items():
        x = chars[c]
        out[name] = expanding_z(x) if how == "exp" else rolling_z(x)
    return out


def reversal_signals(ret: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """リバーサル（REV1: 1 − 過去 60 か月の年率平均、REV2: 36 か月。論文は 60 / 120 か月）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 月 × ファクター。
    """
    return {
        "REV1": 1 - ret.rolling(60, min_periods=60).mean() * 12,
        "REV2": 1 - ret.rolling(36, min_periods=36).mean() * 12,
    }


def build_signals(
    ret: pd.DataFrame,
    daily: pd.DataFrame,
    chars: Mapping[str, pd.DataFrame],
    market: pd.Series,
) -> dict[str, pd.DataFrame]:
    """39 本のタイミングシグナルを作る（行 :math:`t` は月末 :math:`t` までの情報）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン（行 :math:`t` は月 :math:`t` のリターン）。
        daily (pd.DataFrame): 営業日 × ファクターの日次リターン。
        chars (Mapping[str, pd.DataFrame]): スコア月 × ファクターの脚の特性。
        market (pd.Series): 営業日の市場リターン。

    Returns:
        dict[str, pd.DataFrame]: シグナル名（:data:`SIGNAL_CLASS` の順）→ 月 × ファクター。
            予測対象は ``ret.shift(-1)``（月 :math:`t+1` のリターン）。
    """
    chars_m = {
        k: v.reindex(index=ret.index, columns=ret.columns) for k, v in chars.items()
    }
    sig = {
        **momentum_signals(ret),
        **volatility_signals(ret, daily.reindex(columns=ret.columns), market),
        **spread_signals(chars_m),
        **reversal_signals(ret),
    }
    out = {}
    for k in SIGNAL_CLASS:
        s = sig[k].replace([np.inf, -np.inf], np.nan)
        out[k] = s.where(ret.notna())  # その月にファクターが無ければ欠損
    return out


def signal_weights(signals: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """単一シグナルのタイミングに使うウェイト :math:`w^j_{i,t}` を返す。

    モメンタム・TSMOM・VOL1–5・REV はシグナルの値そのもの、それ以外（水準の z）は ±2 で打ち切った z。

    Args:
        signals (Mapping[str, pd.DataFrame]): :func:`build_signals` の出力。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 月 × ファクター。
    """
    return {k: (v if k in WEIGHT_AS_IS else v.clip(-2, 2)) for k, v in signals.items()}


# ---------------------------------------------------------------------------- PLS


def pls1_coefficients(X: np.ndarray, y: np.ndarray, n_components: int) -> np.ndarray:
    """単変量 :math:`y` の PLS（NIPALS）の回帰係数 :math:`\\hat\\beta` を返す（:math:`X, y` は中心化済み）。

    第 1 成分のウェイトは :math:`X'y/\\lVert X'y\\rVert`（各シグナルと :math:`y` の共分散に比例）。
    :math:`\\hat\\beta = W(P'W)^{-1}q`。

    Args:
        X (np.ndarray): :math:`T\\times J` の中心化済みシグナル。
        y (np.ndarray): 長さ :math:`T` の中心化済み目的変数。
        n_components (int): 成分数 :math:`k`。

    Returns:
        np.ndarray: 長さ :math:`J` の係数。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(200, 3)); X -= X.mean(0)
        >>> y = X @ np.array([1.0, 0.5, 0.0]); y -= y.mean()
        >>> (pls1_coefficients(X, y, 3).round(6) + 0.0).tolist()
        [1.0, 0.5, 0.0]
    """
    Xk, yk = X.copy(), y.copy()
    J = X.shape[1]
    W = np.zeros((J, n_components))
    P = np.zeros((J, n_components))
    q = np.zeros(n_components)
    k_used = 0
    for k in range(n_components):
        w = Xk.T @ yk
        nw = np.linalg.norm(w)
        if nw < 1e-14:
            break
        w /= nw
        t = Xk @ w
        tt = t @ t
        if tt < 1e-14:
            break
        p = Xk.T @ t / tt
        q[k] = yk @ t / tt
        Xk = Xk - np.outer(t, p)
        yk = yk - q[k] * t
        W[:, k], P[:, k] = w, p
        k_used = k + 1
    if k_used == 0:
        return np.zeros(J)
    W, P, q = W[:, :k_used], P[:, :k_used], q[:k_used]
    return W @ np.linalg.solve(P.T @ W, q)


def fit_predict_pls(
    X: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    n_components: int = 1,
    standardize: bool = True,
    min_coverage: float = 0.5,
    clip_z: float | None = 4.0,
) -> tuple[float, np.ndarray]:
    """PLS を学習データで推定し、新しい観測の予測を返す。

    学習期間の非欠損率が ``min_coverage`` 未満、または分散 0 のシグナルは使わない。残りの欠損は学習期間の平均で埋める
    （中心化後は 0、つまりその月の予測に寄与しない）。

    Args:
        X (np.ndarray): :math:`T\\times J` の学習用シグナル（NaN 可）。
        y (np.ndarray): 長さ :math:`T` の目的変数（NaN 不可）。
        x_new (np.ndarray): 長さ :math:`J` の予測時点のシグナル（NaN 可）。
        n_components (int): 成分数。
        standardize (bool): 学習期間の標準偏差でシグナルを割るか（False なら論文どおり共分散ベースでスケールに依存）。
        min_coverage (float): シグナルを使う最小の非欠損率。
        clip_z (float | None): 標準化したシグナル（学習・予測時点とも）を ±``clip_z`` で打ち切る
            （``standardize`` のときだけ。学習期間に分散の小さいシグナルが予測時点で桁外れになるのを防ぐ）。

    Returns:
        tuple[float, np.ndarray]: (予測値, 長さ :math:`J` の第 1 成分のウェイト。使わないシグナルは NaN)。
    """
    J = X.shape[1]
    cov = np.isfinite(X).mean(axis=0)
    mu = np.nanmean(np.where(cov[None, :] > 0, X, 0.0), axis=0)
    sd = np.nanstd(np.where(cov[None, :] > 0, X, 0.0), axis=0)
    use = (cov >= min_coverage) & (sd > 1e-12)
    w1 = np.full(J, np.nan)
    ybar = float(y.mean())
    if not use.any():
        return ybar, w1
    Xu = X[:, use]
    Xc = np.where(np.isfinite(Xu), Xu - mu[use], 0.0)
    xn = np.where(np.isfinite(x_new[use]), x_new[use] - mu[use], 0.0)
    if standardize:
        Xc = Xc / sd[use]
        xn = xn / sd[use]
        if clip_z is not None:
            Xc = np.clip(Xc, -clip_z, clip_z)
            mc = Xc.mean(axis=0)
            Xc = Xc - mc
            xn = np.clip(xn, -clip_z, clip_z) - mc
    yc = y - ybar
    beta = pls1_coefficients(Xc, yc, n_components)
    v = Xc.T @ yc
    nv = np.linalg.norm(v)
    w1[use] = v / nv if nv > 0 else 0.0
    return ybar + float(xn @ beta), w1


def stack_signals(
    signals: Mapping[str, pd.DataFrame], names: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """シグナルを (月, ファクター, シグナル) の 3 次元配列に積む。

    Args:
        signals (Mapping[str, pd.DataFrame]): シグナル名 → 月 × ファクター（同じ形）。
        names (Sequence[str] | None): 使うシグナル（省略時は全部）。

    Returns:
        tuple[np.ndarray, list[str]]: (配列, シグナル名)。
    """
    names = list(names) if names is not None else list(signals)
    return np.stack([signals[k].to_numpy(dtype=float) for k in names], axis=2), names


def expanding_forecasts(
    signals: Mapping[str, pd.DataFrame],
    ret: pd.DataFrame,
    n_components: int = 1,
    standardize: bool = True,
    oos_start: pd.Timestamp | str | None = "2012-12-31",
    min_train: int = 60,
    signal_names: Sequence[str] | None = None,
    return_loadings: bool = False,
    clip_z: float | None = 4.0,
) -> dict[str, pd.DataFrame]:
    """ファクターごとの PLS を拡大窓で推定し、1 か月先のリターンを予測する。

    月末 :math:`t` の予測には、:math:`s\\le t-1` のペア（シグナル :math:`s`、リターン :math:`s+1`）だけを使う。

    Args:
        signals (Mapping[str, pd.DataFrame]): :func:`build_signals` の出力。
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン。
        n_components (int): PLS の成分数。
        standardize (bool): シグナルを学習期間の標準偏差で割るか。
        oos_start (pd.Timestamp | str | None): 最初に予測を作る月末（この月の予測 → 翌月のリターン）。
            ``None`` なら論文どおり各ファクターの標本の前半で初期推定する。
        min_train (int): 学習ペアの最小数。
        signal_names (Sequence[str] | None): 使うシグナル（省略時は全部）。
        return_loadings (bool): 第 1 成分のウェイトも返すか。
        clip_z (float | None): 標準化したシグナルの打ち切り（:func:`fit_predict_pls`）。

    Returns:
        dict[str, pd.DataFrame]: ``forecast``（月 :math:`t` × ファクター、:math:`f_{t+1}` の予測）、
            ``hist_mean``（同じ月の拡大窓平均）、``loadings``（``return_loadings`` のとき。
            MultiIndex (月, ファクター) × シグナル）。
    """
    A, names = stack_signals(signals, signal_names)
    target = ret.shift(-1).to_numpy(dtype=float)
    months = ret.index
    T, N, _ = A.shape
    fc = np.full((T, N), np.nan)
    hm = np.full((T, N), np.nan)
    loads: dict[tuple[pd.Timestamp, str], np.ndarray] = {}
    start_pos = (
        0 if oos_start is None else int(months.searchsorted(pd.Timestamp(oos_start)))
    )
    for i in range(N):
        y_all = target[:, i]
        avail = np.flatnonzero(
            np.isfinite(y_all) & np.isfinite(ret.iloc[:, i].to_numpy())
        )
        if len(avail) < min_train + 1:
            continue
        if oos_start is None:
            first = avail[max(min_train, len(avail) // 2)]
        else:
            first = max(start_pos, avail[min_train])
        for t in range(first, T):
            if not np.isfinite(ret.iat[t, i]):
                continue
            tr = avail[avail < t]
            if len(tr) < min_train:
                continue
            f, w1 = fit_predict_pls(
                A[tr, i, :],
                y_all[tr],
                A[t, i, :],
                n_components,
                standardize,
                clip_z=clip_z,
            )
            fc[t, i] = f
            hm[t, i] = y_all[tr].mean()
            if return_loadings:
                loads[(months[t], ret.columns[i])] = w1
    out = {
        "forecast": pd.DataFrame(fc, index=months, columns=ret.columns),
        "hist_mean": pd.DataFrame(hm, index=months, columns=ret.columns),
    }
    if return_loadings:
        out["loadings"] = pd.DataFrame.from_dict(
            loads, orient="index", columns=names
        ).set_axis(pd.MultiIndex.from_tuples(list(loads)), axis=0)
    return out


def pooled_forecasts(
    signals: Mapping[str, pd.DataFrame],
    ret: pd.DataFrame,
    n_components: int = 1,
    oos_start: pd.Timestamp | str = "2012-12-31",
    min_train: int = 36,
    signal_names: Sequence[str] | None = None,
    min_signal_obs: int = 24,
    clip_z: float = 4.0,
) -> dict[str, pd.DataFrame]:
    """全ファクターで係数を共通にした PLS（パネル PLS）を拡大窓で推定する。

    各月 :math:`t`、学習期間のファクター内でシグナルを標準化し（±``clip_z`` で打ち切り）、リターンを
    :math:`(f-\\bar f_i)/\\hat\\sigma_i` に直して積み上げ、共通の係数 :math:`\\beta` を推定する。
    予測は :math:`\\bar f_i + \\hat\\sigma_i\\,\\tilde x_{i,t}'\\beta`。ヒストリーの短い新興国向けの縮小推定。

    Args:
        signals (Mapping[str, pd.DataFrame]): :func:`build_signals` の出力。
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン。
        n_components (int): PLS の成分数。
        oos_start (pd.Timestamp | str): 最初に予測を作る月末。
        min_train (int): 学習に含めるファクターの最小の学習ペア数。
        signal_names (Sequence[str] | None): 使うシグナル。
        min_signal_obs (int): ファクター内の標準化に必要なシグナルの観測数（未満なら 0 として扱う）。
        clip_z (float): 標準化したシグナルの打ち切り。

    Returns:
        dict[str, pd.DataFrame]: ``forecast`` / ``hist_mean``（月 × ファクター）と
            ``coef``（月 × シグナル、標準化したシグナルの係数）。
    """
    A, names = stack_signals(signals, signal_names)
    target = ret.shift(-1).to_numpy(dtype=float)
    r_now = ret.to_numpy(dtype=float)
    months = ret.index
    T, N, J = A.shape
    fc = np.full((T, N), np.nan)
    hm = np.full((T, N), np.nan)
    coefs = {}
    for t in range(int(months.searchsorted(pd.Timestamp(oos_start))), T):
        Xs, ys, stats = [], [], {}
        for i in range(N):
            if not np.isfinite(r_now[t, i]):
                continue
            yi = target[:t, i]
            tr = np.flatnonzero(np.isfinite(yi))
            if len(tr) < min_train:
                continue
            Xi = A[tr, i, :]
            cnt = np.isfinite(Xi).sum(axis=0)
            mu = np.nanmean(Xi, axis=0)
            sd = np.nanstd(Xi, axis=0)
            sd = np.where(
                (cnt >= min_signal_obs) & np.isfinite(sd) & (sd > 1e-12), sd, np.nan
            )
            ym, ysd = yi[tr].mean(), yi[tr].std()
            if not ysd > 0:
                continue
            Z = np.clip(np.nan_to_num((Xi - mu) / sd), -clip_z, clip_z)
            Xs.append(Z)
            ys.append((yi[tr] - ym) / ysd)
            stats[i] = (mu, sd, ym, ysd)
        if not stats:
            continue
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        beta = pls1_coefficients(X - X.mean(0), y - y.mean(), n_components)
        coefs[months[t]] = beta
        for i, (mu, sd, ym, ysd) in stats.items():
            z = np.clip(np.nan_to_num((A[t, i, :] - mu) / sd), -clip_z, clip_z)
            fc[t, i] = ym + ysd * float(z @ beta)
            hm[t, i] = ym
    return {
        "forecast": pd.DataFrame(fc, index=months, columns=ret.columns),
        "hist_mean": pd.DataFrame(hm, index=months, columns=ret.columns),
        "coef": pd.DataFrame.from_dict(coefs, orient="index", columns=names),
    }


# ---------------------------------------------------------------------------- 評価


def nw_tstat(x: np.ndarray, lags: int = 3) -> float:
    """平均の Newey–West t 値。

    Args:
        x (np.ndarray): 系列（NaN 不可）。
        lags (int): ラグ数。

    Returns:
        float: t 値（観測数が少なければ NaN）。

    Examples:
        >>> round(nw_tstat(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 0), 3)
        5.02
    """
    n = len(x)
    if n <= lags + 2:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def ols_nw(
    y: np.ndarray, X: np.ndarray, lags: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """定数項付き OLS の係数と Newey–West t 値。

    Args:
        y (np.ndarray): 長さ :math:`T`。
        X (np.ndarray): :math:`T\\times K`（定数項は含めない）。
        lags (int): ラグ数。

    Returns:
        tuple[np.ndarray, np.ndarray]: (係数, t 値)。先頭が定数項。
    """
    Xv = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(Xv, y, rcond=None)[0]
    u = y - Xv @ b
    Xu = Xv * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        G = Xu[lag:].T @ Xu[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    XtXi = np.linalg.pinv(Xv.T @ Xv)
    V = XtXi @ S @ XtXi
    return b, b / np.sqrt(np.diag(V))


def oos_r2(actual: np.ndarray, forecast: np.ndarray, bench: np.ndarray) -> float:
    """Campbell–Thompson の OOS :math:`R^2 = 1 - \\sum(f-\\hat f)^2/\\sum(f-\\bar f)^2`。

    Args:
        actual (np.ndarray): 実現値。
        forecast (np.ndarray): 予測値。
        bench (np.ndarray): 基準の予測（過去平均）。

    Returns:
        float: OOS :math:`R^2`。

    Examples:
        >>> oos_r2(np.array([1.0, -1.0]), np.array([0.5, -0.5]), np.zeros(2))
        0.75
    """
    return float(1 - np.sum((actual - forecast) ** 2) / np.sum((actual - bench) ** 2))


def clark_west_t(
    actual: np.ndarray, forecast: np.ndarray, bench: np.ndarray, lags: int = 3
) -> float:
    """Clark–West（2007）の入れ子モデルの予測比較の t 値（片側、正なら予測が過去平均を上回る）。

    Args:
        actual (np.ndarray): 実現値。
        forecast (np.ndarray): 予測値（大きいモデル）。
        bench (np.ndarray): 基準の予測（過去平均）。
        lags (int): Newey–West のラグ数。

    Returns:
        float: t 値。
    """
    f = (actual - bench) ** 2 - ((actual - forecast) ** 2 - (bench - forecast) ** 2)
    return nw_tstat(f, lags)


def _aligned(
    ret: pd.DataFrame, forecast: pd.DataFrame, bench: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """予測（月 :math:`t`）と実現（月 :math:`t+1`）を同じ行にそろえる。"""
    actual = ret.shift(-1).reindex(index=forecast.index, columns=forecast.columns)
    ok = actual.notna() & forecast.notna() & bench.notna()
    return actual.where(ok), forecast.where(ok), bench.where(ok)


def timing_table(
    ret: pd.DataFrame, forecast: pd.DataFrame, bench: pd.DataFrame
) -> pd.DataFrame:
    """ファクターごとの予測と符号タイミングの成績（論文 Table 2・3）。

    符号タイミングは :math:`f^\\tau_{t+1}=\\mathrm{sign}(\\hat f_{t+1})f_{t+1}`。アルファは :math:`f^\\tau` を
    :math:`f` に回帰した切片（年率、NW t）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクターの月次リターン。
        forecast (pd.DataFrame): 月 × ファクターの予測（:math:`f_{t+1}`）。
        bench (pd.DataFrame): 月 × ファクターの過去平均。

    Returns:
        pd.DataFrame: ファクター × 指標（``r2_oos``, ``cw_t``, ``mean``, ``mean_timed``, ``sr``, ``sr_timed``,
            ``alpha``, ``alpha_t``, ``hit``, ``pos_share``, ``n``）。
    """
    actual, fc, bm = _aligned(ret, forecast, bench)
    rows = {}
    for c in fc.columns:
        ok = fc[c].notna().to_numpy()
        if ok.sum() < 24:
            continue
        a, f, b = actual[c].to_numpy()[ok], fc[c].to_numpy()[ok], bm[c].to_numpy()[ok]
        timed = np.sign(f) * a
        coef, tv = ols_nw(timed, a[:, None])
        rows[c] = {
            "r2_oos": oos_r2(a, f, b),
            "cw_t": clark_west_t(a, f, b),
            "mean": a.mean() * 12,
            "mean_timed": timed.mean() * 12,
            "sr": a.mean() / a.std() * np.sqrt(12),
            "sr_timed": timed.mean() / timed.std() * np.sqrt(12),
            "alpha": coef[0] * 12,
            "alpha_t": tv[0],
            "hit": float(np.mean(np.sign(f) == np.sign(a))),
            "pos_share": float(np.mean(f > 0)),
            "n": int(ok.sum()),
        }
    return pd.DataFrame(rows).T


def pooled_r2(
    ret: pd.DataFrame, forecast: pd.DataFrame, bench: pd.DataFrame
) -> dict[str, float]:
    """全ファクター・全月をプールした OOS :math:`R^2` と、ファクター別の中央値。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecast (pd.DataFrame): 月 × ファクターの予測。
        bench (pd.DataFrame): 月 × ファクターの過去平均。

    Returns:
        dict[str, float]: ``pooled``, ``median``, ``mean``, ``share_pos``（ファクター別 :math:`R^2>0` の割合）。
    """
    actual, fc, bm = _aligned(ret, forecast, bench)
    a, f, b = (x.stack().to_numpy() for x in (actual, fc, bm))
    per = timing_table(ret, forecast, bench)["r2_oos"]
    return {
        "pooled": oos_r2(a, f, b),
        "median": float(per.median()),
        "mean": float(per.mean()),
        "share_pos": float((per > 0).mean()),
    }


def quantile_sort(
    ret: pd.DataFrame,
    forecast: pd.DataFrame,
    n_quantiles: int = 5,
    min_factors: int = 10,
) -> pd.DataFrame:
    """予測でファクターを分位に分け、各分位を等ウェイトで保有したリターン（論文 Table 5）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecast (pd.DataFrame): 月 × ファクターの予測（または過去平均）。
        n_quantiles (int): 分位数。
        min_factors (int): 予測のあるファクターがこれ未満の月は欠損。

    Returns:
        pd.DataFrame: リターン月 × 分位（``Q1`` が最低、``Q{n}`` が最高）と ``H-L``。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> r = pd.DataFrame([[0.0, 0.0], [1.0, 2.0]], index=idx, columns=["a", "b"])
        >>> f = pd.DataFrame([[0.0, 1.0], [np.nan, np.nan]], index=idx, columns=["a", "b"])
        >>> quantile_sort(r, f, 2, 2).iloc[0].tolist()
        [1.0, 2.0, 1.0]
    """
    actual = ret.shift(-1).reindex(index=forecast.index, columns=forecast.columns)
    f = forecast.where(actual.notna())
    n = f.notna().sum(axis=1)
    p = f.rank(axis=1).sub(0.5).div(n, axis=0)
    q = np.floor(p * n_quantiles).clip(0, n_quantiles - 1)
    out = {}
    for k in range(n_quantiles):
        out[f"Q{k + 1}"] = actual.where(q == k).mean(axis=1)
    df = pd.DataFrame(out).where(n >= min_factors, axis=0)
    df["H-L"] = df[f"Q{n_quantiles}"] - df["Q1"]
    df.index = df.index + pd.offsets.MonthEnd(1)
    return df.dropna(how="all")


def single_signal_table(
    weights: Mapping[str, pd.DataFrame],
    ret: pd.DataFrame,
    start: pd.Timestamp | str | None = None,
    min_months: int = 36,
) -> pd.DataFrame:
    """単一シグナルのタイミング :math:`f^j_{t+1}=w^j_t f_{t+1}` の成績（論文 3.1 節、Figure 2・3）。

    Args:
        weights (Mapping[str, pd.DataFrame]): :func:`signal_weights` の出力。
        ret (pd.DataFrame): リターン月 × ファクター。
        start (pd.Timestamp | str | None): 評価を始める月（ウェイトの月 :math:`t`）。
        min_months (int): 必要な月数。

    Returns:
        pd.DataFrame: (シグナル, ファクター) × ``d_mean``（年率の差）, ``d_sr``, ``jk_z``（Jobson–Korkie–Memmel）,
            ``alpha``（年率）, ``alpha_t``, ``n``。
    """
    nxt = ret.shift(-1)
    rows = {}
    for k, w in weights.items():
        tw = (w * nxt).loc[start:] if start is not None else w * nxt
        base = nxt.where(w.notna()).loc[tw.index]
        for c in ret.columns:
            x = tw[c].to_numpy()
            y = base[c].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < min_months or np.nanstd(x[ok]) == 0:
                continue
            x, y = x[ok], y[ok]
            coef, tv = ols_nw(x, y[:, None])
            s1, s2 = x.mean() / x.std(), y.mean() / y.std()
            rho = np.corrcoef(x, y)[0, 1]
            T = len(x)
            v = (2 * (1 - rho) + 0.5 * (s1**2 + s2**2 - 2 * s1 * s2 * rho**2)) / T
            rows[(k, c)] = {
                "d_mean": (x.mean() - y.mean()) * 12,
                "d_sr": (s1 - s2) * np.sqrt(12),
                "jk_z": (s1 - s2) / np.sqrt(v) if v > 0 else np.nan,
                "alpha": coef[0] * 12,
                "alpha_t": tv[0],
                "n": T,
            }
    out = pd.DataFrame(rows).T
    out.index.names = ["signal", "factor"]
    return out


def perf(x: pd.Series, lags: int = 3) -> dict[str, float]:
    """年率平均・ボラ・シャープ・NW t 値・最大ドローダウン（単利累積）。

    Args:
        x (pd.Series): 月次リターン。
        lags (int): NW のラグ数。

    Returns:
        dict[str, float]: ``ann``, ``vol``, ``sr``, ``t``, ``maxdd``, ``n``。
    """
    x = x.dropna()
    c = x.cumsum()
    return {
        "ann": x.mean() * 12,
        "vol": x.std() * np.sqrt(12),
        "sr": x.mean() / x.std() * np.sqrt(12),
        "t": nw_tstat(x.to_numpy(), lags),
        "maxdd": float((c - c.cummax()).min()),
        "n": len(x),
    }


def training_orientation(
    ret: pd.DataFrame, names: Sequence[str], n_months: int = 60
) -> list[str]:
    """各ファクターの最初の ``n_months`` か月の Q5−Q1 平均の符号で向きを決め、ロングオンリーで持つ側の名前を返す。

    平均が負なら反転版（先頭に ``-``）を返す。:func:`expanding_forecasts` の最初の予測は学習ペアが
    ``min_train`` 以上になってからなので、``n_months`` を ``min_train`` 以下にすれば予測期間の情報は使わない。

    Args:
        ret (pd.DataFrame): リターン月 × ファクターの Q5−Q1。
        names (Sequence[str]): 元の（反転していない）ファクター名。
        n_months (int): 向きを決める月数。

    Returns:
        list[str]: 名前（反転するものは ``-`` 付き）。

    Examples:
        >>> r = pd.DataFrame({"a": [0.01] * 3 + [-1.0], "b": [-0.01] * 4})
        >>> training_orientation(r, ["a", "b"], 3)
        ['a', '-b']
    """
    out = []
    for n in names:
        m = ret[n].dropna().iloc[:n_months].mean()
        out.append(n if m >= 0 else f"-{n}")
    return out


def onoff_table(
    q5x: pd.DataFrame, forecast: pd.DataFrame, bench: pd.DataFrame
) -> pd.DataFrame:
    """ロングオンリーの on/off タイミング: 予測が正の月だけ Q5 を持ち、負の月はユニバース（超過 0）を持つ。

    論文の符号タイミング :math:`\\mathrm{sign}(\\hat f)f` はショートを使うので、ロングオンリーでは
    :math:`\\mathbb 1\\{\\hat f>0\\}f` に置き換える。基準は常に持つ（:math:`f`）と、過去平均が正の月だけ持つ（naive）。

    Args:
        q5x (pd.DataFrame): リターン月 × ファクターの Q5 − ユニバース EW。
        forecast (pd.DataFrame): 月 × ファクターの予測。
        bench (pd.DataFrame): 月 × ファクターの過去平均。

    Returns:
        pd.DataFrame: ファクター × ``mean`` / ``mean_onoff`` / ``mean_naive``（年率）、``sr`` / ``sr_onoff`` /
            ``sr_naive``、``on_share``（予測が正の割合）、``alpha``（on/off を常に持つに回帰した切片、年率）、
            ``alpha_t``、``n``。
    """
    actual, fc, bm = _aligned(q5x, forecast, bench)
    rows = {}
    for c in fc.columns:
        ok = fc[c].notna().to_numpy()
        if ok.sum() < 24:
            continue
        a, f, b = actual[c].to_numpy()[ok], fc[c].to_numpy()[ok], bm[c].to_numpy()[ok]
        on = (f > 0) * a
        nv = (b > 0) * a
        coef, tv = ols_nw(on, a[:, None])

        def sr(x: np.ndarray) -> float:
            return x.mean() / x.std() * np.sqrt(12) if x.std() > 0 else np.nan

        rows[c] = {
            "mean": a.mean() * 12,
            "mean_onoff": on.mean() * 12,
            "mean_naive": nv.mean() * 12,
            "sr": sr(a),
            "sr_onoff": sr(on),
            "sr_naive": sr(nv),
            "on_share": float(np.mean(f > 0)),
            "alpha": coef[0] * 12,
            "alpha_t": tv[0],
            "n": int(ok.sum()),
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------- CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。

    Args:
        argv (Sequence[str] | None): 引数（省略時は ``sys.argv``）。

    Returns:
        argparse.Namespace: 引数。
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--groups",
        nargs="+",
        default=["core", "alt", "india", "style", "ref"],
        choices=["core", "alt", "india", "style", "ref"],
    )
    p.add_argument(
        "--no-negate", action="store_true", help="向きを反転した版を作らない"
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """パネルを作る。

    Args:
        argv (Sequence[str] | None): 引数。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.simplefilter("ignore", RuntimeWarning)
    a = parse_args(argv)
    build(a.input_root, a.panel_dir, a.out_dir, a.groups, negate=not a.no_negate)


if __name__ == "__main__":
    main()
