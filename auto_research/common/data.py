"""auto_research のデータ読み込み（封印つき）。

すべての読み込み関数は、封印中（:func:`config.unsealed` が False）は開発期間の最終スコア月
（2021-12）より後の行を返さない。リターンだけはその翌月（2022-01）まで返す（スコア月 2021-12 の
ポートフォリオの評価に使う）。GEMLT の ``fwd_*`` 列（将来リターン）は読まない。

- ユニバース・ベンチマーク・リターン: ``input/msci_india_imi``（``alphaeval.InputStore``）
- core ファクター: ``data/factor/core/YYYYMM.pkl``（``-1e9`` のセンチネルは欠損）
- 日次・月次の市場パネル: ``data/market_panel_px``（終値・リターン・売買代金・回転率、時価総額・サイズ区分・セクター）
- 為替: ``data/fx.csv``（1 USD あたり INR）

Examples:
    >>> from auto_research.common import data
    >>> univ = data.universe()  # doctest: +SKIP
    >>> univ.index.max() <= config.last_score_month()  # doctest: +SKIP
    True
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval import InputStore
from alphaeval.dates import to_int

from . import config
from .fingerprint import CORE_INPUTS, fingerprint

_PANEL_DIR = config.DATA_DIR / "market_panel_px"
_CORE_DIR = config.DATA_DIR / "factor" / "core"
_CORE_ID_COLS = ("dateym", "bid", "sedol")


def _cut(obj: pd.DataFrame | pd.Series, end: pd.Timestamp) -> pd.DataFrame | pd.Series:
    """``end`` より後の行を落とす（封印）。

    Args:
        obj (pd.DataFrame | pd.Series): 日付インデックスのパネル。
        end (pd.Timestamp): 残す最後の日付（日次なら当日の終わりまで）。

    Returns:
        pd.DataFrame | pd.Series: ``index <= end`` の行。

    Examples:
        >>> s = pd.Series([1, 2], index=pd.to_datetime(["2021-12-31", "2022-01-31"]))
        >>> _cut(s, pd.Timestamp("2021-12-31")).tolist()
        [1]
    """
    return obj.loc[obj.index <= end]


@lru_cache(maxsize=1)
def store() -> InputStore:
    """``input/msci_india_imi`` の :class:`alphaeval.InputStore` を返す。

    Returns:
        InputStore: 評価用インプットのアクセサ。

    Examples:
        >>> store().root.name
        'msci_india_imi'
    """
    return InputStore(config.INPUT_DIR)


@lru_cache(maxsize=1)
def universe() -> pd.DataFrame:
    """ユニバース（MSCI India IMI プロキシ）のウェイトを返す。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の時価総額ウェイト（非構成は NaN）。2003-01〜最終スコア月。

    Examples:
        >>> universe().notna().sum(axis=1).loc["2015-06-30"]  # doctest: +SKIP
        290
    """
    u = store().universe(200301, to_int(config.last_score_month()))
    return _cut(u, config.last_score_month())


@lru_cache(maxsize=1)
def members() -> pd.DataFrame:
    """ユニバースの構成フラグを返す。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の bool（構成銘柄なら True）。

    Examples:
        >>> members().dtypes.unique().tolist()  # doctest: +SKIP
        [dtype('bool')]
    """
    return universe().notna()


@lru_cache(maxsize=4)
def benchmark(name: str = "msci_india") -> pd.DataFrame:
    """ベンチマークのウェイトを返す。

    Args:
        name (str): ``bm/`` 配下の名前（既定は MSCI India プロキシ）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト（非構成は NaN）。

    Examples:
        >>> benchmark().sum(axis=1).round(6).eq(1).all()  # doctest: +SKIP
        True
    """
    b = store().benchmark(name, 200301, to_int(config.last_score_month()))
    return _cut(b, config.last_score_month())


@lru_cache(maxsize=4)
def returns(kind: str = "rtn") -> pd.DataFrame:
    """GEMLT の当月リターン（INR、小数）を返す（ユニバースから外れた月の欠損を補う）。

    GEMLT のファイル ``t`` は月 ``t`` のユニバース構成銘柄の行しか持たないので、月 ``t−1`` に構成銘柄で
    月 ``t`` に外れた銘柄は ``rtn`` が欠損する（開発期間で 642 件、実際のリターンは平均 −6.0%）。
    欠損のままだと保有銘柄のリターンが 0 とみなされ、外れやすい小型株に寄った戦略ほど成績が水増しされる。
    そこで、欠損をファイル ``t−1`` の ``fwd_{kind}_1m``（= 月 ``t`` のリターン）で埋める。

    Args:
        kind (str): ``"rtn"``（トータル）または ``"srtn"``（固有）。``fwd_*`` は指定できない。

    Returns:
        pd.DataFrame: 月末 × 銘柄。行 ``t`` は月 ``t`` のリターン。最終スコア月の翌月まで。

    Raises:
        ValueError: ``kind`` が将来リターンの列のとき。

    Examples:
        >>> returns().index.max() == config.last_return_month()  # doctest: +SKIP
        True
    """
    if kind.startswith("fwd"):
        raise ValueError("将来リターンの列は読まない（封印を破る恐れがある）")
    r = store().returns("GEMLT", kind, 200301, to_int(config.last_return_month()))
    # ファイル t−1 の 1 か月先リターン（最終スコア月のファイルまで = 最終リターン月まで）
    f1 = store().returns(
        "GEMLT", f"fwd_{kind}_1m", 200301, to_int(config.last_score_month())
    )
    f1.index = f1.index + pd.offsets.MonthEnd(1)
    r = r.combine_first(f1)
    return _cut(r, config.last_return_month())


@lru_cache(maxsize=16)
def monthly(field: str) -> pd.DataFrame:
    """``data/market_panel_px/monthly_{field}.pkl`` を返す（構成銘柄以外の月も値がある）。

    Args:
        field (str): ``cap``（浮動株時価総額、USD 百万）、``size``（1 大型 / 2 中型 / 3 小型）、
            ``sector``（GICS 2 桁）、``dy``（配当利回り %）、``pbr``、``per``、``drtn`` など。

    Returns:
        pd.DataFrame: 月末 × 銘柄。``drtn`` は最終リターン月まで、それ以外は最終スコア月まで。

    Examples:
        >>> monthly("size").stack().isin([1, 2, 3]).all()  # doctest: +SKIP
        True
    """
    df = pd.read_pickle(_PANEL_DIR / f"monthly_{field}.pkl")
    end = (
        config.last_return_month()
        if field.startswith("drtn")
        else config.last_score_month()
    )
    return _cut(df, end)


@lru_cache(maxsize=16)
def daily(field: str) -> pd.DataFrame:
    """``data/market_panel_px/daily_{field}.pkl`` を返す。

    Args:
        field (str): ``close``、``ret``（|r| ≤ 0.5 でクリップ）、``value``（売買代金 INR）、
            ``turnover``（売買株数 / 発行済株数）、``open`` / ``high`` / ``low``、``ret_id`` / ``ret_on`` など。

    Returns:
        pd.DataFrame: 営業日 × 銘柄（1062 BID）。最終スコア月の月末まで。

    Examples:
        >>> daily("ret").index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    df = pd.read_pickle(_PANEL_DIR / f"daily_{field}.pkl")
    return _cut(df, config.last_score_month())


@lru_cache(maxsize=1)
def fx() -> pd.Series:
    """月末の為替レート（1 USD あたり INR）を返す。

    Returns:
        pd.Series: 月末 → INR/USD。最終リターン月まで。

    Examples:
        >>> fx().loc["2015-06-30"] > 50  # doctest: +SKIP
        True
    """
    df = pd.read_csv(config.DATA_DIR / "fx.csv")
    df = df[df["currency"] == "INR"]
    idx = pd.to_datetime(df["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(
        0
    )
    s = pd.Series(df["rate"].to_numpy(dtype=float), index=idx).sort_index()
    return _cut(s, config.last_return_month())


def _core_cache_path() -> Path:
    """ファクターの縦持ち表のキャッシュの場所（名前に元データの指紋を入れる）。"""
    return config.CACHE_DIR / f"core_long_{fingerprint(CORE_INPUTS)}.pkl"


def _build_core_cache() -> pd.DataFrame:
    """``data/factor/core`` の全ファイルを縦持ちの 1 表にまとめてキャッシュする。

    Returns:
        pd.DataFrame: 列 ``date``（月末）・``bid``・各ファクター。センチネルは NaN。
    """
    frames = []
    for path in sorted(_CORE_DIR.glob("*.pkl")):
        df = pd.read_pickle(path)
        frames.append(df)
    long = pd.concat(frames, ignore_index=True)
    long["date"] = pd.to_datetime(
        long["dateym"].astype(str), format="%Y%m"
    ) + pd.offsets.MonthEnd(0)
    num = [c for c in long.columns if c not in _CORE_ID_COLS and c != "date"]
    vals = long[num].astype(float)
    long[num] = vals.where(vals > -9e8)
    long = long.drop(columns=[c for c in _CORE_ID_COLS if c != "bid"])
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    long.to_pickle(_core_cache_path())
    return long


@lru_cache(maxsize=1)
def _core_long() -> pd.DataFrame:
    """core ファクターの縦持ち表（封印済み）を返す。

    Returns:
        pd.DataFrame: 列 ``date``・``bid``・各ファクター。最終スコア月まで。
    """
    path = _core_cache_path()
    long = pd.read_pickle(path) if path.exists() else _build_core_cache()
    return long[long["date"] <= config.last_score_month()]


def core_names() -> list[str]:
    """core ファクターの名前一覧を返す。

    Returns:
        list[str]: ファクター名（例 ``bp_est``）。

    Examples:
        >>> "roe_act" in core_names()  # doctest: +SKIP
        True
    """
    return [c for c in _core_long().columns if c not in ("date", "bid")]


@lru_cache(maxsize=256)
def core(name: str) -> pd.DataFrame:
    """core ファクター 1 本をワイドパネルで返す。

    Args:
        name (str): ファクター名（:func:`core_names`）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（ユニバース構成銘柄のみ値がある）。

    Examples:
        >>> core("roe_act").index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    long = _core_long()
    wide = long.pivot(index="date", columns="bid", values=name)
    wide.columns.name = None
    wide.index.name = None
    return wide.sort_index()


@lru_cache(maxsize=64)
def alpha(path: str) -> pd.DataFrame:
    """``input/msci_india_imi/alpha/{path}`` のスコアを返す。

    Args:
        path (str): ``alpha/`` からの相対パス（例 ``shareholdings/promoter_pct``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。最終スコア月まで。

    Examples:
        >>> alpha("revision/revision_ntm").index.min()  # doctest: +SKIP
        Timestamp('2010-01-31 00:00:00')
    """
    a = store().alpha(path, 200301, to_int(config.last_score_month()))
    return _cut(a, config.last_score_month())


def score_months(start: pd.Timestamp | None = None) -> pd.DatetimeIndex:
    """ポートフォリオを組むスコア月（ユニバースのある月末）を返す。

    Args:
        start (pd.Timestamp | None): 最初の月（既定は ``config.BUILD_START``）。

    Returns:
        pd.DatetimeIndex: ``start``〜最終スコア月の月末。

    Examples:
        >>> score_months()[0]  # doctest: +SKIP
        Timestamp('2008-01-31 00:00:00')
    """
    start = config.BUILD_START if start is None else start
    idx = universe().index
    return idx[(idx >= start) & (idx <= config.last_score_month())]


def mask_universe(panel: pd.DataFrame) -> pd.DataFrame:
    """パネルをユニバース構成銘柄に絞る（構成外は NaN）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄のパネル。

    Returns:
        pd.DataFrame: ユニバースと同じインデックス・列で、構成外を NaN にしたもの。

    Examples:
        >>> mask_universe(core("roe_act")).shape == universe().shape  # doctest: +SKIP
        True
    """
    m = members()
    out = panel.reindex(index=m.index, columns=m.columns)
    return out.where(m)


def to_month_end(index: pd.Index) -> pd.DatetimeIndex:
    """日付インデックスを月末に揃える。

    Args:
        index (pd.Index): 日付のインデックス。

    Returns:
        pd.DatetimeIndex: 月末の日付。

    Examples:
        >>> to_month_end(pd.to_datetime(["2020-02-03"]))[0]
        Timestamp('2020-02-29 00:00:00')
    """
    return pd.DatetimeIndex(index) + pd.offsets.MonthEnd(0)


def month_end_last_day(daily_index: pd.DatetimeIndex) -> pd.Series:
    """各月の最終営業日（日次インデックスの中で）を月末キーで返す。

    Args:
        daily_index (pd.DatetimeIndex): 営業日のインデックス。

    Returns:
        pd.Series: 月末 → その月の最終営業日。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-27"])
        >>> month_end_last_day(idx).tolist()[-1]
        Timestamp('2020-02-27 00:00:00')
    """
    s = pd.Series(daily_index, index=daily_index)
    g = s.groupby(to_month_end(daily_index)).max()
    return g


def safe_log1p(x: pd.DataFrame) -> pd.DataFrame:
    """``log(1 + x)`` を -1 以下を NaN にして返す。

    Args:
        x (pd.DataFrame): リターン（小数）。

    Returns:
        pd.DataFrame: 対数リターン。

    Examples:
        >>> safe_log1p(pd.DataFrame({"a": [0.0, -1.0]}))["a"].isna().tolist()
        [False, True]
    """
    return np.log1p(x.where(x > -1.0))
