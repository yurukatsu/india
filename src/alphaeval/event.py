r"""イベントスタディの共通部品（日次パネル、異常リターン、イベント窓、CAR 検定、カレンダータイム、市場全体のイベント）。

インド株（MSCI India IMI プロキシ）の日次パネルを読む関数と、データに依存しない日付 × 銘柄のワイドパネル
（``pandas.DataFrame``）向けの関数からなる。

日次パネルは **新しい価格データ（``data/price``、Datastream 2026-11-30 取得）から作った**
``data/market_panel_px/`` を既定で読む（``uv run python scripts/build_market_panel.py --price-source price
--panel-dir data/market_panel_px``）。旧価格ソースの ``data/market_panel/`` は過去のノートブックの再現用で、
:func:`load_daily_panel` に ``panel_dir="market_panel"`` と明示したときだけ使う。

規約:

- 日次パネルは「営業日 × 銘柄（BID）」。行 :math:`t` の値は「営業日 :math:`t` の終値で終わる 1 日」のリターン。
- 構成銘柄は「月末 :math:`t` のユニバース → 翌月 :math:`t+1` の各営業日」（``scripts/build_market_panel.py`` と同じ）。
- イベントは ``DataFrame[bid, date]``。``date`` は **情報が公開された日** にする。取引時間後の発表なら
  :func:`align_to_trading_day` の ``strict=True`` で翌営業日を 0 日目にする。
- 相対日 0 は ``date`` 以上の最初の営業日（``align="next"``）。
- 銘柄イベントの推論は **同じ日のイベントを 1 つにまとめてから日付間で** 行う（市場全体のショックによる
  横断相関への対策）。市場全体のイベント（予算・RBI・選挙など）は全銘柄が同じ日付を共有するので、
  :func:`market_event_test` で **イベント日を 1 観測** とし、非イベント日の無作為抽出（置換検定）と比べる。
- 期間: IS = 2017 年まで、OOS = 2018 年以降（ユニバースが 249 → 622 銘柄に広がる構造変化を含む）。
  ``ex2020`` は 2020-02〜2020-12（コロナ期）のイベントを除いた集合。

Examples:
    ユニバース新規採用の前後の CAAR::

        from alphaeval.event import (load_daily_panel, matched_benchmark, abnormal_returns,
                                     membership_events, event_window, event_sigma, car_summary)
        p = load_daily_panel("data")
        bench = matched_benchmark(p.ret, p.size, p.sector, p.member)
        ar = abnormal_returns(p.ret, "matched", matched=bench)
        ev = membership_events(p.monthly["cap"], p.days).query("kind == 'entry'")
        w = event_window(ar, ev, pre=60, post=60)
        car_summary(w, ev, sigma=event_sigma(ar, ev))
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from matplotlib.axes import Axes

IS_END_YEAR = 2017  # IS は 2017 年まで、OOS は 2018 年以降
COVID_PERIOD: tuple[str, str] = ("2020-02-01", "2020-12-31")
DEFAULT_WINDOWS: tuple[tuple[int, int], ...] = (
    (-5, -1),
    (0, 0),
    (0, 1),
    (1, 5),
    (1, 20),
    (1, 60),
)
DEFAULT_SUBSETS: tuple[str, ...] = ("all", "IS", "OOS", "ex2020")
RETURN_CLIP = 0.5  # build_market_panel と同じ（クリップ済み ret の上限）
MAX_FFILL_DAYS = 5  # build_market_panel と同じ（終値の前方補完の上限）
DEFAULT_PANEL_DIR = "market_panel_px"  # 新しい価格データ（data/price）のパネル


# ---------------------------------------------------------------------------
# 小道具
# ---------------------------------------------------------------------------
def newey_west_t(x: pd.Series | np.ndarray, lags: int = 5) -> float:
    """平均の Newey–West（Bartlett カーネル）t 値。

    Args:
        x (pd.Series | np.ndarray): 時系列（NaN は除く。時間順に並んでいること）。
        lags (int): ラグ数（0 なら通常の t 値と同じ、ただし分散は n で割る）。

    Returns:
        float: t 値（観測が 3 未満、または分散 0 なら NaN）。

    Examples:
        >>> round(newey_west_t(np.array([1.0, 2.0, 3.0] * 10), lags=0), 2)
        13.42
    """
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(v)
    if n < 3:
        return float("nan")
    e = v - v.mean()
    s = (e**2).sum() / n
    for lag in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] * e[:-lag]).sum() / n
    if s <= 0:
        return float("nan")
    return float(v.mean() / np.sqrt(s / n))


def ols_newey_west(
    y: pd.Series, x: pd.DataFrame | pd.Series, lags: int = 5
) -> pd.DataFrame:
    """定数項付き OLS と Newey–West 標準誤差。

    Args:
        y (pd.Series): 被説明変数。
        x (pd.DataFrame | pd.Series): 説明変数（定数項は自動で加える）。
        lags (int): ラグ数。

    Returns:
        pd.DataFrame: 行 = ``const`` と各説明変数、列 = ``coef`` / ``se`` / ``t``。共通の非欠損行だけを使う。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> xx = pd.Series(rng.normal(size=500))
        >>> yy = 0.1 + 2.0 * xx + rng.normal(scale=0.1, size=500)
        >>> round(ols_newey_west(yy, xx).loc["x0", "coef"], 1)
        2.0
    """
    xf = x.to_frame() if isinstance(x, pd.Series) else x
    xf = xf.copy()
    xf.columns = [
        c if isinstance(c, str) and c else f"x{i}" for i, c in enumerate(xf.columns)
    ]
    df = pd.concat([y.rename("__y"), xf], axis=1).dropna()
    yy = df["__y"].to_numpy(dtype=float)
    xx = np.column_stack([np.ones(len(df)), df.drop(columns="__y").to_numpy(float)])
    names = ["const", *xf.columns]
    n, k = xx.shape
    if n <= k + 1:
        return pd.DataFrame(np.nan, index=names, columns=["coef", "se", "t"])
    xtx_inv = np.linalg.pinv(xx.T @ xx)
    b = xtx_inv @ xx.T @ yy
    u = yy - xx @ b
    g = xx * u[:, None]
    s = g.T @ g
    for lag in range(1, min(lags, n - 1) + 1):
        gam = g[lag:].T @ g[:-lag]
        s += (1 - lag / (lags + 1)) * (gam + gam.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
    return pd.DataFrame({"coef": b, "se": se, "t": t}, index=names)


def bh_adjust(
    pvals: pd.Series | Sequence[float] | np.ndarray,
) -> pd.Series | np.ndarray:
    """Benjamini–Hochberg の q 値（FDR 補正後の p 値）。

    Args:
        pvals (pd.Series | Sequence[float] | np.ndarray): p 値。NaN は検定に数えず、NaN のまま返す。

    Returns:
        pd.Series | np.ndarray: 同じ形の q 値（``Series`` を渡せば同じ index の ``Series``）。

    Examples:
        >>> bh_adjust([0.01, 0.04, 0.03, np.nan]).round(3).tolist()
        [0.03, 0.04, 0.04, nan]
    """
    is_series = isinstance(pvals, pd.Series)
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(m)
        out[order] = np.clip(ranked, 0, 1)
        q[ok] = out
    return pd.Series(q, index=pvals.index, name=pvals.name) if is_series else q


def period_label(
    dates: pd.Series | pd.DatetimeIndex, is_end_year: int = IS_END_YEAR
) -> np.ndarray:
    """日付に IS / OOS のラベルを付ける。

    Args:
        dates (pd.Series | pd.DatetimeIndex): 日付。
        is_end_year (int): IS の最終年（既定 2017）。

    Returns:
        np.ndarray: ``"IS"`` / ``"OOS"`` の配列。

    Examples:
        >>> period_label(pd.to_datetime(["2017-12-29", "2018-01-01"])).tolist()
        ['IS', 'OOS']
    """
    y = pd.DatetimeIndex(dates).year
    return np.where(y <= is_end_year, "IS", "OOS")


def subset_masks(
    dates: pd.Series | pd.DatetimeIndex,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    is_end_year: int = IS_END_YEAR,
) -> dict[str, np.ndarray]:
    """標準の部分集合（``all`` / ``IS`` / ``OOS`` / ``ex2020``）の真偽値マスク。

    Args:
        dates (pd.Series | pd.DatetimeIndex): 日付。
        subsets (Sequence[str]): 作る部分集合の名前。
        is_end_year (int): IS の最終年。

    Returns:
        dict[str, np.ndarray]: 名前 → マスク。

    Examples:
        >>> m = subset_masks(pd.to_datetime(["2010-01-04", "2020-03-02", "2021-01-04"]))
        >>> m["ex2020"].tolist(), m["OOS"].tolist()
        ([True, False, True], [False, True, True])
    """
    d = pd.DatetimeIndex(dates)
    lab = period_label(d, is_end_year)
    covid = (d >= pd.Timestamp(COVID_PERIOD[0])) & (d <= pd.Timestamp(COVID_PERIOD[1]))
    known = {
        "all": np.ones(len(d), dtype=bool),
        "IS": lab == "IS",
        "OOS": lab == "OOS",
        "ex2020": ~np.asarray(covid),
    }
    unknown = set(subsets) - set(known)
    if unknown:
        raise ValueError(f"unknown subsets: {sorted(unknown)}")
    return {s: known[s] for s in subsets}


# ---------------------------------------------------------------------------
# 日次パネル
# ---------------------------------------------------------------------------
def monthly_to_daily(
    monthly: pd.DataFrame,
    days: pd.DatetimeIndex,
    fill: Literal["none", "ffill", "both"] = "none",
) -> pd.DataFrame:
    """月末の値を翌月の各営業日に割り当てる（月末 :math:`t` の値 → 月 :math:`t+1`）。

    Args:
        monthly (pd.DataFrame): 月末 × 銘柄。
        days (pd.DatetimeIndex): 営業日。
        fill (Literal["none", "ffill", "both"]): 非構成の月の扱い。``"ffill"`` は最後に観測した値を残す
            （ユニバースから外れた後も分類を使う）、``"both"`` はさらに初出より前を初出の値で埋める
            （採用前の銘柄に分類を与える。サイズ区分はわずかに先読みになる点に注意）。

    Returns:
        pd.DataFrame: 営業日 × 銘柄。

    Examples:
        >>> m = pd.DataFrame({"A": [np.nan, 1.0, np.nan]},
        ...                  index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))
        >>> d = pd.to_datetime(["2020-02-03", "2020-03-02", "2020-04-01"])
        >>> monthly_to_daily(m, d)["A"].tolist(), monthly_to_daily(m, d, "both")["A"].tolist()
        ([nan, 1.0, nan], [1.0, 1.0, 1.0])
    """
    m = monthly.sort_index()
    if fill in ("ffill", "both"):
        m = m.ffill()
    if fill == "both":
        m = m.bfill()
    prev_me = (days.to_period("M") - 1).to_timestamp(how="end").normalize()
    m = m.copy()
    m.index = pd.DatetimeIndex(m.index).normalize()
    out = m.reindex(prev_me)
    out.index = days
    return out


def unclipped_returns(
    close: pd.DataFrame, max_ffill: int = MAX_FFILL_DAYS
) -> pd.DataFrame:
    """終値から日次リターンを作る（``build_market_panel.daily_returns`` と同じだがクリップしない）。

    値幅制限（サーキット）や大きな材料のイベントでは、クリップ済みの ``daily_ret`` だと ±50% で
    頭打ちになる。データ誤りの外れ値も残るので、集計では中央値や外れ値の確認を併用すること。

    Args:
        close (pd.DataFrame): 営業日 × 銘柄の終値（分割調整済み）。
        max_ffill (int): 欠損の前方補完の上限（営業日）。

    Returns:
        pd.DataFrame: 日次リターン（小数）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
        >>> unclipped_returns(pd.DataFrame({"A": [100.0, 200.0, 100.0]}, index=idx))["A"].tolist()
        [nan, 1.0, -0.5]
    """
    filled = close.where(close > 0).ffill(limit=max_ffill)
    return filled.pct_change(fill_method=None)


@dataclass
class DailyPanel:
    """イベントスタディ用の日次パネル。

    Attributes:
        ret (pd.DataFrame): 営業日 × 銘柄の終値ベース日次リターン（配当なし、|r| ≤ 0.5 でクリップ済み）。
            異常リターンの基準にはこちらを使う（外れ値に頑健）。
        ret_raw (pd.DataFrame | None): クリップしないリターン（:func:`unclipped_returns`）。値幅制限や
            大型材料の反応を測るときに使う。
        member (pd.DataFrame): 営業日 × 銘柄の真偽値（前月末にユニバースに入っている）。
        cap (pd.DataFrame): 前月末の時価総額（構成銘柄のみ、他は NaN）。
        size (pd.DataFrame): 前月末のサイズ区分（1 大型 / 2 中型 / 3 小型）。非構成の月は前後の値で埋める。
        sector (pd.DataFrame): 前月末の GICS 上 2 桁。埋め方は ``size`` と同じ。
        index (pd.DataFrame): 日次指数リターン（``cw_imi`` / ``ew_imi`` / ``cw_msci`` / サイズ別 / セクター別）。
        monthly (dict[str, pd.DataFrame]): 月末 × 銘柄の ``cap`` / ``size`` / ``sector``（非構成は NaN）。
        extra (dict[str, pd.DataFrame]): 追加で読んだ日次フィールド（``turnover`` / ``value`` / ``ret_on`` など）。
        panel_dir (Path | None): 読んだパネルのディレクトリ（出所の記録用）。
    """

    ret: pd.DataFrame
    ret_raw: pd.DataFrame | None
    member: pd.DataFrame
    cap: pd.DataFrame
    size: pd.DataFrame
    sector: pd.DataFrame
    index: pd.DataFrame
    monthly: dict[str, pd.DataFrame]
    extra: dict[str, pd.DataFrame] = field(default_factory=dict)
    panel_dir: Path | None = None

    @property
    def days(self) -> pd.DatetimeIndex:
        """営業日。"""
        return self.ret.index

    def market(self, name: str = "cw_imi") -> pd.Series:
        """日次の市場リターン（``index`` の列）。

        Args:
            name (str): ``cw_imi``（既定）/ ``ew_imi`` / ``cw_msci`` など。

        Returns:
            pd.Series: 日次リターン。
        """
        return self.index[name].reindex(self.days)


def resolve_panel_dir(
    data_root: str | Path = "data", panel_dir: str | Path = DEFAULT_PANEL_DIR
) -> Path:
    """日次パネルのディレクトリを決める。

    ``panel_dir`` が絶対パス、またはそのままのパスに ``daily_index.pkl`` があればそれを使い、
    無ければ ``data_root / panel_dir`` とする（既定は新しい価格データのパネル ``data/market_panel_px``）。

    Args:
        data_root (str | Path): ``data`` ディレクトリ（ノートブックからは ``../../data``）。
        panel_dir (str | Path): パネルのディレクトリ名またはパス。

    Returns:
        Path: パネルのディレクトリ。

    Examples:
        >>> resolve_panel_dir("../../data").as_posix()
        '../../data/market_panel_px'
        >>> resolve_panel_dir("data", "/abs/market_panel").as_posix()
        '/abs/market_panel'
    """
    pd_ = Path(panel_dir)
    if pd_.is_absolute() or (pd_ / "daily_index.pkl").exists():
        return pd_
    return Path(data_root) / pd_


def load_daily_panel(
    data_root: str | Path = "data",
    panel_dir: str | Path = DEFAULT_PANEL_DIR,
    raw: bool = True,
    extra_fields: Sequence[str] = (),
    monthly_fields: Sequence[str] = (),
) -> DailyPanel:
    """日次パネル（既定 ``data/market_panel_px/``）からイベントスタディ用の日次パネルを読む。

    ``scripts/build_market_panel.py --price-source price --panel-dir data/market_panel_px`` が作った pickle を
    読むだけで、``scripts`` には依存しない。旧価格ソースのパネル ``data/market_panel`` は過去のノートブックの
    再現用なので、``panel_dir="market_panel"`` と明示したときだけ使う。

    Args:
        data_root (str | Path): ``data`` ディレクトリ（ノートブックからは ``../../data``）。
        panel_dir (str | Path): パネルのディレクトリ（:func:`resolve_panel_dir`。既定 ``market_panel_px``）。
        raw (bool): クリップしないリターン ``ret_raw`` を ``daily_close`` から作るか。
        extra_fields (Sequence[str]): 追加で読む日次フィールド（``close`` / ``open`` / ``high`` / ``low`` /
            ``value`` / ``turnover`` / ``ret_on`` / ``ret_id``）。``extra`` に入る。
        monthly_fields (Sequence[str]): ``cap`` / ``size`` / ``sector`` に加えて読む月次フィールド
            （``drtn`` / ``pbr`` / ``per`` / ``dy`` / ``drtn_usd``）。``monthly`` に入る。

    Returns:
        DailyPanel: パネル（列は月次ユニバースに一度でも入った全 BID）。

    Examples:
        >>> p = load_daily_panel("data", extra_fields=("turnover",))  # doctest: +SKIP
        >>> p.ret.shape, p.panel_dir.name  # doctest: +SKIP
        ((5836, 1063), 'market_panel_px')
    """
    d = resolve_panel_dir(data_root, panel_dir)
    if not (d / "daily_index.pkl").exists():
        raise FileNotFoundError(
            f"{d}/daily_index.pkl not found; build it with "
            "`uv run python scripts/build_market_panel.py --price-source price "
            "--panel-dir data/market_panel_px`"
        )
    names = (
        "cap",
        "size",
        "sector",
        *[f for f in monthly_fields if f not in ("cap", "size", "sector")],
    )
    monthly = {f: pd.read_pickle(d / f"monthly_{f}.pkl") for f in names}
    bids = monthly["cap"].columns
    index = pd.read_pickle(d / "daily_index.pkl")
    days = pd.DatetimeIndex(index.index)

    def _read(name: str) -> pd.DataFrame:
        return (
            pd.read_pickle(d / f"daily_{name}.pkl")
            .astype("float64")
            .reindex(index=days, columns=bids)
        )

    ret = _read("ret")
    close = None
    extra = {}
    for f in extra_fields:
        extra[f] = _read(f)
        if f == "close":
            close = extra[f]
    ret_raw = None
    if raw:
        ret_raw = unclipped_returns(close if close is not None else _read("close"))
    cap = monthly_to_daily(monthly["cap"], days)
    return DailyPanel(
        ret=ret,
        ret_raw=ret_raw,
        member=cap.notna(),
        cap=cap,
        size=monthly_to_daily(monthly["size"], days, fill="both"),
        sector=monthly_to_daily(monthly["sector"], days, fill="both"),
        index=index,
        monthly=monthly,
        extra=extra,
        panel_dir=d,
    )


def membership_events(
    member_m: pd.DataFrame, days: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """月次ユニバースの新規採用・除外をイベントにする。

    月末 :math:`t` に初めて（または再び）入った銘柄を ``entry``、月末 :math:`t` に外れた銘柄を ``exit`` とする。
    分かるのは **月末 :math:`t` のスナップショット** で、``known`` = 月末 :math:`t`、``date`` = 構成が変わる
    月 :math:`t+1` の最初の営業日（``days`` を渡したとき。無ければ翌日）。MSCI の実際の発表は 2 週間ほど前の
    ことが多いので、``known`` より前の値動きは発表への反応を含みうる。最初の月はイベントにしない。

    Args:
        member_m (pd.DataFrame): 月末 × 銘柄（構成なら非 NaN、例: ``monthly["cap"]``）。
        days (pd.DatetimeIndex | None): 営業日。

    Returns:
        pd.DataFrame: 列 ``bid`` / ``date`` / ``known`` / ``kind``（``entry`` / ``exit``）。

    Examples:
        >>> m = pd.DataFrame({"A": [np.nan, 1.0, 1.0], "B": [1.0, 1.0, np.nan]},
        ...                  index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))
        >>> membership_events(m)[["bid", "kind"]].values.tolist()
        [['A', 'entry'], ['B', 'exit']]
    """
    inm = member_m.sort_index().notna()
    prev = inm.shift(1, fill_value=False)
    entry = inm & ~prev
    exit_ = ~inm & prev
    entry.iloc[0] = False
    rows = []
    for kind, mat in (("entry", entry), ("exit", exit_)):
        s = mat.stack()
        s = s[s]
        if len(s):
            rows.append(
                pd.DataFrame(
                    {
                        "bid": s.index.get_level_values(1),
                        "known": s.index.get_level_values(0),
                        "kind": kind,
                    }
                )
            )
    if not rows:
        return pd.DataFrame(columns=["bid", "date", "known", "kind"])
    ev = pd.concat(rows, ignore_index=True)
    known = pd.DatetimeIndex(ev["known"])
    if days is None:
        ev["date"] = known + pd.Timedelta(days=1)
    else:
        ev["date"] = align_to_trading_day(known, days, rule="next", strict=True)
    return (
        ev[["bid", "date", "known", "kind"]]
        .sort_values(["date", "bid"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# 基準リターンと異常リターン
# ---------------------------------------------------------------------------
def _cell_benchmark(
    r0: np.ndarray, valid: np.ndarray, code: np.ndarray, exclude_self: bool
) -> tuple[np.ndarray, np.ndarray]:
    """セル（整数コード、負は分類なし）ごとの等ウェイト平均と銘柄数を各銘柄の位置に返す。"""
    t, n = r0.shape
    has = code >= 0
    uniq = np.unique(code[has & valid]) if (has & valid).any() else np.array([], int)
    if len(uniq) == 0:
        return np.full((t, n), np.nan), np.zeros((t, n))
    s = np.zeros((t, len(uniq)))
    c = np.zeros((t, len(uniq)))
    for k, u in enumerate(uniq):
        m = valid & (code == u)
        s[:, k] = (r0 * m).sum(axis=1)
        c[:, k] = m.sum(axis=1)
    pos = np.searchsorted(uniq, np.where(has, code, uniq[0]))
    pos = np.clip(pos, 0, len(uniq) - 1)
    found = has & (uniq[pos] == code)
    s_i = np.take_along_axis(s, pos, axis=1)
    c_i = np.take_along_axis(c, pos, axis=1)
    if exclude_self:
        own = valid & found
        s_i = s_i - np.where(own, r0, 0.0)
        c_i = c_i - own
    s_i = np.where(found, s_i, 0.0)
    c_i = np.where(found, c_i, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(c_i > 0, s_i / np.where(c_i > 0, c_i, 1), np.nan)
    return mean, c_i


def matched_benchmark(
    ret: pd.DataFrame,
    size_d: pd.DataFrame,
    sector_d: pd.DataFrame,
    member_d: pd.DataFrame,
    min_names: int = 5,
    exclude_self: bool = True,
    return_level: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """サイズ区分 × GICS セクターでマッチした等ウェイト基準リターン（銘柄ごと、日次）。

    各営業日・各銘柄について、その銘柄と同じ（サイズ区分, セクター）セルに入る **構成銘柄** の等ウェイト平均
    リターンを返す（``exclude_self`` なら自分を除く）。セルの銘柄数が ``min_names`` 未満ならサイズ区分だけ、
    それも足りなければ全構成銘柄の等ウェイト平均に落とす。分類はイベント銘柄が非構成の日も使えるよう、
    :class:`DailyPanel` の ``size`` / ``sector``（前後の値で埋めたもの）を渡すとよい。

    Args:
        ret (pd.DataFrame): 営業日 × 銘柄の日次リターン（クリップ済みの ``DailyPanel.ret`` を推奨）。
        size_d (pd.DataFrame): 営業日 × 銘柄のサイズ区分（1/2/3、NaN 可）。
        sector_d (pd.DataFrame): 営業日 × 銘柄の GICS 上 2 桁（NaN 可）。
        member_d (pd.DataFrame): 営業日 × 銘柄の真偽値（基準の構成に入れる銘柄）。
        min_names (int): セルの最小銘柄数（自分を除いた数）。
        exclude_self (bool): 自分を基準から除くか。
        return_level (bool): 使った基準の段階（3 = サイズ × セクター、2 = サイズ、1 = 全体、0 = なし）も返すか。

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]: ``ret`` と同じ形の基準リターン
        （``return_level`` なら段階も）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01"])
        >>> r = pd.DataFrame({"A": [0.1], "B": [0.0], "C": [0.2]}, index=idx)
        >>> one = pd.DataFrame(1.0, index=idx, columns=r.columns)
        >>> matched_benchmark(r, one, one * 40, r.notna(), min_names=1).round(2).values.tolist()
        [[0.1, 0.15, 0.05]]
    """
    r = ret.to_numpy(dtype=float)
    idx, cols = ret.index, ret.columns
    mem = member_d.reindex(index=idx, columns=cols).fillna(False).to_numpy(dtype=bool)
    sz = size_d.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    sc = sector_d.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    valid = mem & np.isfinite(r)
    r0 = np.where(valid, r, 0.0)
    sz_ok, sc_ok = np.isfinite(sz), np.isfinite(sc)
    code3 = np.where(
        sz_ok & sc_ok,
        np.nan_to_num(sz).astype(np.int64) * 1000 + np.nan_to_num(sc).astype(np.int64),
        -1,
    )
    code2 = np.where(sz_ok, np.nan_to_num(sz).astype(np.int64), -1)
    code1 = np.zeros_like(code2)
    out = np.full(r.shape, np.nan)
    level = np.zeros(r.shape, dtype=np.int8)
    for lv, code in ((1, code1), (2, code2), (3, code3)):
        mean, cnt = _cell_benchmark(r0, valid, code, exclude_self)
        need = min_names if lv > 1 else 1
        ok = cnt >= need
        out = np.where(ok, mean, out)
        level = np.where(ok, lv, level).astype(np.int8)
    bench = pd.DataFrame(out, index=idx, columns=cols)
    if return_level:
        return bench, pd.DataFrame(level, index=idx, columns=cols)
    return bench


def rolling_beta(
    ret: pd.DataFrame,
    market: pd.Series,
    window: int = 250,
    gap: int = 21,
    min_obs: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """各営業日の時点で使える市場モデルの係数（``gap`` 日前で終わる ``window`` 日の OLS）。

    日 :math:`t` の係数は :math:`[t-gap-window+1, t-gap]` の日次リターンから推定する（:math:`t` は含まない）。

    Args:
        ret (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        market (pd.Series): 市場の日次リターン。
        window (int): 推定窓（営業日）。
        gap (int): 推定窓の終わりから :math:`t` までの間隔（1 以上）。
        min_obs (int): 推定に必要な最小観測数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(alpha, beta)``。観測不足は NaN。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=300)
        >>> m = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=idx)
        >>> a, b = rolling_beta(pd.DataFrame({"A": 2 * m}), m, window=100, gap=1, min_obs=50)
        >>> round(float(b["A"].iloc[-1]), 6)
        2.0
    """
    if gap < 1:
        raise ValueError(
            "gap must be >= 1 so that day t is not in its own estimation window"
        )
    y = ret.to_numpy(dtype=float)
    x = market.reindex(ret.index).to_numpy(dtype=float)[:, None]
    ok = np.isfinite(y) & np.isfinite(x)
    xs = np.where(ok, np.broadcast_to(x, y.shape), 0.0)
    ys = np.where(ok, y, 0.0)

    def _roll(a: np.ndarray) -> np.ndarray:
        cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
        out = cs[1:].copy()
        out[window:] -= cs[1 : len(a) - window + 1]
        return out

    n = _roll(ok.astype(float))
    sx, sy = _roll(xs), _roll(ys)
    sxx, sxy = _roll(xs * xs), _roll(xs * ys)
    with np.errstate(divide="ignore", invalid="ignore"):
        vx = sxx - sx * sx / n
        b = (sxy - sx * sy / n) / vx
        a = (sy - b * sx) / n
    bad = (n < min_obs) | ~np.isfinite(b) | (vx <= 0)
    b[bad] = np.nan
    a[bad] = np.nan
    alpha = pd.DataFrame(a, index=ret.index, columns=ret.columns).shift(gap)
    beta = pd.DataFrame(b, index=ret.index, columns=ret.columns).shift(gap)
    return alpha, beta


def abnormal_returns(
    ret: pd.DataFrame,
    method: Literal["market", "matched", "market_model"] = "market",
    *,
    market: pd.Series | None = None,
    matched: pd.DataFrame | None = None,
    beta_window: int = 250,
    beta_gap: int = 21,
    min_obs: int = 120,
    include_alpha: bool = False,
) -> pd.DataFrame:
    """日次の異常リターン（営業日 × 銘柄）。

    - ``market``: :math:`r_{it} - m_t`（市場調整。``market`` は ``cw_imi`` か ``ew_imi``）。
    - ``matched``: :math:`r_{it} - b_{it}`（``matched`` は :func:`matched_benchmark` の出力）。
    - ``market_model``: :math:`r_{it} - (\\alpha_{it}) - \\beta_{it} m_t`。係数は :func:`rolling_beta`
      （``beta_gap`` 日前で終わる窓）。イベント後の窓が ``beta_gap`` より長いと推定窓にイベント期間が入るので、
      固定の推定窓が欲しいときは :func:`market_model_window` を使う。既定では :math:`\\alpha` を引かない
      （過去のモメンタムを異常リターンに持ち込まないため）。

    Args:
        ret (pd.DataFrame): 日次リターン。
        method (Literal["market", "matched", "market_model"]): 方式。
        market (pd.Series | None): 市場リターン（``market`` / ``market_model`` で必須）。
        matched (pd.DataFrame | None): マッチ基準（``matched`` で必須）。
        beta_window (int): ``market_model`` の推定窓。
        beta_gap (int): ``market_model`` の推定窓の終わりから当日までの間隔。
        min_obs (int): ``market_model`` の最小観測数。
        include_alpha (bool): ``market_model`` で切片も引くか。

    Returns:
        pd.DataFrame: 異常リターン。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-01", "2020-01-02"])
        >>> r = pd.DataFrame({"A": [0.02, 0.01]}, index=idx)
        >>> abnormal_returns(r, "market", market=pd.Series([0.01, 0.01], index=idx))["A"].tolist()
        [0.01, 0.0]
    """
    if method == "market":
        if market is None:
            raise ValueError("market is required")
        return ret.sub(market.reindex(ret.index), axis=0)
    if method == "matched":
        if matched is None:
            raise ValueError("matched is required (see matched_benchmark)")
        return ret - matched.reindex_like(ret)
    if method == "market_model":
        if market is None:
            raise ValueError("market is required")
        alpha, beta = rolling_beta(ret, market, beta_window, beta_gap, min_obs)
        m = market.reindex(ret.index)
        ar = ret - beta.mul(m, axis=0)
        return ar - alpha if include_alpha else ar
    raise ValueError(f"unknown method: {method}")


# ---------------------------------------------------------------------------
# イベント窓
# ---------------------------------------------------------------------------
def align_to_trading_day(
    dates: Iterable | pd.Series | pd.DatetimeIndex,
    trading_days: pd.DatetimeIndex,
    rule: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> pd.DatetimeIndex:
    """日付を営業日に揃える。

    Args:
        dates (Iterable | pd.Series | pd.DatetimeIndex): 日付（時刻は切り捨てる）。
        trading_days (pd.DatetimeIndex): 営業日（昇順）。
        rule (Literal["next", "prev"]): ``next`` = その日以降の最初の営業日、``prev`` = その日以前の最後の営業日。
        strict (bool): ``True`` なら同じ日を含まない（``next`` で取引時間後の発表を翌営業日にする）。

    Returns:
        pd.DatetimeIndex: 営業日（範囲外は NaT）。

    Examples:
        >>> td = pd.to_datetime(["2020-01-03", "2020-01-06"])
        >>> d = pd.to_datetime(["2020-01-04", "2020-01-03"])
        >>> align_to_trading_day(d, td).strftime("%m-%d").tolist()
        ['01-06', '01-03']
        >>> align_to_trading_day(d, td, strict=True).strftime("%m-%d").tolist()
        ['01-06', '01-06']
        >>> align_to_trading_day(d, td, "prev").strftime("%m-%d").tolist()
        ['01-03', '01-03']
    """
    td = pd.DatetimeIndex(trading_days)
    d = _to_dates(dates)
    pos = _trading_pos(d, td, rule, strict)
    vals = td.values
    out = np.where(pos >= 0, vals[np.clip(pos, 0, len(td) - 1)], np.datetime64("NaT"))
    return pd.DatetimeIndex(out)


def _to_dates(dates: Iterable | pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """日付の並びを正規化した ``DatetimeIndex`` にする。"""
    if not isinstance(dates, (pd.Series, pd.Index, np.ndarray)):
        dates = list(dates)
    return pd.DatetimeIndex(pd.to_datetime(dates)).normalize()


def _trading_pos(
    d: pd.DatetimeIndex,
    td: pd.DatetimeIndex,
    rule: str,
    strict: bool,
) -> np.ndarray:
    """日付の営業日上の位置（範囲外・NaT は -1）。"""
    dv = d.values
    if rule == "next":
        pos = np.searchsorted(td.values, dv, side="right" if strict else "left")
        bad = pos >= len(td)
    elif rule == "prev":
        pos = np.searchsorted(td.values, dv, side="left" if strict else "right") - 1
        bad = pos < 0
    else:
        raise ValueError(f"unknown rule: {rule}")
    bad = bad | pd.isna(d)
    return np.where(bad, -1, pos).astype(np.int64)


def _event_positions(
    panel_index: pd.DatetimeIndex,
    columns: pd.Index,
    events: pd.DataFrame,
    date_col: str,
    bid_col: str | None,
    align: str,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """イベントの行位置（営業日）と列位置（銘柄）。見つからなければ -1。"""
    d = pd.DatetimeIndex(pd.to_datetime(events[date_col])).normalize()
    rows = _trading_pos(d, pd.DatetimeIndex(panel_index), align, strict)
    if bid_col is None:
        return rows, np.zeros(len(events), dtype=np.int64)
    cols = columns.get_indexer(events[bid_col])
    return rows, cols.astype(np.int64)


def event_window(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    pre: int,
    post: int,
    date_col: str = "date",
    bid_col: str = "bid",
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> pd.DataFrame:
    """イベントごとに相対日 ``-pre..post`` の値を並べる（異常リターン以外の日次パネルにも使える）。

    Args:
        panel (pd.DataFrame): 営業日 × 銘柄（例: :func:`abnormal_returns` の出力、回転率）。
        events (pd.DataFrame): イベント（``bid_col`` と ``date_col`` を含む）。
        pre (int): イベント前の日数（相対日 ``-pre`` から）。
        post (int): イベント後の日数（相対日 ``post`` まで）。
        date_col (str): 日付の列。
        bid_col (str): 銘柄の列。
        align (Literal["next", "prev"]): 日付を営業日に揃える規則（:func:`align_to_trading_day`）。
        strict (bool): ``True`` なら当日を含まない（取引時間後の発表）。

    Returns:
        pd.DataFrame: 行 = ``events.index``、列 = 相対日（整数）。パネルの範囲外・銘柄なし・欠損は NaN。
        ``attrs["day0"]`` に各イベントの 0 日目の日付（``Series``）を入れる。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=5)
        >>> p = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
        >>> ev = pd.DataFrame({"bid": ["A"], "date": [idx[0]]})
        >>> event_window(p, ev, pre=1, post=2).values.tolist()
        [[nan, 1.0, 2.0, 3.0]]
    """
    rows, cols = _event_positions(
        panel.index, panel.columns, events, date_col, bid_col, align, strict
    )
    rel = np.arange(-pre, post + 1)
    arr = panel.to_numpy(dtype=float)
    t = arr.shape[0]
    grid = rows[:, None] + rel[None, :]
    ok = (rows[:, None] >= 0) & (cols[:, None] >= 0) & (grid >= 0) & (grid < t)
    vals = np.full(grid.shape, np.nan)
    gi = np.where(ok, grid, 0)
    ci = np.broadcast_to(np.where(cols >= 0, cols, 0)[:, None], grid.shape)
    vals[ok] = arr[gi[ok], ci[ok]]
    out = pd.DataFrame(vals, index=events.index, columns=rel)
    out.columns.name = "rel_day"
    day0 = np.where(
        rows >= 0, panel.index.values[np.clip(rows, 0, t - 1)], np.datetime64("NaT")
    )
    out.attrs["day0"] = pd.Series(pd.DatetimeIndex(day0), index=events.index)
    return out


def market_model_window(
    ret: pd.DataFrame,
    market: pd.Series,
    events: pd.DataFrame,
    pre: int,
    post: int,
    est: tuple[int, int] = (-250, -21),
    min_obs: int = 100,
    include_alpha: bool = False,
    date_col: str = "date",
    bid_col: str = "bid",
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> pd.DataFrame:
    """イベントごとに推定窓 ``est`` で固定した市場モデルの異常リターン窓。

    Args:
        ret (pd.DataFrame): 日次リターン。
        market (pd.Series): 市場リターン。
        events (pd.DataFrame): イベント。
        pre (int): イベント前の日数。
        post (int): イベント後の日数。
        est (tuple[int, int]): 推定窓（相対日、両端含む。イベント窓より前にすること）。
        min_obs (int): 推定に必要な最小観測数（不足なら行全体が NaN）。
        include_alpha (bool): 切片も引くか。
        date_col (str): 日付の列。
        bid_col (str): 銘柄の列。
        align (Literal["next", "prev"]): 営業日に揃える規則。
        strict (bool): 当日を含まないか。

    Returns:
        pd.DataFrame: :func:`event_window` と同じ形。``attrs["beta"]`` / ``attrs["alpha"]`` / ``attrs["sigma"]``
        （推定窓の残差標準偏差。BMP 検定にそのまま使える）を持つ。

    Examples:
        >>> idx = pd.bdate_range("2019-01-01", periods=400)
        >>> m = pd.Series(np.random.default_rng(1).normal(0, 0.01, 400), index=idx)
        >>> r = pd.DataFrame({"A": 1.5 * m})
        >>> ev = pd.DataFrame({"bid": ["A"], "date": [idx[300]]})
        >>> w = market_model_window(r, m, ev, 5, 5)
        >>> round(float(w.attrs["beta"].iloc[0]), 6), float(w.abs().max().max()) < 1e-12
        (1.5, True)
    """
    lo = min(-pre, est[0])
    hi = max(post, est[1])
    rw = event_window(ret, events, -lo, hi, date_col, bid_col, align, strict)
    mframe = pd.DataFrame({"__m": market.reindex(ret.index)})
    ev_m = events.assign(**{bid_col: "__m"})
    mw = event_window(mframe, ev_m, -lo, hi, date_col, bid_col, align, strict)
    rel = rw.columns.to_numpy()
    e = (rel >= est[0]) & (rel <= est[1])
    y, x = rw.to_numpy()[:, e], mw.to_numpy()[:, e]
    ok = np.isfinite(y) & np.isfinite(x)
    n = ok.sum(axis=1)
    x0, y0 = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = x0.sum(1) / n, y0.sum(1) / n
        dx = np.where(ok, x - mx[:, None], 0.0)
        dy = np.where(ok, y - my[:, None], 0.0)
        b = (dx * dy).sum(1) / (dx * dx).sum(1)
        a = my - b * mx
        resid = np.where(ok, dy - b[:, None] * dx, 0.0)
        sig = np.sqrt((resid**2).sum(1) / (n - 2))
    bad = (n < min_obs) | ~np.isfinite(b)
    b[bad], a[bad], sig[bad] = np.nan, np.nan, np.nan
    keep = (rel >= -pre) & (rel <= post)
    ar = rw.to_numpy()[:, keep] - b[:, None] * mw.to_numpy()[:, keep]
    if include_alpha:
        ar = ar - a[:, None]
    out = pd.DataFrame(ar, index=events.index, columns=rel[keep])
    out.columns.name = "rel_day"
    out.attrs["day0"] = rw.attrs["day0"]
    out.attrs["beta"] = pd.Series(b, index=events.index)
    out.attrs["alpha"] = pd.Series(a, index=events.index)
    out.attrs["sigma"] = pd.Series(sig, index=events.index)
    return out


def event_sigma(
    ar: pd.DataFrame,
    events: pd.DataFrame,
    est: tuple[int, int] = (-250, -21),
    min_obs: int = 60,
    date_col: str = "date",
    bid_col: str = "bid",
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> pd.Series:
    """イベントごとの推定窓での異常リターンの標準偏差（BMP 検定の標準化に使う）。

    Args:
        ar (pd.DataFrame): 日次の異常リターン（営業日 × 銘柄）。
        events (pd.DataFrame): イベント。
        est (tuple[int, int]): 推定窓（相対日、両端含む）。
        min_obs (int): 最小観測数（不足は NaN）。
        date_col (str): 日付の列。
        bid_col (str): 銘柄の列。
        align (Literal["next", "prev"]): 営業日に揃える規則。
        strict (bool): 当日を含まないか。

    Returns:
        pd.Series: ``events.index`` を持つ標準偏差。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=100)
        >>> ar = pd.DataFrame({"A": np.tile([0.01, -0.01], 50)}, index=idx)
        >>> ev = pd.DataFrame({"bid": ["A"], "date": [idx[90]]})
        >>> round(float(event_sigma(ar, ev, est=(-80, -1), min_obs=10).iloc[0]), 4)
        0.0101
    """
    w = event_window(
        ar, events, -est[0], max(est[1], 0), date_col, bid_col, align, strict
    )
    w = w.loc[:, (w.columns >= est[0]) & (w.columns <= est[1])]
    sd = w.std(axis=1, ddof=1)
    return sd.where(w.notna().sum(axis=1) >= min_obs)


# ---------------------------------------------------------------------------
# CAR の検定
# ---------------------------------------------------------------------------
def _cluster_key(dates: pd.Series, cluster: str | None) -> pd.Series:
    """クラスタのキー（``date`` / ``week`` / ``month`` / ``None``）。"""
    d = pd.DatetimeIndex(dates)
    if cluster == "date":
        key = d
    elif cluster == "week":
        key = d.to_period("W").to_timestamp()
    elif cluster == "month":
        key = d.to_period("M").to_timestamp()
    elif cluster is None:
        key = pd.RangeIndex(len(d))
    else:
        raise ValueError(f"unknown cluster: {cluster}")
    return pd.Series(np.asarray(key), index=dates.index)


def _t_and_p(x: np.ndarray) -> tuple[float, float, float]:
    """平均・t 値・両側 p 値（自由度 n−1）。"""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan), np.nan, np.nan
    sd = x.std(ddof=1)
    if sd == 0:
        return float(x.mean()), np.nan, np.nan
    t = x.mean() / (sd / np.sqrt(n))
    return float(x.mean()), float(t), float(2 * stats.t.sf(abs(t), df=n - 1))


def car_by_event(
    window: pd.DataFrame,
    windows: Sequence[tuple[int, int]] = DEFAULT_WINDOWS,
    min_frac: float = 0.5,
) -> pd.DataFrame:
    """イベントごとの CAR（区間の異常リターンの和）。

    Args:
        window (pd.DataFrame): :func:`event_window` の出力（行 = イベント、列 = 相対日）。
        windows (Sequence[tuple[int, int]]): 区間（相対日、両端含む）。
        min_frac (float): 区間内の非欠損日の割合の下限（下回れば NaN）。欠損日は異常リターン 0 とみなす。

    Returns:
        pd.DataFrame: 行 = イベント、列 = ``"(a,b)"`` の文字列。

    Examples:
        >>> w = pd.DataFrame([[0.01, 0.02, np.nan]], columns=[-1, 0, 1])
        >>> car_by_event(w, [(-1, 0), (0, 1), (1, 1)]).round(3).values.tolist()
        [[0.03, 0.02, nan]]
    """
    rel = np.asarray(window.columns)
    arr = window.to_numpy(dtype=float)
    out = {}
    for a, b in windows:
        m = (rel >= a) & (rel <= b)
        length = b - a + 1
        sub = arr[:, m]
        cnt = np.isfinite(sub).sum(axis=1)
        car = np.nansum(sub, axis=1)
        need = max(1, int(np.ceil(min_frac * length)))
        if m.sum() < length:
            car[:] = np.nan  # 窓が区間を覆っていない
        out[f"({a},{b})"] = np.where(cnt >= need, car, np.nan)
    return pd.DataFrame(out, index=window.index)


def car_summary(
    window: pd.DataFrame,
    events: pd.DataFrame,
    windows: Sequence[tuple[int, int]] = DEFAULT_WINDOWS,
    sigma: pd.Series | None = None,
    cluster: Literal["date", "week", "month"] | None = "date",
    by: str | pd.Series | None = None,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    date_col: str = "date",
    min_frac: float = 0.5,
) -> pd.DataFrame:
    """CAR の要約と検定（イベント日でクラスタ、BMP、部分期間）。

    統計量:

    - ``mean`` / ``median`` / ``pos``: イベント単位の平均・中央値・正の割合。
    - ``mean_c`` / ``t_c`` / ``p_c``: 同じクラスタ（既定は同じ日）のイベントを平均して 1 観測にし、
      クラスタ間で平均・t 値・両側 p 値（自由度 = クラスタ数 − 1）。**主要な検定はこれ**。
      長い窓（1,60 など）でイベント日が近接すると窓が重なって依存が残るので、``cluster="month"`` や
      :func:`calendar_time_alpha` も確認すること。
    - ``bmp_t`` / ``bmp_t_c``: Boehmer–Musumeci–Poulsen の標準化 CAR（:math:`SCAR = CAR / (\\sigma_i \\sqrt{L})`）
      の横断 t と、クラスタ平均してからの t。``sigma`` が無ければ NaN。
    - ``n_events`` / ``n_clusters``。

    Args:
        window (pd.DataFrame): :func:`event_window` の出力（``events`` と同じ index）。
        events (pd.DataFrame): イベント（``date_col`` を含む。0 日目の営業日でクラスタしたい場合は
            ``window.attrs["day0"]`` を使うので、ここでは部分期間の判定にだけ使う）。
        windows (Sequence[tuple[int, int]]): CAR の区間。
        sigma (pd.Series | None): イベントごとの日次異常リターンの標準偏差（:func:`event_sigma` /
            :func:`market_model_window` の ``attrs["sigma"]``）。
        cluster (Literal["date", "week", "month"] | None): クラスタの単位（``None`` はイベント単位の t）。
        by (str | pd.Series | None): グループ（``events`` の列名か、``events.index`` を持つ ``Series``）。
        subsets (Sequence[str]): 部分集合（``all`` / ``IS`` / ``OOS`` / ``ex2020``）。
        date_col (str): 日付の列。
        min_frac (float): :func:`car_by_event` に渡す。

    Returns:
        pd.DataFrame: 行 = （``group``,）``subset`` × ``window``、列 = 上記の統計量。

    Examples:
        >>> idx = pd.bdate_range("2015-01-01", periods=10)
        >>> ev = pd.DataFrame({"bid": ["A", "B"], "date": [idx[2], idx[5]]})
        >>> w = pd.DataFrame([[0.0, 0.01], [0.0, 0.03]], columns=[-1, 0])
        >>> s = car_summary(w, ev, windows=[(0, 0)], subsets=["all"])
        >>> round(float(s.loc[("all", "(0,0)"), "mean"]), 3)
        0.02
    """
    cars = car_by_event(window, windows, min_frac)
    day0 = _day0_of(window)
    if day0 is None:
        day0 = pd.Series(
            pd.to_datetime(events.loc[window.index, date_col]).values,
            index=window.index,
        )
    alive = day0.notna().to_numpy()
    key = _cluster_key(day0.fillna(pd.Timestamp("1900-01-01")), cluster)
    if sigma is not None:
        sig = sigma.reindex(window.index).to_numpy(dtype=float)
    else:
        sig = np.full(len(window), np.nan)
    groups: list[tuple[object, np.ndarray]]
    if by is None:
        groups = [(None, np.ones(len(window), dtype=bool))]
    else:
        g = events[by] if isinstance(by, str) else by
        g = g.reindex(window.index)
        groups = [(k, (g == k).to_numpy()) for k in pd.unique(g.dropna())]
    masks = subset_masks(day0.fillna(pd.Timestamp("1900-01-01")), subsets)
    rows = []
    for gname, gmask in groups:
        for sname, smask in masks.items():
            sel = gmask & smask & alive
            for (a, b), col in zip(windows, cars.columns):
                c = cars[col].to_numpy()
                ok = sel & np.isfinite(c)
                x = c[ok]
                rec: dict[str, object] = {
                    "group": gname,
                    "subset": sname,
                    "window": col,
                }
                rec["n_events"] = int(ok.sum())
                rec["mean"] = float(x.mean()) if len(x) else np.nan
                rec["median"] = float(np.median(x)) if len(x) else np.nan
                rec["pos"] = float((x > 0).mean()) if len(x) else np.nan
                kc = pd.Series(x).groupby(key.to_numpy()[ok]).mean().to_numpy()
                rec["n_clusters"] = len(kc)
                rec["mean_c"], rec["t_c"], rec["p_c"] = _t_and_p(kc)
                scar = x / (sig[ok] * np.sqrt(b - a + 1))
                _, rec["bmp_t"], rec["bmp_p"] = _t_and_p(scar)
                fin = np.isfinite(scar)
                ks = (
                    pd.Series(scar[fin])
                    .groupby(key.to_numpy()[ok][fin])
                    .mean()
                    .to_numpy()
                )
                _, rec["bmp_t_c"], rec["bmp_p_c"] = _t_and_p(ks)
                rows.append(rec)
    out = pd.DataFrame(rows)
    keys = ["subset", "window"] if by is None else ["group", "subset", "window"]
    if by is None:
        out = out.drop(columns="group")
    return out.set_index(keys)


def _day0_of(window: pd.DataFrame) -> pd.Series | None:
    """``window.attrs["day0"]`` を ``window`` の行に合わせて返す（行を抽出した窓でも使える）。

    ``attrs`` は行の抽出（``window.loc[mask]``）でも元の長さのまま残るので、ラベルで引き直す。
    ラベルが合わず長さだけ同じ場合は位置で対応させる。

    Args:
        window (pd.DataFrame): :func:`event_window` の出力（またはその行の部分集合）。

    Returns:
        pd.Series | None: ``window.index`` を index に持つ 0 日目の日付。``attrs`` に無ければ ``None``。

    Raises:
        ValueError: ラベルでも位置でも対応できない場合。

    Examples:
        >>> w = pd.DataFrame([[0.0], [0.1], [0.2]], index=[10, 11, 12], columns=[0])
        >>> w.attrs["day0"] = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]), index=[10, 11, 12])
        >>> _day0_of(w.loc[[11, 12]]).dt.day.tolist()
        [2, 3]
    """
    day0 = window.attrs.get("day0")
    if day0 is None:
        return None
    if isinstance(day0, pd.Series) and window.index.isin(day0.index).all():
        sub = day0[~day0.index.duplicated(keep="first")].reindex(window.index)
        return pd.Series(pd.DatetimeIndex(sub).values, index=window.index)
    if len(day0) == len(window):
        return pd.Series(pd.DatetimeIndex(day0).values, index=window.index)
    raise ValueError(
        "attrs['day0'] が window の行と対応しない（ラベルも長さも合わない）"
    )


def caar_path(
    window: pd.DataFrame,
    start: int | None = None,
    cluster: Literal["date", "week", "month"] | None = "date",
    ci: float = 0.95,
) -> pd.DataFrame:
    """相対日ごとの CAAR と信頼区間（クラスタ平均の日付間ばらつきによる）。

    相対日 ``start`` から各相対日 :math:`k` までの CAR をイベントごとに作り（欠損日は 0）、同じクラスタの
    イベントを平均してから、クラスタ間の平均と標準誤差を出す。

    Args:
        window (pd.DataFrame): :func:`event_window` の出力。
        start (int | None): 累積を始める相対日（既定は窓の最初）。それより前の相対日は出力しない。
        cluster (Literal["date", "week", "month"] | None): クラスタの単位。
        ci (float): 信頼水準。

    Returns:
        pd.DataFrame: 行 = 相対日、列 ``caar`` / ``se`` / ``lo`` / ``hi`` / ``n_clusters`` / ``aar``
        （イベント単位の平均異常リターン）。

    Examples:
        >>> w = pd.DataFrame([[0.0, 0.01], [0.0, 0.03]], columns=[0, 1])
        >>> w.attrs["day0"] = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]))
        >>> caar_path(w)["caar"].round(3).tolist()
        [0.0, 0.02]
    """
    rel = np.asarray(window.columns)
    s = rel[0] if start is None else start
    w = window.loc[:, rel >= s]
    arr = w.to_numpy(dtype=float)
    alive = np.isfinite(arr).any(axis=1)
    cum = np.nancumsum(arr, axis=1)[alive]
    day0 = _day0_of(window)
    if day0 is None or cluster is None:
        key = np.arange(alive.sum())
    else:
        d0 = day0[alive]
        key = _cluster_key(d0.fillna(pd.Timestamp("1900-01-01")), cluster).to_numpy()
    cm = pd.DataFrame(cum).groupby(key).mean()
    n = len(cm)
    caar = cm.mean().to_numpy()
    se = cm.std(ddof=1).to_numpy() / np.sqrt(n) if n > 1 else np.full(len(caar), np.nan)
    z = stats.t.ppf(0.5 + ci / 2, df=max(n - 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        aar = np.nanmean(arr[alive], axis=0) if alive.any() else np.nan
    return pd.DataFrame(
        {
            "caar": caar,
            "se": se,
            "lo": caar - z * se,
            "hi": caar + z * se,
            "n_clusters": n,
            "aar": aar,
        },
        index=pd.Index(w.columns, name="rel_day"),
    )


def plot_caar(
    window: pd.DataFrame | dict[str, pd.DataFrame],
    start: int | None = None,
    cluster: Literal["date", "week", "month"] | None = "date",
    ci: float = 0.95,
    ax: Axes | None = None,
    title: str | None = None,
    percent: bool = True,
) -> Axes:
    """CAAR の経路を信頼区間の帯つきで描く。

    Args:
        window (pd.DataFrame | dict[str, pd.DataFrame]): :func:`event_window` の出力、または ラベル → 出力 の辞書。
        start (int | None): 累積を始める相対日。
        cluster (Literal["date", "week", "month"] | None): クラスタの単位。
        ci (float): 信頼水準。
        ax (Axes | None): 描画先。
        title (str | None): タイトル。
        percent (bool): 縦軸を % にするか。

    Returns:
        Axes: 描画先。

    Examples:
        >>> ax = plot_caar({"採用": w_entry, "除外": w_exit}, start=-20)  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt

    try:
        import japanize_matplotlib  # noqa: F401
    except ImportError:  # pragma: no cover
        pass
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    items = window.items() if isinstance(window, dict) else [("CAAR", window)]
    k = 100.0 if percent else 1.0
    for label, w in items:
        path = caar_path(w, start=start, cluster=cluster, ci=ci)
        x = path.index.to_numpy()
        (line,) = ax.plot(
            x, path["caar"] * k, label=f"{label}（n={int(path['n_clusters'].iloc[0])}）"
        )
        ax.fill_between(
            x, path["lo"] * k, path["hi"] * k, color=line.get_color(), alpha=0.2
        )
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("イベントからの営業日")
    ax.set_ylabel("CAAR（%）" if percent else "CAAR")
    if title:
        ax.set_title(title)
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# カレンダータイム・ポートフォリオ
# ---------------------------------------------------------------------------
@dataclass
class CalendarTimeResult:
    """:func:`calendar_time_alpha` の結果。

    Attributes:
        daily (pd.DataFrame): 営業日ごとの ``port``（保有銘柄の平均リターン）、``market``、``mkt_ar``
            （= port − market）、``matched_ar``（銘柄ごとの r − マッチ基準 の平均）、``n_names``（リターンが付いた保有銘柄数）。
        summary (pd.DataFrame): 行 = 部分集合、列 = ``n_days`` / ``mean_names`` / ``mkt_ar`` / ``mkt_ar_t`` /
            ``capm_alpha`` / ``capm_alpha_t`` / ``beta`` / ``matched_ar`` / ``matched_ar_t`` / ``ann_mkt_ar`` /
            ``ann_matched_ar``（日次平均、年率は × 250）。
        holdings (pd.DataFrame): 営業日 × 銘柄の保有ウェイト（未正規化、イベント数）。
    """

    daily: pd.DataFrame
    summary: pd.DataFrame
    holdings: pd.DataFrame


def holding_matrix(
    events: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: pd.Index,
    hold: tuple[int, int],
    weighting: Literal["event", "stock"] = "event",
    date_col: str = "date",
    bid_col: str = "bid",
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> pd.DataFrame:
    """イベント後の保有期間を営業日 × 銘柄の保有数にする。

    Args:
        events (pd.DataFrame): イベント。
        index (pd.DatetimeIndex): 営業日。
        columns (pd.Index): 銘柄。
        hold (tuple[int, int]): 保有する相対日（両端含む。例: ``(1, 20)`` = 翌日から 20 営業日）。
        weighting (Literal["event", "stock"]): ``event`` は重なったイベント数をそのまま（1 イベント 1 単位）、
            ``stock`` は 0/1。
        date_col (str): 日付の列。
        bid_col (str): 銘柄の列。
        align (Literal["next", "prev"]): 営業日に揃える規則。
        strict (bool): 当日を含まないか。

    Returns:
        pd.DataFrame: 営業日 × 銘柄の保有数（float）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=5)
        >>> ev = pd.DataFrame({"bid": ["A", "A"], "date": [idx[0], idx[1]]})
        >>> holding_matrix(ev, idx, pd.Index(["A"]), (1, 2))["A"].tolist()
        [0.0, 1.0, 2.0, 1.0, 0.0]
    """
    rows, cols = _event_positions(
        index, columns, events, date_col, bid_col, align, strict
    )
    t, n = len(index), len(columns)
    ok = (rows >= 0) & (cols >= 0)
    a = np.clip(rows[ok] + hold[0], 0, t)
    b = np.clip(rows[ok] + hold[1] + 1, 0, t)
    c = cols[ok]
    use = a < b
    diff = np.zeros((t + 1, n), dtype=np.int32)
    np.add.at(diff, (a[use], c[use]), 1)
    np.add.at(diff, (b[use], c[use]), -1)
    h = np.cumsum(diff, axis=0)[:-1].astype(float)
    if weighting == "stock":
        h = (h > 0).astype(float)
    return pd.DataFrame(h, index=index, columns=columns)


def calendar_time_alpha(
    events: pd.DataFrame,
    ret: pd.DataFrame,
    market: pd.Series,
    hold: tuple[int, int] = (1, 20),
    matched: pd.DataFrame | None = None,
    weighting: Literal["event", "stock"] = "event",
    min_names: int = 5,
    nw_lags: int = 5,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    date_col: str = "date",
    bid_col: str = "bid",
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
) -> CalendarTimeResult:
    """カレンダータイム・ポートフォリオ（イベント後 ``hold`` の間保有する銘柄の日次平均リターン）。

    イベント日が近接して窓が重なる場合（長期の CAR）に、日付間の依存を時系列 NW で扱える。保有銘柄数が
    ``min_names`` 未満の日は除く（ポートフォリオが空の日も除くので「常時保有」の戦略ではない点に注意）。

    Args:
        events (pd.DataFrame): イベント。
        ret (pd.DataFrame): 日次リターン。
        market (pd.Series): 市場リターン（``cw_imi`` / ``ew_imi``）。
        hold (tuple[int, int]): 保有する相対日（両端含む）。
        matched (pd.DataFrame | None): :func:`matched_benchmark` の出力（あれば ``matched_ar`` を出す）。
        weighting (Literal["event", "stock"]): :func:`holding_matrix` を参照。
        min_names (int): 1 日の最小保有数。
        nw_lags (int): NW のラグ数。
        subsets (Sequence[str]): 部分集合。
        date_col (str): 日付の列。
        bid_col (str): 銘柄の列。
        align (Literal["next", "prev"]): 営業日に揃える規則。
        strict (bool): 当日を含まないか。

    Returns:
        CalendarTimeResult: 日次系列と要約。

    Examples:
        >>> res = calendar_time_alpha(ev, p.ret, p.market("cw_imi"), hold=(1, 20),
        ...                           matched=bench)  # doctest: +SKIP
        >>> res.summary.loc["OOS", ["mkt_ar", "mkt_ar_t", "matched_ar_t"]]  # doctest: +SKIP
    """
    h = holding_matrix(
        events,
        ret.index,
        ret.columns,
        hold,
        weighting,
        date_col,
        bid_col,
        align,
        strict,
    )
    r = ret.to_numpy(dtype=float)
    hw = h.to_numpy()
    valid = np.isfinite(r) & (hw > 0)
    wsum = np.where(valid, hw, 0.0).sum(axis=1)
    cnt = valid.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        port = np.where(valid, hw * np.nan_to_num(r), 0.0).sum(axis=1) / wsum
    m = market.reindex(ret.index).to_numpy(dtype=float)
    daily = pd.DataFrame({"port": port, "market": m, "n_names": cnt}, index=ret.index)
    if matched is not None:
        ar = r - matched.reindex_like(ret).to_numpy(dtype=float)
        v2 = np.isfinite(ar) & (hw > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            daily["matched_ar"] = np.where(v2, hw * np.nan_to_num(ar), 0.0).sum(
                axis=1
            ) / np.where(v2, hw, 0.0).sum(axis=1)
    else:
        daily["matched_ar"] = np.nan
    daily = daily[(daily["n_names"] >= min_names) & daily["port"].notna()]
    daily["mkt_ar"] = daily["port"] - daily["market"]
    rows = {}
    for sname, smask in subset_masks(daily.index, subsets).items():
        d = daily[smask]
        rec: dict[str, float] = {
            "n_days": len(d),
            "mean_names": float(d["n_names"].mean()) if len(d) else np.nan,
            "mkt_ar": float(d["mkt_ar"].mean()) if len(d) else np.nan,
            "mkt_ar_t": newey_west_t(d["mkt_ar"], nw_lags),
            "matched_ar": float(d["matched_ar"].mean()) if len(d) else np.nan,
            "matched_ar_t": newey_west_t(d["matched_ar"], nw_lags),
        }
        reg = ols_newey_west(d["port"], d["market"].rename("market"), nw_lags)
        rec["capm_alpha"] = float(reg.loc["const", "coef"])
        rec["capm_alpha_t"] = float(reg.loc["const", "t"])
        rec["beta"] = float(reg.loc["market", "coef"])
        rec["ann_mkt_ar"] = rec["mkt_ar"] * 250
        rec["ann_matched_ar"] = rec["matched_ar"] * 250
        rows[sname] = rec
    summary = pd.DataFrame(rows).T
    summary.index.name = "subset"
    return CalendarTimeResult(daily=daily, summary=summary, holdings=h)


# ---------------------------------------------------------------------------
# 市場全体のイベント（予算・RBI・選挙など）
# ---------------------------------------------------------------------------
@dataclass
class MarketEventResult:
    """:func:`market_event_test` の結果。

    Attributes:
        summary (pd.DataFrame): 行 = 部分集合、列 = ``n_events`` / ``mean`` / ``median`` / ``pos`` /
            ``null_mean``（非イベント日の窓リターンの平均）/ ``excess``（= mean − null_mean）/ ``t``（イベント間の
            excess の t）/ ``p_perm``（置換検定の両側 p）/ ``p_perm_hi`` / ``p_perm_lo``（片側）/ ``z_perm``。
        events (pd.DataFrame): イベントごとの ``date`` / ``day0`` / ``value``（窓リターン）/ ``overlap``
            （窓が前のイベントと重なるか）。
        null (np.ndarray): ``all`` の置換分布（無作為抽出した非イベント日の平均、長さ ``n_perm``）。
    """

    summary: pd.DataFrame
    events: pd.DataFrame
    null: np.ndarray


def market_event_test(
    series: pd.Series,
    event_dates: Iterable | pd.DatetimeIndex,
    window: tuple[int, int] = (0, 0),
    n_perm: int = 5000,
    seed: int = 0,
    same_month: bool = False,
    buffer: int = 0,
    compound: bool = False,
    align: Literal["next", "prev"] = "next",
    strict: bool = False,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    max_shift_days: int = 5,
) -> MarketEventResult:
    """市場全体のイベント（1 日付 = 1 観測）の窓リターンを、非イベント日の無作為抽出と比べる。

    ``series`` は市場や横断スプレッド（例: 小型 − 大型、セクター − 市場）の日次リターン。各イベントの 0 日目を
    営業日に揃え、相対日 ``window`` の累積リターンを観測値とする。帰無分布は、イベント窓と重ならない日
    （``|p − e| ≤ (b − a) + buffer`` の日を除く）から、イベント数と同じ数を復元抽出した平均（``same_month``
    なら各イベントと同じ月の日から抽出し、季節性を揃える）。イベントが 20 個程度なら検出力は低いので、
    p 値は控えめに読むこと。

    Args:
        series (pd.Series): 日次リターン（index = 営業日、NaN の日は営業日とみなさない）。
        event_dates (Iterable | pd.DatetimeIndex): イベント日（情報が公開された日）。
        window (tuple[int, int]): 相対日の区間（両端含む）。
        n_perm (int): 置換の回数。
        seed (int): 乱数の種。
        same_month (bool): 帰無分布を同じ月（1〜12 月）の日から抽出するか。
        buffer (int): イベント窓の前後で帰無分布から除く追加の日数。
        compound (bool): 窓リターンを複利（Π(1+r) − 1）にするか（既定は単純和）。
        align (Literal["next", "prev"]): 営業日に揃える規則。
        strict (bool): 当日を含まないか（取引時間後の発表なら ``True``）。
        subsets (Sequence[str]): 部分集合。
        max_shift_days (int): イベント日と 0 日目の差（暦日）の上限。これを超える（系列の始まりより前、
            系列が NaN の期間など）イベントは黙って隣の営業日にずらさず、検定から除いて警告する。

    Returns:
        MarketEventResult: 要約、イベント別の表、置換分布。

    Examples:
        >>> idx = pd.bdate_range("2010-01-01", periods=2000)
        >>> s = pd.Series(np.random.default_rng(0).normal(0, 0.01, 2000), index=idx)
        >>> ev = idx[100::250]
        >>> s.loc[ev] += 0.03
        >>> res = market_event_test(s, ev, window=(0, 0), n_perm=999, subsets=["all"])
        >>> bool(res.summary.loc["all", "p_perm"] < 0.01)
        True
    """
    s = series.dropna().astype(float)
    td = pd.DatetimeIndex(s.index)
    t = len(td)
    a, b = window
    x = np.log1p(s.to_numpy()) if compound else s.to_numpy()
    cs = np.concatenate([[0.0], np.cumsum(x)])
    start = np.arange(t)
    lo, hi = start + a, start + b
    okw = (lo >= 0) & (hi < t)
    wret = np.full(t, np.nan)
    wret[okw] = cs[hi[okw] + 1] - cs[lo[okw]]
    if compound:
        wret = np.expm1(wret)

    d = _to_dates(event_dates)
    pos = _trading_pos(d, td, align, strict)
    ev = pd.DataFrame({"date": d})
    ev["day0"] = pd.DatetimeIndex(
        np.where(pos >= 0, td.values[np.clip(pos, 0, t - 1)], np.datetime64("NaT"))
    )
    ev["value"] = np.where(pos >= 0, wret[np.clip(pos, 0, t - 1)], np.nan)
    shift = (ev["day0"] - ev["date"]).abs().dt.days
    far = (pos >= 0) & (shift > max_shift_days).to_numpy()
    if far.any():
        warnings.warn(
            f"{int(far.sum())} events are more than {max_shift_days} days from a "
            "trading day with data; dropped",
            stacklevel=2,
        )
        pos = np.where(far, -1, pos)
        ev.loc[far, "day0"] = pd.NaT
        ev.loc[far, "value"] = np.nan
    ev["pos"] = pos
    ev = ev.sort_values("date").reset_index(drop=True)
    width = b - a
    ev["overlap"] = ev["pos"].diff().abs().le(width).fillna(False) & (ev["pos"] >= 0)
    dup = ev["pos"].duplicated() & (ev["pos"] >= 0)
    if dup.any():
        warnings.warn(
            f"{int(dup.sum())} events map to the same trading day; kept once",
            stacklevel=2,
        )
        ev = ev[~dup].reset_index(drop=True)

    cand = okw.copy()
    epos = ev.loc[ev["pos"] >= 0, "pos"].to_numpy()
    excl = np.zeros(t + 1, dtype=np.int64)
    for p in epos:
        excl[max(p - width - buffer, 0)] += 1
        excl[min(p + width + buffer + 1, t)] -= 1
    cand &= np.cumsum(excl)[:t] == 0
    cand_idx = np.flatnonzero(cand)
    months = td.month.to_numpy()

    rng = np.random.default_rng(seed)
    rows = {}
    null_all = np.array([])
    evd = ev.dropna(subset=["value"])
    for sname, smask in subset_masks(evd["day0"], subsets).items():
        e = evd[smask]
        vals = e["value"].to_numpy()
        n = len(vals)
        rec: dict[str, float] = {"n_events": n}
        if n == 0 or len(cand_idx) == 0:
            rows[sname] = rec
            continue
        # 帰無分布は同じ部分期間の非イベント日から抽出する
        cd = td[cand_idx]
        pm = subset_masks(cd, [sname])[sname]
        pool = cand_idx[pm]
        if same_month:
            draws = np.empty((n_perm, n))
            for j, p in enumerate(e["pos"].to_numpy()):
                pj = pool[months[pool] == months[p]]
                pj = pj if len(pj) else pool
                draws[:, j] = wret[rng.choice(pj, size=n_perm)]
        else:
            draws = wret[rng.choice(pool, size=(n_perm, n))]
        null = draws.mean(axis=1)
        mu0 = float(wret[pool].mean()) if not same_month else float(null.mean())
        obs = float(vals.mean())
        dev = np.abs(null - mu0)
        rec.update(
            {
                "mean": obs,
                "median": float(np.median(vals)),
                "pos": float((vals > 0).mean()),
                "null_mean": mu0,
                "excess": obs - mu0,
                "t": _t_and_p(vals - mu0)[1],
                "p_perm": float((1 + (dev >= abs(obs - mu0)).sum()) / (n_perm + 1)),
                "p_perm_hi": float((1 + (null >= obs).sum()) / (n_perm + 1)),
                "p_perm_lo": float((1 + (null <= obs).sum()) / (n_perm + 1)),
                "z_perm": float((obs - null.mean()) / null.std(ddof=1))
                if null.std() > 0
                else np.nan,
            }
        )
        rows[sname] = rec
        if sname == "all" or len(null_all) == 0:
            null_all = null
    summary = pd.DataFrame(rows).T
    summary.index.name = "subset"
    return MarketEventResult(
        summary=summary, events=ev.drop(columns="pos"), null=null_all
    )


__all__ = [
    "COVID_PERIOD",
    "DEFAULT_PANEL_DIR",
    "DEFAULT_SUBSETS",
    "DEFAULT_WINDOWS",
    "IS_END_YEAR",
    "CalendarTimeResult",
    "DailyPanel",
    "MarketEventResult",
    "abnormal_returns",
    "align_to_trading_day",
    "bh_adjust",
    "caar_path",
    "calendar_time_alpha",
    "car_by_event",
    "car_summary",
    "event_sigma",
    "event_window",
    "holding_matrix",
    "load_daily_panel",
    "market_event_test",
    "market_model_window",
    "matched_benchmark",
    "membership_events",
    "monthly_to_daily",
    "newey_west_t",
    "ols_newey_west",
    "period_label",
    "plot_caar",
    "resolve_panel_dir",
    "rolling_beta",
    "subset_masks",
    "unclipped_returns",
]
