"""s06: インド固有のイベントのシグナル（第 2 ラウンドの単独評価。``PLAN_round2.md`` の s06 節）。

``experiments/event_studies/events/`` のイベント表（``scripts/build_events_*.py`` が作った CSV）と日次データから、
スコア月 × 銘柄のフラグ（1 本だけ順位）を作る。評価は :mod:`auto_research_india.common.standalone` に任せる。
系統名は ``events``。

| 名前 | 種類 | 向き | 定義 | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``ev:bonus_split`` | flag | −1 | 無償増資・分割の権利落ち日が直近 20 営業日以内（``capital_adjustments`` の split / split_or_bonus / bonus） | 個人投資家の名目株価の選好 → 権利落ち後の下落（イベントスタディ −3.3%） |
| ``ev:bonus_split_small`` | flag | −1 | ``ev:bonus_split`` のうち、スコア月に小型（``size`` = 3） | 同上（小型に集中） |
| ``ev:rights`` | flag | −1 | 株主割当の権利落ち日が直近 20 営業日以内（``rights_like``: 単純な比でない 0.85 以上の調整係数） | 権利落ち後の下落 |
| ``ev:demerger`` | flag | −1 | 会社分割の権利落ち日が直近 60 営業日以内（``demerger_like``: 単純な比でない 0.85 未満の調整係数） | 分割後の売り（指数・投信の処分） |
| ``ev:buyback`` | flag | −1 | 自社株買いによる株数の減少（決済の翌日ごろ）が直近 20 営業日以内（``share_count_events`` の buyback） | 買付の支えが外れる |
| ``ev:issuance`` | flag | −1 | 増資（QIP・優先割当など、株数の 2〜25% の増加）が 6 か月以内 | 発行後の低迷 |
| ``ev:prom_cut`` / ``ev:prom_up`` | flag | −1 / +1 | プロモーター持分の減少 / 増加（2%pt 以上）の公表日が 3 か月以内 | 内部者の売買 |
| ``ev:govt_sale`` | flag | −1 | PSU の政府持分の売却（2%pt 以上）の公表日が 3 か月以内 | OFS の供給 |
| ``ev:msci_new`` | flag | −1 | MSCI（IMI）への採用（非構成 → 大・中・小型）の見直しから 3 か月以内 | 採用のプレミアムの剥落 |
| ``ev:msci_up`` / ``ev:msci_down`` | flag | −1 / +1 | 小型 → 標準（大・中型）/ 標準 → 小型の移動から 3 か月以内 | 指数の移動に伴う売買の行き過ぎの戻り |
| ``ev:msci_del_risk`` | flag | −1 | 定期見直しの前月（1・4・7・10 月のスコア月）だけ: 浮動株時価総額がユニバースの下位 10% | 除外の予想による売り |
| ``ev:results_pead`` | rank | +1 | 過去 3 か月の決算期の大商いの日の、市場調整後リターン（``ret − cw_imi``）の和。大商いのある銘柄だけ（他は欠損） | インドの決算後の遅い織り込み |
| ``ev:news_up`` / ``ev:news_down`` | flag | +1 / −1 | スコア月の中に大商い（売買代金が 60 日中央値の 10 倍以上）で +5% 以上 / −5% 以下 | ニュースの遅い織り込み |
| ``ev:quiet_spike`` | flag | +1 | スコア月の中に値動きの小さい大商い（\\|r\\| ≤ 2%） | 大口の需給（ブロック取引の代理） |
| ``ev:uc_hit`` / ``ev:lc_hit`` | flag | −1 / −1 | スコア月の中に値幅制限の上限 / 下限で引けた日がある | 張り付きが解けた後の反落 / 下落の続き |
| ``ev:uc_12m`` | flag | −1 | 過去 12 か月に上限で引けた日が 3 日以上 | 仕手株（operator stocks） |
| ``ev:neg_any`` | flag | −1 | （探索的）上の −1 のイベントのフラグ（``ev:msci_del_risk`` を除く）のどれかが立っている | 事前に −1 と置いたイベントをまとめて検出力を上げる |
| ``ev:pos_any`` | flag | +1 | （探索的）上の +1 のフラグ（``ev:prom_up``・``ev:msci_down``・``ev:news_up``・``ev:quiet_spike``）のどれか | 同上（+1 の側） |

時点の扱い（PIT）:

- CSV は読み込んだ直後に、日付の列のどれか 1 つでも :func:`auto_research.common.config.last_score_month` より後の行を
  落とす（封印。:func:`load_events`）。
- 営業日の暦は ``data.daily("ret").index``（封印済み）。イベントの日 ``d`` は、``d`` 以降の最初の営業日（位置 ``p``）の
  終値で分かったとみなす（:func:`event_positions`）。スコア月 ``t`` の最終営業日の位置を ``P_t`` とする。
- 「``n`` 営業日以内」は ``0 ≤ P_t − p ≤ n − 1``（``t`` の最終営業日を含む直近 ``n`` 営業日にイベントがある。
  :func:`day_window`）。「``k`` か月以内」は、イベントが初めて分かる月 ``m0``（``P_m ≥ p`` となる最初の月）から
  ``m0 + k − 1`` まで（:func:`month_window`）。「スコア月の中」は ``k = 1``。
- 使う日付: 権利落ち日（``capital_adjustments.date``。基準日の告知で事前に公表）、株数の変化が初めてデータに出た日
  （``share_count_events.date`` ≥ Datastream の効力日 ``event_date``）、保有パターンの公表日
  （``stake_change_events.public_date`` = ファイル月末 + 21 日、LODR の開示期限）、MSCI の効力発生日
  （``msci_review_events.date``。見直し月の中にあり、その月末のユニバースは見直し後の構成）、値幅制限・大商いの当日。
- 将来の値を使う列は使わない: ``share_count_events.reverted``（120 日先までの株数を見る掃除）と
  ``corporate_actions.subkind``（権利落ち後 120 日の株数の増加で株主割当と会社分割を分ける）。株主割当・会社分割は
  調整係数だけで分ける ``capital_adjustments`` の分類を使う。

Examples:
    >>> from auto_research_india.common import sig_events
    >>> specs = sig_events.specs()  # doctest: +SKIP
    >>> [s.name for s in specs][:3]  # doctest: +SKIP
    ['ev:bonus_split', 'ev:bonus_split_small', 'ev:rights']
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data

from .standalone import Spec

#: イベント表の CSV の場所
EVENTS_DIR: Path = config.ROOT / "experiments" / "event_studies" / "events"
#: 系統名
FAMILY: str = "events"
#: 無償増資・分割とみなす ``capital_adjustments`` の種類
BONUS_SPLIT_KINDS: tuple[str, ...] = ("split", "split_or_bonus", "bonus")
#: 小型株の規模区分（``data.monthly("size")``: 1 大型 / 2 中型 / 3 小型）
SMALL_SIZE: int = 3
#: MSCI の定期見直し（2・5・8・11 月）の前月
PRE_REVIEW_MONTHS: tuple[int, ...] = (1, 4, 7, 10)
#: 除外リスクとみなす浮動株時価総額の下位の割合
DEL_RISK_SHARE: float = 0.10
#: 仕手株とみなす過去 12 か月の上限張り付きの日数
UC_12M_MIN: int = 3
#: 年 4 か月だけ有効な ``ev:msci_del_risk`` の判定の下限（季節性の規定 36・24 か月を 4/12 に比例させた）
DEL_RISK_MIN_ACTIVE: int = 12
DEL_RISK_MIN_SUB: int = 8

#: 評価するシグナル: 名前 → (種類, 向き, 仮説)。順番は表と同じ
SIGNALS: dict[str, tuple[str, int, str]] = {
    "ev:bonus_split": (
        "flag",
        -1,
        "個人投資家の名目株価の選好 → 無償増資・分割の権利落ち後の下落（イベントスタディ −3.3%）",
    ),
    "ev:bonus_split_small": ("flag", -1, "同上（小型株に集中）"),
    "ev:rights": ("flag", -1, "株主割当の権利落ち後の下落"),
    "ev:demerger": ("flag", -1, "会社分割後の売り（指数・投信の処分）"),
    "ev:buyback": ("flag", -1, "自社株買いの決済で買付の支えが外れる"),
    "ev:issuance": ("flag", -1, "増資（QIP・優先割当）の後の低迷"),
    "ev:prom_cut": ("flag", -1, "プロモーターの売り（内部者の売買）"),
    "ev:prom_up": ("flag", 1, "プロモーターの買い増し（内部者の売買）"),
    "ev:govt_sale": ("flag", -1, "政府の持分売却（OFS）の供給"),
    "ev:msci_new": ("flag", -1, "MSCI 採用のプレミアムの剥落"),
    "ev:msci_up": ("flag", -1, "小型 → 標準の移動に伴う買いの行き過ぎの戻り"),
    "ev:msci_down": ("flag", 1, "標準 → 小型の移動に伴う売りの行き過ぎの戻り"),
    "ev:msci_del_risk": ("flag", -1, "MSCI の定期見直しでの除外の予想による売り"),
    "ev:results_pead": (
        "rank",
        1,
        "インドの決算後の遅い織り込み（決算期の大商いの日の反応）",
    ),
    "ev:news_up": ("flag", 1, "上昇を伴う大商いのニュースの遅い織り込み"),
    "ev:news_down": ("flag", -1, "下落を伴う大商いのニュースの遅い織り込み"),
    "ev:quiet_spike": (
        "flag",
        1,
        "値動きの小さい大商い（ブロック取引の代理）は大口の需給",
    ),
    "ev:uc_hit": ("flag", -1, "値幅制限の上限の張り付きが解けた後の反落"),
    "ev:lc_hit": ("flag", -1, "値幅制限の下限の張り付きの後の下落の続き"),
    "ev:uc_12m": ("flag", -1, "上限の張り付きを繰り返す仕手株（operator stocks）"),
    "ev:neg_any": (
        "flag",
        -1,
        (
            "（探索的）事前に −1 と置いたイベント（資本政策・持分・指数・値幅制限・下落の大商い）の"
            "どれかの後は弱い（まとめて検出力を上げる）"
        ),
    ),
    "ev:pos_any": (
        "flag",
        1,
        (
            "（探索的）事前に +1 と置いたイベント（プロモーターの買い・標準 → 小型・"
            "上昇の大商い・静かな大商い）のどれかの後は強い"
        ),
    ),
}
#: ``ev:neg_any`` に入れるフラグ（``ev:msci_del_risk`` は季節の状態なので除く。``ev:bonus_split_small`` は
#: ``ev:bonus_split`` に含まれる）
NEG_PARTS: tuple[str, ...] = (
    "ev:bonus_split",
    "ev:rights",
    "ev:demerger",
    "ev:buyback",
    "ev:issuance",
    "ev:prom_cut",
    "ev:govt_sale",
    "ev:msci_new",
    "ev:msci_up",
    "ev:news_down",
    "ev:uc_hit",
    "ev:lc_hit",
    "ev:uc_12m",
)
#: ``ev:pos_any`` に入れるフラグ
POS_PARTS: tuple[str, ...] = (
    "ev:prom_up",
    "ev:msci_down",
    "ev:news_up",
    "ev:quiet_spike",
)


# --------------------------------------------------------------------------- 読み込み（封印）
def load_events(
    name: str,
    date_cols: Sequence[str],
    events_dir: Path = EVENTS_DIR,
    last: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """イベント表の CSV を読み、すぐに封印する（日付の列のどれかが ``last`` より後、または欠損の行を落とす）。

    Args:
        name (str): ファイル名（拡張子なし。例 ``"capital_adjustments"``）。
        date_cols (Sequence[str]): 日付として読む列（すべて ``last`` 以下の行だけ残す）。
        events_dir (Path): CSV のフォルダ。
        last (pd.Timestamp | None): 残す最後の日付（既定は ``config.last_score_month()``）。

    Returns:
        pd.DataFrame: 封印済みのイベント表（``date_cols`` は datetime）。

    Examples:
        >>> ca = load_events("capital_adjustments", ["date"])  # doctest: +SKIP
        >>> bool(ca["date"].max() <= config.last_score_month())  # doctest: +SKIP
        True
    """
    last = config.last_score_month() if last is None else pd.Timestamp(last)
    df = pd.read_csv(events_dir / f"{name}.csv")
    keep = pd.Series(True, index=df.index)
    for c in date_cols:
        df[c] = pd.to_datetime(df[c])
        keep &= df[c].le(last).fillna(False)
    return df.loc[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- 時点の窓
def month_end_positions(days: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """各月の月末（キー）と、その月の最終営業日の暦の中の位置を返す。

    Args:
        days (pd.DatetimeIndex): 営業日の暦（昇順）。

    Returns:
        tuple[pd.DatetimeIndex, np.ndarray]: 月末の日付と、最終営業日の位置（昇順）。

    Examples:
        >>> d = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-28"])
        >>> me, pos = month_end_positions(pd.DatetimeIndex(d))
        >>> [str(x.date()) for x in me], pos.tolist()
        (['2020-01-31', '2020-02-29'], [1, 3])
    """
    last = data.month_end_last_day(days)
    return pd.DatetimeIndex(last.index), days.get_indexer(last.to_numpy())


def event_positions(
    dates: pd.Series | pd.DatetimeIndex, days: pd.DatetimeIndex
) -> np.ndarray:
    """イベントの日が分かる営業日（その日以降の最初の営業日）の位置を返す（暦の外は −1）。

    営業日でない日（土日の公表日など）は、次の営業日の終値で分かったとみなす。

    Args:
        dates (pd.Series | pd.DatetimeIndex): イベントの日。
        days (pd.DatetimeIndex): 営業日の暦（昇順）。

    Returns:
        np.ndarray: 位置（int）。暦の最初の日より前・最後の日より後は −1。

    Examples:
        >>> d = pd.DatetimeIndex(pd.to_datetime(["2020-01-03", "2020-01-06"]))  # 金・月
        >>> event_positions(pd.to_datetime(["2020-01-04", "2020-01-03", "2019-12-31"]), d).tolist()
        [1, 0, -1]
    """
    d = pd.DatetimeIndex(dates)
    p = days.searchsorted(d, side="left")
    ok = (d >= days[0]) & (p < len(days))
    return np.where(ok, p, -1).astype(int)


def day_window(
    pos: np.ndarray, month_pos: np.ndarray, n_days: int
) -> tuple[np.ndarray, np.ndarray]:
    """「``n_days`` 営業日以内」の窓: ``0 ≤ P_t − p ≤ n_days − 1`` となる月の範囲 ``[lo, hi)``。

    Args:
        pos (np.ndarray): イベントの位置（:func:`event_positions`。−1 は空の範囲にする）。
        month_pos (np.ndarray): 各月の最終営業日の位置（昇順）。
        n_days (int): 営業日数。

    Returns:
        tuple[np.ndarray, np.ndarray]: 各イベントの月の範囲の始まり（含む）と終わり（含まない）。

    Examples:
        >>> mp = np.array([19, 39, 59])  # 各月 20 営業日
        >>> lo, hi = day_window(np.array([19, 20, 0, -1]), mp, 20)
        >>> lo.tolist(), hi.tolist()
        ([0, 1, 0, 0], [1, 2, 1, 0])
    """
    pos = np.asarray(pos, dtype=int)
    lo = np.searchsorted(month_pos, pos, side="left")
    hi = np.searchsorted(month_pos, pos + n_days - 1, side="right")
    bad = pos < 0
    lo = np.where(bad, 0, lo)
    hi = np.where(bad, 0, np.maximum(hi, lo))
    return lo, hi


def month_window(
    pos: np.ndarray, month_pos: np.ndarray, n_months: int
) -> tuple[np.ndarray, np.ndarray]:
    """「``n_months`` か月以内」の窓: イベントが分かる最初の月から ``n_months`` か月の範囲 ``[lo, hi)``。

    Args:
        pos (np.ndarray): イベントの位置（:func:`event_positions`。−1 は空の範囲にする）。
        month_pos (np.ndarray): 各月の最終営業日の位置（昇順）。
        n_months (int): 月数（1 なら分かった月だけ）。

    Returns:
        tuple[np.ndarray, np.ndarray]: 各イベントの月の範囲の始まり（含む）と終わり（含まない）。

    Examples:
        >>> mp = np.array([19, 39, 59])
        >>> lo, hi = month_window(np.array([19, 20, 59, -1]), mp, 2)
        >>> lo.tolist(), hi.tolist()
        ([0, 1, 2, 0], [2, 3, 3, 0])
    """
    pos = np.asarray(pos, dtype=int)
    lo = np.searchsorted(month_pos, pos, side="left")
    hi = np.minimum(lo + n_months, len(month_pos))
    bad = pos < 0
    return np.where(bad, 0, lo), np.where(bad, 0, hi)


def window_panel(
    bids: np.ndarray | pd.Series,
    lo: np.ndarray,
    hi: np.ndarray,
    months: pd.DatetimeIndex,
    values: np.ndarray | None = None,
) -> pd.DataFrame:
    """各イベントを月の範囲 ``[lo, hi)`` に積み上げたパネル（件数、``values`` があれば値の和）。

    Args:
        bids (np.ndarray | pd.Series): イベントの銘柄。
        lo (np.ndarray): 月の範囲の始まり（``months`` の位置）。
        hi (np.ndarray): 月の範囲の終わり（含まない）。
        months (pd.DatetimeIndex): 月末のインデックス。
        values (np.ndarray | None): イベントの値（``None`` なら件数）。欠損の値は和に入れない。

    Returns:
        pd.DataFrame: 月末 × 銘柄。イベントの無い所（値がすべて欠損の所）は NaN。

    Examples:
        >>> m = pd.DatetimeIndex(pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]))
        >>> p = window_panel(np.array(["A", "A"]), np.array([0, 1]), np.array([2, 2]), m)
        >>> p["A"].tolist()
        [1.0, 2.0, nan]
    """
    bids = np.asarray(bids)
    n = np.clip(np.asarray(hi) - np.asarray(lo), 0, None).astype(int)
    total = int(n.sum())
    cols = pd.Index(sorted(set(bids.tolist())))
    if total == 0:
        return pd.DataFrame(np.nan, index=months, columns=cols)
    offs = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    m = np.repeat(np.asarray(lo), n) + offs
    v = (
        np.ones(total)
        if values is None
        else np.repeat(np.asarray(values, dtype=float), n)
    )
    df = pd.DataFrame({"m": m, "b": np.repeat(bids, n), "v": v})
    agg = df.groupby(["m", "b"])["v"].sum(min_count=1).unstack("b")
    agg.index = months[agg.index.to_numpy()]
    return agg.reindex(index=months, columns=cols)


def event_flags(
    events: pd.DataFrame,
    date_col: str,
    days: pd.DatetimeIndex,
    n: int,
    unit: str = "days",
    min_count: int = 1,
) -> pd.DataFrame:
    """イベント表から、スコア月 × 銘柄のフラグ（窓の中のイベントが ``min_count`` 件以上）を作る。

    Args:
        events (pd.DataFrame): ``bid`` と ``date_col`` を持つ表（封印済み）。
        date_col (str): 分かった日として使う列。
        days (pd.DatetimeIndex): 営業日の暦。
        n (int): 窓の長さ。
        unit (str): ``"days"``（営業日、:func:`day_window`）または ``"months"``（:func:`month_window`）。
        min_count (int): フラグを立てる件数の下限。

    Returns:
        pd.DataFrame: 月末（暦のすべての月）× イベントのあった銘柄の bool。

    Raises:
        ValueError: ``unit`` が ``"days"`` / ``"months"`` でないとき。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", "2020-03-31")
        >>> ev = pd.DataFrame({"bid": ["A"], "date": pd.to_datetime(["2020-01-31"])})
        >>> event_flags(ev, "date", days, 1, "months")["A"].tolist()
        [True, False, False]
    """
    months, mpos = month_end_positions(days)
    pos = event_positions(events[date_col], days)
    if unit == "days":
        lo, hi = day_window(pos, mpos, n)
    elif unit == "months":
        lo, hi = month_window(pos, mpos, n)
    else:
        raise ValueError(unit)
    cnt = window_panel(events["bid"].to_numpy(), lo, hi, months)
    return cnt.fillna(0.0) >= min_count


def union_flags(panels: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """フラグのパネルの和集合（インデックス・列は和集合にそろえ、無い所は False）。

    Args:
        panels (Sequence[pd.DataFrame]): bool のパネル。

    Returns:
        pd.DataFrame: どれかが真なら真。

    Examples:
        >>> a = pd.DataFrame({"A": [True, False]})
        >>> b = pd.DataFrame({"B": [False, True]})
        >>> union_flags([a, b]).values.tolist()
        [[True, False], [False, True]]
    """
    idx = panels[0].index
    cols = panels[0].columns
    for p in panels[1:]:
        idx = idx.union(p.index)
        cols = cols.union(p.columns)
    out = pd.DataFrame(False, index=idx, columns=cols)
    for p in panels:
        out |= p.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    return out


# --------------------------------------------------------------------------- 個別のシグナル
def results_pead_panel(
    spikes: pd.DataFrame,
    ret: pd.DataFrame,
    mkt: pd.Series,
    days: pd.DatetimeIndex,
    n_months: int = 3,
) -> pd.DataFrame:
    """決算期の大商いの日の、市場調整後リターンの和（過去 ``n_months`` か月、イベントの無い銘柄は NaN）。

    市場調整後リターンは大商いの当日の ``ret − mkt``（その日の終値で分かる）。窓は :func:`month_window`。

    Args:
        spikes (pd.DataFrame): ``bid``・``date`` を持つ決算期の大商いの表（``results_spikes``、封印済み）。
        ret (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        mkt (pd.Series): 営業日 → 市場の日次リターン（``data.daily("index")["cw_imi"]``）。
        days (pd.DatetimeIndex): 営業日の暦。
        n_months (int): 窓の月数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の和（窓の中に値のある大商いが無ければ NaN）。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", "2020-04-30")
        >>> ret = pd.DataFrame({"A": 0.0, "B": 0.0}, index=days)
        >>> ret.loc["2020-01-15", "A"] = 0.05
        >>> mkt = pd.Series(0.0, index=days)
        >>> mkt.loc["2020-01-15"] = 0.01
        >>> sp = pd.DataFrame({"bid": ["A"], "date": pd.to_datetime(["2020-01-15"])})
        >>> results_pead_panel(sp, ret, mkt, days)["A"].round(4).tolist()
        [0.04, 0.04, 0.04, nan]
    """
    r = ret.reindex(index=days)
    m = mkt.reindex(days).to_numpy(dtype=float)
    pos = event_positions(spikes["date"], days)
    col = r.columns.get_indexer(spikes["bid"])
    ok = (pos >= 0) & (col >= 0)
    arr = r.to_numpy(dtype=float)
    ar = np.full(len(spikes), np.nan)
    ar[ok] = arr[pos[ok], col[ok]] - m[pos[ok]]
    months, mpos = month_end_positions(days)
    lo, hi = month_window(pos, mpos, n_months)
    return window_panel(spikes["bid"].to_numpy(), lo, hi, months, values=ar)


def del_risk_flags(
    cap: pd.DataFrame,
    members: pd.DataFrame,
    months: Sequence[int] = PRE_REVIEW_MONTHS,
    share: float = DEL_RISK_SHARE,
) -> pd.DataFrame:
    """見直しの前月に、浮動株時価総額がユニバースの下位 ``share`` の銘柄のフラグ（他の月はすべて False）。

    Args:
        cap (pd.DataFrame): 月末 × 銘柄の浮動株時価総額（``data.monthly("cap")``）。
        members (pd.DataFrame): 月末 × 銘柄の構成フラグ（``data.members()``）。
        months (Sequence[int]): フラグを立てるスコア月の月（1・4・7・10 月）。
        share (float): 下位の割合（順位 / 銘柄数 ≤ ``share``）。

    Returns:
        pd.DataFrame: ``members`` と同じ形の bool。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> cap = pd.DataFrame([[float(i) for i in range(1, 21)]] * 2, index=idx)
        >>> mem = cap > 0
        >>> f = del_risk_flags(cap, mem)
        >>> f.sum(axis=1).tolist()
        [2, 0]
    """
    c = cap.reindex(index=members.index, columns=members.columns)
    c = c.where(members.astype(bool) & (c > 0))
    pct = c.rank(axis=1, pct=True)
    flag = (pct <= share).fillna(False)
    flag.loc[~flag.index.month.isin(list(months))] = False
    return flag.astype(bool)


# --------------------------------------------------------------------------- まとめ
@lru_cache(maxsize=1)
def event_panels() -> dict[str, pd.DataFrame]:
    """すべてのシグナルのパネル（モジュールの docstring の表）を作る。

    Returns:
        dict[str, pd.DataFrame]: 名前 → 月末 × 銘柄（フラグは bool、``ev:results_pead`` は float）。
        ユニバースで絞る前（評価の部品が構成銘柄・スコア月に絞る）。

    Examples:
        >>> p = event_panels()  # doctest: +SKIP
        >>> p["ev:bonus_split"].loc["2010"].sum().sum() > 0  # doctest: +SKIP
        True
    """
    days = data.daily("ret").index
    months, _ = month_end_positions(days)
    ca = load_events("capital_adjustments", ["date"])
    sc = load_events("share_count_events", ["date", "event_date"])
    st = load_events("stake_change_events", ["file_date", "public_date"])
    ms = load_events("msci_review_events", ["known", "date"])
    ch = load_events("circuit_hits", ["date"])
    vs = load_events("volume_spikes", ["date"])
    rs = load_events("results_spikes", ["date"])

    def fl(df: pd.DataFrame, col: str, n: int, unit: str) -> pd.DataFrame:
        return event_flags(df, col, days, n, unit)

    size = data.monthly("size").reindex(index=months)
    out: dict[str, pd.DataFrame] = {}
    bs = fl(ca[ca["kind"].isin(BONUS_SPLIT_KINDS)], "date", 20, "days")
    out["ev:bonus_split"] = bs
    small = size.reindex(index=bs.index, columns=bs.columns) == SMALL_SIZE
    out["ev:bonus_split_small"] = bs & small
    out["ev:rights"] = fl(ca[ca["kind"] == "rights_like"], "date", 20, "days")
    out["ev:demerger"] = fl(ca[ca["kind"] == "demerger_like"], "date", 60, "days")
    out["ev:buyback"] = fl(sc[sc["kind"] == "buyback"], "date", 20, "days")
    out["ev:issuance"] = fl(sc[sc["kind"] == "issue"], "date", 6, "months")
    for name, kind in (
        ("ev:prom_cut", "promoter_cut"),
        ("ev:prom_up", "promoter_up"),
        ("ev:govt_sale", "govt_sale"),
    ):
        out[name] = fl(st[st["kind"] == kind], "public_date", 3, "months")
    f, t = ms["from_size"], ms["to_size"]
    out["ev:msci_new"] = fl(ms[(f == 0) & t.isin([1, 2, 3])], "date", 3, "months")
    out["ev:msci_up"] = fl(ms[(f == 3) & t.isin([1, 2])], "date", 3, "months")
    out["ev:msci_down"] = fl(ms[f.isin([1, 2]) & (t == 3)], "date", 3, "months")
    out["ev:msci_del_risk"] = del_risk_flags(data.monthly("cap"), data.members())
    out["ev:results_pead"] = results_pead_panel(
        rs, data.daily("ret"), data.daily("index")["cw_imi"], days, 3
    )
    for name, kind in (
        ("ev:news_up", "news_up"),
        ("ev:news_down", "news_down"),
        ("ev:quiet_spike", "quiet"),
    ):
        out[name] = fl(vs[vs["kind"] == kind], "date", 1, "months")
    out["ev:uc_hit"] = fl(ch[ch["side"] == 1], "date", 1, "months")
    out["ev:lc_hit"] = fl(ch[ch["side"] == -1], "date", 1, "months")
    out["ev:uc_12m"] = event_flags(
        ch[ch["side"] == 1], "date", days, 12, "months", min_count=UC_12M_MIN
    )
    out["ev:neg_any"] = union_flags([out[k] for k in NEG_PARTS])
    out["ev:pos_any"] = union_flags([out[k] for k in POS_PARTS])
    return out


def specs() -> list[Spec]:
    """評価するシグナルの一覧（:data:`SIGNALS` の順）。

    ``ev:msci_del_risk`` は年 4 か月だけ有効なので、判定の下限（有効な月・サブ期間の月数）を
    :data:`DEL_RISK_MIN_ACTIVE`・:data:`DEL_RISK_MIN_SUB` にする。

    Returns:
        list[Spec]: :class:`auto_research_india.common.standalone.Spec` のリスト。

    Examples:
        >>> s = specs()  # doctest: +SKIP
        >>> {x.kind for x in s}  # doctest: +SKIP
        {'flag', 'rank'}
    """
    panels = event_panels()
    out = []
    for name, (kind, sign, hyp) in SIGNALS.items():
        kw: dict[str, int] = {}
        if name == "ev:msci_del_risk":
            kw = {"min_active": DEL_RISK_MIN_ACTIVE, "min_sub": DEL_RISK_MIN_SUB}
        out.append(
            Spec(name, FAMILY, panels[name], sign=sign, kind=kind, hypothesis=hyp, **kw)
        )
    return out
