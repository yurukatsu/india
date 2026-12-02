"""従業員口コミのセンチメント（13 項目）から月次スコアを作り、``input`` の alpha 形式で書き出す。

入力は ``data/sentiment/sentiment_score_all.csv``（企業 rcid × 口コミ月、2015-01〜2024-09）と、
``data/sentiment/factset_bid_map.csv``（BID → rcid の対応。``scripts/sentiment_match_candidates.py``
の候補を LLM で判定し、目視で修正したもの。``accepted`` 列が真の行だけ使う）。

データの性質（2026-12 の調査）:

- 13 項目の ``*_sentiment`` は月ごとの横断面標準化 **ではない**。月ごとの平均は -0.24〜+0.09、
  標準偏差は 0.83〜1.04 と揺れる。分散は口コミ件数 ``num_reviews`` とともに縮む
  （1 件の企業月で管理職項目の標準偏差 1.47、50 件超で 0.25）。口コミ 1 件ごとのスコアを
  企業月で平均した値とみなせるので、期間をまとめるときは ``num_reviews`` で加重平均する。
- 口コミ 1 件のノイズ分散（約 2.1、13 項目平均では約 0.44）に比べ、企業間の真の差の分散は小さい
  （0.04〜0.06、13 項目平均では約 0.008）。信頼度 0.5 には 40〜60 件が要る。

スコア（いずれも z 化しない素の値。高いほど従業員の評価が良い）:

| スコア | 定義 |
| --- | --- |
| ``sent12`` | 13 項目の単純平均を、直近 12 か月の口コミ件数で加重平均 |
| ``sent3`` | 同じく直近 3 か月 |
| ``sent_chg`` | ``sent3 - sent12``（直近の改善・悪化） |
| ``mgmt12`` | ``management_sentiment`` の 12 か月加重平均 |
| ``career12`` | ``career_advancement_sentiment`` の 12 か月加重平均 |
| ``culture12`` | ``culture_sentiment`` の 12 か月加重平均 |

タイミング: 口コミ月 :math:`m` のデータは、公表の遅れを保守的に見て **月 :math:`m+1` の末** から
使えるとする（``PUBLICATION_LAG = 1``）。したがって月末 :math:`t` のスコアは口コミ月
:math:`t-12..t-1`（3 か月版は :math:`t-3..t-1`）だけを使い、翌月 :math:`t+1` のリターンで評価する。
データが 2024-09 で終わるので、スコアは 2024-10 が最後になる（その後を古い値で埋めることはしない）。
窓がデータの開始（2015-01）より前にかかる月は欠損（12 か月版は 2016-01 から）。

最低口コミ件数: 窓の件数合計が ``MIN_REVIEWS[window]`` 未満なら欠損。12 か月は 30 件（13 項目平均の
信頼度 約 0.36、管理職項目で約 0.34）、3 か月は 15 件。これより緩めるとノイズが支配的になり、
厳しくするとユニバース内の銘柄が 100 前後まで減る。``sent_chg`` は両方の条件を満たす銘柄だけ。

BID ↔ rcid: 1 つの rcid に複数の BID が対応するのは、同じ発行体の別株式クラス（Tata Motors DVR）と、
時期の重ならない再上場（Hexaware、NIIT）だけ。対応表の ``valid_from`` / ``valid_to``（YYYYMM、空欄は
無制限）は **スコアの月** に適用する。LLM 判定の後で人手で直した箇所は ``MAP_OVERRIDES`` に理由とともに
置き、読み込み時に必ず上書きする（``data/`` は git 管理外なので、判断の記録はこのスクリプトに残す）。

時点の注意: 元データは後日のスナップショットで、ポイント・イン・タイムではない（社名は 2025 年以降の
名称、全期間でまとめて標準化されたとみられる）。削除・再採点された口コミは検出できない。
``PUBLICATION_LAG = 1`` はベンダーの公表時期の記載に基づくものではなく、仮定である。

Examples:
    全スコアを生成::

        uv run python scripts/build_sentiment.py

    期間を指定::

        uv run python scripts/build_sentiment.py --start 201601 --end 202410
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.dates import to_int
from alphaeval.ic import ic_summary, information_coefficient
from alphaeval.io import InputStore, load_score_panel, write_score_file

logger = logging.getLogger("build_sentiment")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_DATA_ROOT = Path("data")
GROUP = "sentiment"
SENTIMENT_FILE = Path("sentiment") / "sentiment_score_all.csv"
MAP_FILE = Path("sentiment") / "factset_bid_map.csv"

PUBLICATION_LAG = 1  # 口コミ月 m は月 m + PUBLICATION_LAG の末から使える
MIN_REVIEWS: dict[int, int] = {12: 30, 3: 15}  # 窓（月）→ 必要な口コミ件数の合計

SENTIMENT_DIMS: tuple[str, ...] = (
    "management_sentiment",
    "innovative_technology_sentiment",
    "work_life_balance_sentiment",
    "mentorship_sentiment",
    "career_advancement_sentiment",
    "diversity_and_inclusion_sentiment",
    "coworkers_sentiment",
    "compensation_sentiment",
    "culture_sentiment",
    "company_and_division_size_sentiment",
    "perks_and_benefits_sentiment",
    "onboarding_sentiment",
    "remote_work_sentiment",
)

DESCRIPTIONS: dict[str, str] = {
    "sent12": "13 項目の単純平均を、直近 12 か月の口コミ件数で加重平均（30 件以上）。本命",
    "sent3": "同じく直近 3 か月（15 件以上）",
    "sent_chg": "`sent3 - sent12`（直近の改善・悪化）",
    "mgmt12": "`management_sentiment` の 12 か月加重平均（30 件以上）",
    "career12": "`career_advancement_sentiment` の 12 か月加重平均（30 件以上）",
    "culture12": "`culture_sentiment` の 12 か月加重平均（30 件以上）",
}

# 参考比較に使う既存の口コミ系 alt ファクター（国内 z スコア、過去 3 か月の直近値）
ALT_FACTORS: dict[str, str] = {
    "alt1": "1_overall_rating",
    "alt2": "2_culture_and_values",
    "alt3": "3_work_life",
    "alt4": "4_senior_management",
}

# LLM 判定の後に人手で直した対応（bid → 上書きする列と理由）。load_bid_map が毎回適用する。
# valid_from / valid_to はスコアの月（YYYYMM）。
MAP_OVERRIDES: dict[str, dict[str, object]] = {
    "INDIOG1": {
        "accepted": False,
        "reason": "Ujjivan SFB（銀行）は Ujjivan Financial Services（持株会社、INDH3H1）と別法人で、"
        "202305〜202404 は両方が上場していた",
    },
    "INDB2D1": {
        "valid_to": 202305,
        "reason": "202306 から同じ BID が NIIT_LEARNING_SYSTEMS（分割新会社）。rcid は NIIT Ltd. で、"
        "その後は INDJJY1",
    },
    "INDDUD1": {
        "valid_from": 201902,
        "reason": "201901 までは KPIT_TECHNOLOGIES。rcid の Birlasoft Ltd. は当時非上場の別会社"
        "（Birlasoft (India)）で、2019-01 の統合後に上場会社が BIRLASOFT に改称",
    },
    "INDHHL1": {
        "valid_from": 202012,
        "reason": "202011 までは BHARTI_INFRATEL。rcid の Indus Towers は当時 Bharti Infratel が約 42% を"
        "持つ別法人の JV で、2020-11 の合併後に上場会社が INDUS_TOWERS に改称",
    },
    "INDEAB3": {
        "accepted": False,
        "reason": "Vodafone Idea の権利（ライツ）銘柄。本体 INDEAB1 と同じ発行体の二重計上になる",
    },
}


def load_sentiment(path: Path) -> pd.DataFrame:
    """センチメント CSV を読み、13 項目の単純平均 ``all`` と口コミ月の月末 ``date`` を付ける。

    Args:
        path (Path): ``sentiment_score_all.csv``。

    Returns:
        pd.DataFrame: ``rcid, date, num_reviews, all`` と 13 項目の列。``date`` は口コミ月の月末。

    Examples:
        >>> s = load_sentiment(Path("data/sentiment/sentiment_score_all.csv"))  # doctest: +SKIP
        >>> s["date"].max()  # doctest: +SKIP
        Timestamp('2024-09-30 00:00:00')
    """
    cols = ["rcid", "month", "num_reviews", *SENTIMENT_DIMS]
    s = pd.read_csv(path, usecols=cols)
    s["date"] = pd.PeriodIndex(s["month"], freq="M").to_timestamp(how="end").normalize()
    s["all"] = s[list(SENTIMENT_DIMS)].mean(axis=1)
    return s.drop(columns="month")


def parse_accepted(column: pd.Series) -> pd.Series:
    """``accepted`` 列を厳密に真偽値にする。空欄や解釈できない値はエラー。

    ``astype(bool)`` は NaN や文字列 ``"False"`` を真にしてしまうので使わない。

    Args:
        column (pd.Series): CSV から読んだ ``accepted`` 列（bool、または ``True``/``False``/``1``/``0``
            などの文字列）。

    Returns:
        pd.Series: bool の列。

    Raises:
        ValueError: 欠損または解釈できない値があるとき。

    Examples:
        >>> parse_accepted(pd.Series([True, "False", "1", 0])).tolist()
        [True, False, True, False]
        >>> parse_accepted(pd.Series([True, np.nan]))
        Traceback (most recent call last):
            ...
        ValueError: accepted に空欄または解釈できない値があります: [nan]
    """
    truth = {"true": True, "false": False, "1": True, "0": False}
    out = column.map(
        lambda v: v if isinstance(v, bool) else truth.get(str(v).strip().lower())
    )
    bad = column[out.isna()]
    if len(bad):
        raise ValueError(
            f"accepted に空欄または解釈できない値があります: {bad.unique().tolist()}"
        )
    return out.astype(bool)


def apply_overrides(
    mapping: pd.DataFrame, overrides: Mapping[str, Mapping[str, object]]
) -> pd.DataFrame:
    """人手の修正 ``overrides`` を対応表に上書きし、``override`` 列に理由を残す。

    Args:
        mapping (pd.DataFrame): ``bid`` と、上書きする列（``accepted``, ``valid_from``, ``valid_to`` など）
            を持つ対応表（採用・不採用の全行）。
        overrides (Mapping[str, Mapping[str, object]]): bid → ``{列: 値, ..., "reason": 理由}``。

    Returns:
        pd.DataFrame: 上書き後の表（元の表は変えない）。

    Raises:
        ValueError: ``overrides`` の bid が対応表に無い、または 1 行に定まらないとき。

    Examples:
        >>> m = pd.DataFrame({"bid": ["A", "B"], "accepted": [True, True],
        ...                   "valid_from": [np.nan, np.nan]})
        >>> out = apply_overrides(m, {"B": {"valid_from": 202001, "reason": "renamed"}})
        >>> out["valid_from"].tolist(), out["override"].tolist()
        ([nan, 202001.0], [nan, 'renamed'])
    """
    out = mapping.copy()
    if "override" not in out.columns:
        out["override"] = np.nan
    out["override"] = out["override"].astype(object)
    for bid, fields in overrides.items():
        idx = out.index[out["bid"] == bid]
        if len(idx) != 1:
            raise ValueError(
                f"上書き対象の {bid} が対応表で 1 行に定まりません（{len(idx)} 行）"
            )
        for col, value in fields.items():
            out.loc[idx, "override" if col == "reason" else col] = value
    return out


def load_bid_map(
    path: Path, overrides: Mapping[str, Mapping[str, object]] = MAP_OVERRIDES
) -> pd.DataFrame:
    """BID ↔ rcid の対応表を読み、``overrides`` を当てて採用行（``accepted``）だけを返す。

    Args:
        path (Path): ``factset_bid_map.csv``（``bid, rcid, accepted, valid_from, valid_to`` を含む）。
        overrides (Mapping[str, Mapping[str, object]]): 人手の修正（既定は :data:`MAP_OVERRIDES`）。

    Returns:
        pd.DataFrame: ``bid, rcid, valid_from, valid_to``（``valid_*`` は YYYYMM の float、NaN は無制限）。

    Raises:
        ValueError: ``accepted`` に空欄・解釈できない値があるとき。

    Examples:
        >>> m = load_bid_map(Path("data/sentiment/factset_bid_map.csv"))  # doctest: +SKIP
        >>> m.columns.tolist()  # doctest: +SKIP
        ['bid', 'rcid', 'valid_from', 'valid_to']
    """
    m = pd.read_csv(path)
    m["accepted"] = parse_accepted(m["accepted"])
    m = apply_overrides(m, overrides)
    m = m[m["accepted"].astype(bool) & m["rcid"].notna()]
    m = m.assign(
        rcid=m["rcid"].astype("int64"),
        valid_from=pd.to_numeric(m["valid_from"]).astype(float),
        valid_to=pd.to_numeric(m["valid_to"]).astype(float),
    )
    return m[["bid", "rcid", "valid_from", "valid_to"]].reset_index(drop=True)


def monthly_panels(
    data: pd.DataFrame, column: str, dates: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """縦持ちの企業月データを、件数加重の和と件数のワイドパネル（口コミ月の月末 × rcid）にする。

    口コミの無い月は和・件数とも 0（その月の口コミが 0 件という意味）。

    Args:
        data (pd.DataFrame): ``rcid, date, num_reviews`` と ``column`` を持つ表。
        column (str): 集計する列。
        dates (pd.DatetimeIndex): 出力の月末インデックス（データの全期間を覆う連続した月末）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(sum(value × num_reviews), sum(num_reviews))``。

    Examples:
        >>> d = pd.DataFrame({"rcid": [1, 1], "num_reviews": [2, 1], "x": [1.0, -2.0],
        ...                   "date": pd.to_datetime(["2020-01-31", "2020-03-31"])})
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> wsum, n = monthly_panels(d, "x", idx)
        >>> wsum[1].tolist(), n[1].tolist()
        ([2.0, 0.0, -2.0], [2.0, 0.0, 1.0])
    """
    w = data.assign(_w=data[column] * data["num_reviews"])
    wsum = w.pivot_table(index="date", columns="rcid", values="_w", aggfunc="sum")
    n = w.pivot_table(index="date", columns="rcid", values="num_reviews", aggfunc="sum")
    wsum = wsum.reindex(dates).fillna(0.0).astype(float)
    n = n.reindex(index=dates, columns=wsum.columns).fillna(0.0).astype(float)
    return wsum, n


def review_weighted_mean(
    wsum: pd.DataFrame, counts: pd.DataFrame, window: int, min_reviews: int
) -> pd.DataFrame:
    """件数加重の移動平均。窓の件数合計が ``min_reviews`` 未満、または窓が満たない月は NaN。

    Args:
        wsum (pd.DataFrame): 月末 × 銘柄の ``sum(value × num_reviews)``（口コミの無い月は 0）。
        counts (pd.DataFrame): 同じ形の口コミ件数（無い月は 0）。
        window (int): 窓の長さ（月）。
        min_reviews (int): 窓に必要な口コミ件数の合計。

    Returns:
        pd.DataFrame: :math:`\\sum_k v_k n_k / \\sum_k n_k`（窓 ``window`` か月、行 ``t`` は ``t`` までを含む）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> ws = pd.DataFrame({"A": [3.0, 0.0, 1.0]}, index=idx)
        >>> n = pd.DataFrame({"A": [3.0, 0.0, 1.0]}, index=idx)
        >>> review_weighted_mean(ws, n, window=2, min_reviews=1)["A"].tolist()
        [nan, 1.0, 1.0]
        >>> review_weighted_mean(ws, n, window=2, min_reviews=2)["A"].tolist()
        [nan, 1.0, nan]
    """
    s = wsum.rolling(window, min_periods=window).sum()
    n = counts.rolling(window, min_periods=window).sum()
    return (s / n.where(n > 0)).where(n >= min_reviews)


def apply_publication_lag(
    panel: pd.DataFrame, lag: int = PUBLICATION_LAG
) -> pd.DataFrame:
    """口コミ月の月末インデックスを、そのデータが使える月の月末にずらす（``lag`` か月後）。

    インデックスは ``lag`` か月だけ先に延び、最後の口コミ月 + ``lag`` までになる。

    Args:
        panel (pd.DataFrame): 口コミ月の月末 × 銘柄（連続した月末）。
        lag (int): 公表ラグ（月）。

    Returns:
        pd.DataFrame: 行 ``t`` に口コミ月 ``t - lag`` までの値を置いたパネル。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> p = pd.DataFrame({"A": [1.0, 2.0]}, index=idx)
        >>> out = apply_publication_lag(p, 1)
        >>> [d.strftime("%Y-%m") for d in out.index], out["A"].tolist()
        (['2020-02', '2020-03'], [1.0, 2.0])
    """
    out = panel.copy()
    out.index = (panel.index.to_period("M") + lag).to_timestamp(how="end").normalize()
    return out


def rcid_to_bid(panel: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """rcid の列を BID の列に付け替える。``valid_from`` / ``valid_to`` の外の月は NaN。

    Args:
        panel (pd.DataFrame): 月末 × rcid。
        mapping (pd.DataFrame): :func:`load_bid_map` の出力。

    Returns:
        pd.DataFrame: 月末 × BID（1 つの rcid が複数の BID に対応してよい）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> p = pd.DataFrame({7: [1.0, 2.0]}, index=idx)
        >>> m = pd.DataFrame({"bid": ["A", "B"], "rcid": [7, 7],
        ...                   "valid_from": [np.nan, 202002], "valid_to": [202001, np.nan]})
        >>> rcid_to_bid(p, m).to_dict("list")
        {'A': [1.0, nan], 'B': [nan, 2.0]}
    """
    ym = pd.Series([to_int(d) for d in panel.index], index=panel.index)
    cols = {}
    for row in mapping.itertuples(index=False):
        if row.rcid not in panel.columns:
            continue
        ok = pd.Series(True, index=panel.index)
        if pd.notna(row.valid_from):
            ok &= ym >= int(row.valid_from)
        if pd.notna(row.valid_to):
            ok &= ym <= int(row.valid_to)
        cols[row.bid] = panel[row.rcid].where(ok)
    return pd.DataFrame(cols, index=panel.index)


def build_scores(
    data: pd.DataFrame,
    mapping: pd.DataFrame,
    lag: int = PUBLICATION_LAG,
    min_reviews: Mapping[int, int] = MIN_REVIEWS,
) -> dict[str, pd.DataFrame]:
    """6 本のスコアを作る（ユニバースで絞る前、公表ラグ適用後）。

    ``sent_chg`` は ``sent3`` と ``sent12`` の両方が最低件数を満たす銘柄・月だけ値を持つ。

    Args:
        data (pd.DataFrame): :func:`load_sentiment` の出力。
        mapping (pd.DataFrame): :func:`load_bid_map` の出力。
        lag (int): 公表ラグ（月）。
        min_reviews (Mapping[int, int]): 窓（月）→ 必要な口コミ件数（キー 12 と 3 が必要）。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → 月末（使える月）× BID。

    Examples:
        >>> scores = build_scores(load_sentiment(path), load_bid_map(map_path))  # doctest: +SKIP
        >>> sorted(scores)  # doctest: +SKIP
        ['career12', 'culture12', 'mgmt12', 'sent12', 'sent3', 'sent_chg']
    """
    data = data[data["rcid"].isin(mapping["rcid"])]
    dates = pd.date_range(data["date"].min(), data["date"].max(), freq="M")

    def wmean(column: str, window: int) -> pd.DataFrame:
        """``column`` の ``window`` か月・件数加重の移動平均（口コミ月 × rcid、ラグ適用前）。

        Args:
            column (str): ``data`` の列名（``all`` または 13 項目のいずれか）。
            window (int): 窓の長さ（月）。``min_reviews`` のキーであること。

        Returns:
            pd.DataFrame: :func:`review_weighted_mean` の出力。

        Examples:
            >>> wmean("all", 12)  # doctest: +SKIP
        """
        wsum, n = monthly_panels(data, column, dates)
        return review_weighted_mean(wsum, n, window, min_reviews[window])

    raw = {
        "sent12": wmean("all", 12),
        "sent3": wmean("all", 3),
        "mgmt12": wmean("management_sentiment", 12),
        "career12": wmean("career_advancement_sentiment", 12),
        "culture12": wmean("culture_sentiment", 12),
    }
    raw["sent_chg"] = raw["sent3"] - raw["sent12"]
    order = ["sent12", "sent3", "sent_chg", "mgmt12", "career12", "culture12"]
    return {k: rcid_to_bid(apply_publication_lag(raw[k], lag), mapping) for k in order}


def restrict(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """ユニバースの構成銘柄・期間に絞る。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄のスコア。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。

    Returns:
        pd.DataFrame: ``universe`` と同じ形で、非構成銘柄・スコアの無い月は NaN。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> u = pd.DataFrame({"A": [0.5], "B": [np.nan]}, index=idx)
        >>> p = pd.DataFrame({"A": [1.0], "B": [2.0]}, index=idx)
        >>> restrict(p, u).to_dict("list")
        {'A': [1.0], 'B': [nan]}
    """
    p = panel.reindex(index=universe.index, columns=universe.columns)
    return p.where(universe.notna()).replace([np.inf, -np.inf], np.nan)


def reference_stats(
    scores: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
    fwd: pd.DataFrame,
    alt: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """参考用の統計: 銘柄数・時価ウェイトのカバレッジ・翌月リターンとの順位 IC・alt との相関。

    Args:
        scores (Mapping[str, pd.DataFrame]): ユニバースで絞ったスコア。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト。
        fwd (pd.DataFrame): 月末 × 銘柄の翌月リターン（行 ``t`` = ``t+1`` 月のリターン）。
        alt (Mapping[str, pd.DataFrame]): 比較する alt ファクター名 → 月末 × 銘柄。

    Returns:
        pd.DataFrame: スコアごとに ``n``（銘柄数の平均）、``wcov``（ウェイトのカバレッジ平均）、
        ``ic``、``ic_t``、``months`` と、alt ごとの横断面順位相関の平均 ``rho_{alt}``。

    Examples:
        >>> stats = reference_stats(scores, univ, fwd, alt)  # doctest: +SKIP
    """
    w = universe.div(universe.sum(axis=1), axis=0)
    rows = {}
    for name, p in scores.items():
        valid = p.notna().any(axis=1)
        p = p[valid]
        ic = information_coefficient(p, fwd, universe=universe.loc[p.index])
        s = ic_summary(ic)
        row = {
            "n": p.notna().sum(axis=1).mean(),
            "wcov": w.loc[p.index].where(p.notna()).sum(axis=1).mean(),
            "ic": s["mean"],
            "ic_t": s["t_stat"],
            "months": s["n"],
        }
        for a, ap in alt.items():
            rho = information_coefficient(p, ap.reindex(p.index), min_obs=20)
            row[f"rho_{a}"] = rho.mean()
        rows[name] = row
    return pd.DataFrame(rows).T


def write_scores(
    scores: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
    dest_root: Path,
    stats: pd.DataFrame | None = None,
) -> None:
    """ユニバースの構成銘柄に絞って ``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄（:func:`restrict` 済み）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。
        dest_root (Path): ``alpha/sentiment`` ディレクトリ。
        stats (pd.DataFrame | None): :func:`reference_stats` の出力（README の参考表に使う）。

    Returns:
        None

    Examples:
        >>> write_scores(scores, univ, Path("input/msci_india_imi/alpha/sentiment"))  # doctest: +SKIP
    """
    lines = []
    for name, p in scores.items():
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, v)
            n += 1
            first = first or to_int(date)
            last = to_int(date)
            cov.append(len(v) / universe.loc[date].notna().sum())
        logger.info(
            "%s: %d ファイル（%s〜%s）、カバレッジ平均 %.3f",
            name,
            n,
            first,
            last,
            np.mean(cov),
        )
        lines.append(
            f"| `{name}` | {DESCRIPTIONS[name]} | {first}〜{last} | {np.mean(cov):.3f} |"
        )
    ref = ""
    if stats is not None:
        alt_cols = [c for c in stats.columns if c.startswith("rho_")]
        head = (
            "| スコア | 銘柄数 | 時価カバレッジ | 順位 IC | t | 月数 | "
            + " | ".join(f"ρ {ALT_FACTORS[c[4:]]}" for c in alt_cols)
        )
        ref_lines = [head + " |", "|" + " --- |" * (6 + len(alt_cols))]
        for name, r in stats.iterrows():
            ref_lines.append(
                f"| `{name}` | {r['n']:.0f} | {r['wcov']:.2f} | {r['ic']:+.4f} | "
                f"{r['ic_t']:+.2f} | {r['months']:.0f} | "
                + " | ".join(f"{r[c]:+.2f}" for c in alt_cols)
                + " |"
            )
        ref = (
            "\n## 参考（ビルド時の簡易チェック）\n\n"
            "銘柄数・時価カバレッジ（ユニバースウェイトのうちスコアのある割合）は月平均。順位 IC は "
            "`risk_models/GEMLT/return` の `fwd_rtn_1m` とのスピアマン相関の月平均と t 値。"
            "ρ は既存の口コミ系 alt ファクター（`alpha/alt/{1..4}`、国内 z スコア）との横断面順位相関の"
            "月平均（共通銘柄 20 以上の月）。評価の本番ではない。\n\n"
            + "\n".join(ref_lines)
            + "\n"
        )
    (dest_root / "README.md").write_text(
        "# 従業員口コミセンチメント（sentiment）\n\n"
        "`scripts/build_sentiment.py` で `data/sentiment/sentiment_score_all.csv`（企業 × 口コミ月の 13 項目"
        "センチメント、2015-01〜2024-09）から生成。BID との対応は `data/sentiment/factset_bid_map.csv` の "
        "`accepted` 行（候補生成 `scripts/sentiment_match_candidates.py` + LLM 判定 + 目視修正）。"
        "目視修正は `build_sentiment.py` の `MAP_OVERRIDES` に理由とともに置き、読み込み時に上書きする。"
        "外資系の親会社（3M Co.、Nestlé SA など）は対応させていない。\n\n"
        f"- 公表ラグ: 口コミ月 m は月 m+{PUBLICATION_LAG} の末から使う（`PUBLICATION_LAG`）。"
        "月末 t のファイルは口コミ月 t-1 までのデータだけを使う。\n"
        "- 期間の集計は口コミ件数 `num_reviews` による加重平均（元データは月ごとの横断面標準化ではなく、"
        "口コミ単位のスコアを企業月で平均した値とみなせる）。\n"
        f"- 最低件数: 12 か月窓で {MIN_REVIEWS[12]} 件、3 か月窓で {MIN_REVIEWS[3]} 件（口コミ 1 件のノイズが"
        "大きく、信頼度 0.5 には 40〜60 件が要るため）。\n"
        "- データが 2024-09 で終わるため、スコアは 2024-10 まで。z 化しない素の値（高いほど評価が良い）。"
        "各月ユニバースの構成銘柄に絞る。\n\n"
        "| スコア | 定義 | 期間 | カバレッジ |\n| --- | --- | --- | --- |\n"
        + "\n".join(lines)
        + "\n"
        + CAVEATS
        + ref,
        encoding="utf-8",
    )


CAVEATS = (
    "\n## 注意\n\n"
    "- **ポイント・イン・タイムではない**: 元データは後日のスナップショット（社名は 2025 年以降の名称、"
    "全期間でまとめて標準化されたとみられる）。削除・再採点された口コミは検出できない。公表ラグ 1 か月は"
    "ベンダーの公表時期の記載に基づくものではなく仮定。横断面の順位への影響は小さいと見ているが、"
    "過去の値は当時そのまま見えていたものではない。\n"
    "- **社名変更・合併をまたぐ銘柄**: rcid が指す会社と上場銘柄が一致するスコアの月からだけ対応させる。"
    "`INDDUD1`（KPIT Technologies → Birlasoft）は 201902 から、`INDHHL1`（Bharti Infratel → "
    "Indus Towers）は 202012 から、`INDB2D1`（NIIT）は 202305 まで。開始直後の 12 か月窓には、"
    "統合前の（今はその銘柄の一部になった）会社の口コミが入る。"
    "`INDB021`（Motherson Sumi Systems → Samvardhana Motherson International）は、"
    "Samvardhana Motherson の名の事業会社（SMRC、SMP など）が統合前から MSSL の子会社だったので"
    "全期間対応させている。\n"
    "- **同じ発行体の複数銘柄**: Tata Motors の DVR（`INDEKY1`）は本体 `INDACB1` と同じ値を持つ"
    "（既存の `alt`・`reprisk`・`composite` と同じ扱い）。発行体単位で数えたい場合は下流で重複を除く。"
    "Vodafone Idea の権利銘柄（`INDEAB3`）は除いた。\n"
    "- カバレッジは元データ次第で、HDFC Bank、Bajaj Finance、SBI、Wipro などの大型株は元データに無い。"
    "Hindustan Unilever、Nestlé India などは外資系親会社しか無いので対応させていない。\n"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``input_root``, ``data_root``, ``start``, ``end``, ``no_reference``。

    Examples:
        >>> parse_args(["--start", "201601"]).start
        201601
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--start", type=int, default=201501)
    p.add_argument("--end", type=int, default=202607)
    p.add_argument(
        "--no-reference",
        action="store_true",
        help="README の参考統計（IC・alt との相関）を計算しない",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        None

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    store = InputStore(args.input_root)
    universe = store.universe(args.start, args.end)
    data = load_sentiment(args.data_root / SENTIMENT_FILE)
    mapping = load_bid_map(args.data_root / MAP_FILE)
    logger.info("対応 BID %d（rcid %d）", len(mapping), mapping["rcid"].nunique())
    scores = {k: restrict(v, universe) for k, v in build_scores(data, mapping).items()}
    stats = None
    if not args.no_reference:
        fwd = store.returns("GEMLT", "fwd_rtn_1m", args.start, args.end)
        alt = {
            k: load_score_panel(
                args.input_root / "alpha" / "alt" / d, args.start, args.end
            )
            for k, d in ALT_FACTORS.items()
        }
        stats = reference_stats(scores, universe, fwd, alt)
        logger.info("参考統計\n%s", stats.round(4).to_string())
    write_scores(scores, universe, args.input_root / "alpha" / GROUP, stats)


if __name__ == "__main__":
    main()
