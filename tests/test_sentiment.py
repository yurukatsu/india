"""``scripts/sentiment_match_candidates.py``（社名の正規化と候補生成）と
``scripts/build_sentiment.py``（公表ラグ・件数加重の移動平均・最低件数）のテスト。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


def _load_module() -> ModuleType:
    """スクリプトをモジュールとして読み込む。

    Returns:
        ModuleType: ``sentiment_match_candidates`` モジュール。
    """
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "sentiment_match_candidates.py"
    )
    spec = importlib.util.spec_from_file_location("sentiment_match_candidates", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["sentiment_match_candidates"] = module
    spec.loader.exec_module(module)
    return module


smc = _load_module()


def _load_build() -> ModuleType:
    """``scripts/build_sentiment.py`` をモジュールとして読み込む。

    Returns:
        ModuleType: ``build_sentiment`` モジュール。
    """
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_sentiment.py"
    spec = importlib.util.spec_from_file_location("build_sentiment", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_sentiment"] = module
    spec.loader.exec_module(module)
    return module


bs = _load_build()


@pytest.mark.parametrize(
    ("barra", "factset"),
    [
        ("MULTI_CMDTY_EXCH_INDIA", "Multi Commodity Exchange of India Ltd."),
        ("SUN_PHARMACEUTICAL_IND", "Sun Pharmaceutical Industries Ltd."),
        ("CONTAINER_CORP_OF_INDIA", "Container Corp. of India Ltd."),
        ("LARSEN_&_TOUBRO", "Larsen & Toubro Ltd."),
    ],
)
def test_normalize_barra_matches_factset(barra: str, factset: str) -> None:
    """Barra の略記名と FactSet の正式名が、略語展開・前方一致で高いトークン F1 になる。

    Args:
        barra (str): Barra 形式の名前。
        factset (str): センチメント側の社名。
    """
    a, b = smc.normalize_tokens(barra), smc.normalize_tokens(factset)
    idf = smc.compute_idf([a, b, ["other"]])
    assert smc.token_f1(a, b, idf) > 0.9


def test_datastream_status_suffix_removed() -> None:
    """Datastream 名の ``DEAD - ...`` 注記と ``(NSE)`` は比較から除かれる。"""
    assert smc.normalize_tokens("RELIANCE CAPITAL DEAD - DELIST.13/02/25") == [
        "reliance",
        "capital",
    ]
    assert smc.normalize_tokens("TATA STEEL (NSE)") == ["tata", "steel"]


def test_acronym() -> None:
    """``Corp`` を残した頭字語で ``HDFC`` / ``NTPC`` が拾える。"""
    assert smc.acronym("Housing Development Finance Corp. Ltd.") == "hdfc"
    assert smc.acronym_match(["ntpc"], smc.acronym("National Thermal Power Corp. Ltd."))


def _toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """小さな BID 表とセンチメント企業表を作る。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``bids``（:func:`load_bid_names` 形式）と ``ents``。
    """
    bids = pd.DataFrame(
        {
            "bid": ["INDAAA1", "INDBBB1", "INDCCC1", "INDDDD1"],
            "univ_names": [
                "INFOSYS",
                "RELIANCE_INDUSTRIES",
                "3M_INDIA",
                "ZZQX_UNKNOWN",
            ],
            "ds_names": ["INFOSYS", "RELIANCE INDUSTRIES", "3M INDIA", ""],
            "gics_sector": ["45", "10", "20", "20"],
            "univ_first": [200301] * 4,
            "univ_last": [202607] * 4,
        }
    )
    ents = pd.DataFrame(
        {
            "rcid": [1, 2, 3, 4, 5],
            "company": [
                "Infosys Ltd.",
                "Reliance Industries Ltd.",
                "Reliance Capital Ltd.",
                "Reliance, Inc.",
                "3M Co.",
            ],
            "factset_entity_id": ["A", "B", "C", "D", "E"],
            "ultimate_parent_rcid": [1, 2, 3, 4, 5],
            "ultimate_parent_factset_entity_id": ["A", "B", "C", "D", "E"],
            "parent_company": ["(self)"] * 5,
            "n_reviews": [100, 50, 10, 5, 80],
            "n_months": [10] * 5,
            "sent_first": ["2015-01"] * 5,
            "sent_last": ["2024-09"] * 5,
        }
    )
    return bids, ents


def test_generate_candidates_ranks_exact_name_first() -> None:
    """正式名が一致する企業が 1 位、同じ語で始まる別会社はそれより下位になる。"""
    bids, ents = _toy()
    c = smc.generate_candidates(bids, ents, top_k=3)
    top = c.loc[c["rank"] == 1].set_index("bid")
    assert top.loc["INDAAA1", "rcid"] == 1
    assert top.loc["INDBBB1", "rcid"] == 2
    assert (
        top.loc["INDBBB1", "score"]
        > c.loc[(c["bid"] == "INDBBB1") & (c["rcid"] == 3), "score"].iat[0]
    )
    # 3M India は 3M Co.（親会社）が候補に上がる（判定は後段）
    assert 5 in set(c.loc[c["bid"] == "INDCCC1", "rcid"])


def test_assemble_and_batches(tmp_path: Path) -> None:
    """候補の無い BID も表に残り、バッチには閾値以上の BID だけが入る。

    Args:
        tmp_path (Path): pytest の一時ディレクトリ。
    """
    bids, ents = _toy()
    c = smc.generate_candidates(bids, ents, top_k=3)
    table = smc.assemble(c, bids, ents)
    assert set(table["bid"]) == set(bids["bid"])
    paths = smc.write_batches(table, tmp_path, min_score=0.6, batch_size=1)
    got = pd.concat([pd.read_csv(p) for p in paths])
    assert "INDAAA1" in set(got["bid"])
    assert "INDDDD1" not in set(got["bid"])
    assert all(pd.read_csv(p)["bid"].nunique() == 1 for p in paths)


def _long() -> pd.DataFrame:
    """2 社 × 4 か月の縦持ちセンチメント（:func:`build_sentiment.load_sentiment` 形式の一部）。

    rcid 1 は毎月口コミがあり、rcid 2 は 1 月と 3 月だけ。

    Returns:
        pd.DataFrame: ``rcid, date, num_reviews, x``。
    """
    return pd.DataFrame(
        {
            "rcid": [1, 1, 1, 1, 2, 2],
            "date": pd.to_datetime(
                [
                    "2020-01-31",
                    "2020-02-29",
                    "2020-03-31",
                    "2020-04-30",
                    "2020-01-31",
                    "2020-03-31",
                ]
            ),
            "num_reviews": [1, 3, 2, 4, 5, 1],
            "x": [1.0, -1.0, 0.5, 2.0, 0.2, -0.4],
        }
    )


def test_review_weighted_mean_matches_pooled_mean() -> None:
    """窓の値は口コミ件数で加重した平均で、口コミの無い月は件数 0 として扱う。"""
    data = _long()
    dates = pd.date_range("2020-01-31", periods=4, freq="M")
    wsum, n = bs.monthly_panels(data, "x", dates)
    out = bs.review_weighted_mean(wsum, n, window=2, min_reviews=1)
    # rcid 1、2020-02: (1*1 + (-1)*3) / 4
    assert out.loc["2020-02-29", 1] == pytest.approx(-0.5)
    # rcid 2、2020-02: 1 月の 5 件だけ
    assert out.loc["2020-02-29", 2] == pytest.approx(0.2)
    # rcid 2、2020-04: 3 月の 1 件だけ
    assert out.loc["2020-04-30", 2] == pytest.approx(-0.4)
    # 窓が満たない最初の月は欠損
    assert out.loc["2020-01-31"].isna().all()


def test_min_reviews_masks_thin_windows() -> None:
    """窓の件数合計が ``min_reviews`` 未満なら欠損、ちょうどなら残る。"""
    data = _long()
    dates = pd.date_range("2020-01-31", periods=4, freq="M")
    wsum, n = bs.monthly_panels(data, "x", dates)
    out = bs.review_weighted_mean(wsum, n, window=2, min_reviews=4)
    assert out.loc["2020-02-29", 1] == pytest.approx(-0.5)  # 1 + 3 = 4 件
    assert np.isnan(out.loc["2020-04-30", 2])  # 0 + 1 = 1 件
    assert out.loc["2020-02-29", 2] == pytest.approx(0.2)  # 5 件


def test_publication_lag_has_no_lookahead() -> None:
    """ラグ 1 なら月末 t のスコアは口コミ月 t-1 までだけを使う（t の口コミを変えても不変）。"""
    data = _long()
    dates = pd.date_range("2020-01-31", periods=4, freq="M")

    def score(d: pd.DataFrame) -> pd.DataFrame:
        """ラグ適用後の 2 か月加重平均。

        Args:
            d (pd.DataFrame): 縦持ちデータ。

        Returns:
            pd.DataFrame: 月末（使える月）× rcid。
        """
        wsum, n = bs.monthly_panels(d, "x", dates)
        return bs.apply_publication_lag(bs.review_weighted_mean(wsum, n, 2, 1), lag=1)

    base = score(data)
    assert base.index[-1] == pd.Timestamp("2020-05-31")
    # 2020-03 末のスコア = 口コミ月 1〜2 月の加重平均
    assert base.loc["2020-03-31", 1] == pytest.approx(-0.5)
    shocked = data.copy()
    shocked.loc[shocked["date"] == "2020-03-31", "x"] = 100.0
    after = score(shocked)
    pd.testing.assert_series_equal(
        base.loc[:"2020-03-31", 1], after.loc[:"2020-03-31", 1]
    )
    assert after.loc["2020-04-30", 1] != base.loc["2020-04-30", 1]


def test_rcid_to_bid_respects_validity_and_share_classes() -> None:
    """1 つの rcid を複数 BID に配り、``valid_from`` / ``valid_to`` の外は欠損にする。"""
    idx = pd.date_range("2020-01-31", periods=3, freq="M")
    panel = pd.DataFrame({1: [1.0, 2.0, 3.0], 9: [0.0, 0.0, 0.0]}, index=idx)
    mapping = pd.DataFrame(
        {
            "bid": ["OLD", "NEW", "DVR", "NOPE"],
            "rcid": [1, 1, 1, 5],
            "valid_from": [np.nan, 202003, np.nan, np.nan],
            "valid_to": [202002, np.nan, np.nan, np.nan],
        }
    )
    out = bs.rcid_to_bid(panel, mapping)
    assert out["OLD"].tolist()[:2] == [1.0, 2.0] and np.isnan(out["OLD"].iloc[2])
    assert out["NEW"].isna().iloc[:2].all() and out["NEW"].iloc[2] == 3.0
    assert out["DVR"].tolist() == [1.0, 2.0, 3.0]
    assert "NOPE" not in out.columns


def _toy_sentiment(months: int = 16) -> pd.DataFrame:
    """:func:`build_sentiment.load_sentiment` 形式の 2 社 × ``months`` か月のデータ。

    rcid 1 は毎月 5 件（12 か月 60 件、3 か月 15 件で両方の最低件数を満たす）。
    rcid 2 は毎月 3 件（12 か月 36 件は満たすが、3 か月 9 件は満たさない）。

    Args:
        months (int): 月数（2015-01 から）。

    Returns:
        pd.DataFrame: ``rcid, date, num_reviews, all`` と 3 項目の列。
    """
    dates = pd.date_range("2015-01-31", periods=months, freq="M")
    rows = []
    for rcid, n in [(1, 5), (2, 3)]:
        for i, d in enumerate(dates):
            v = 0.1 * i * (1 if rcid == 1 else -1)
            rows.append(
                {
                    "rcid": rcid,
                    "date": d,
                    "num_reviews": n,
                    "all": v,
                    "management_sentiment": v,
                    "career_advancement_sentiment": -v,
                    "culture_sentiment": 2 * v,
                }
            )
    return pd.DataFrame(rows)


def _toy_map() -> pd.DataFrame:
    """:func:`build_sentiment.load_bid_map` 形式の対応表。

    Returns:
        pd.DataFrame: ``bid, rcid, valid_from, valid_to``。
    """
    return pd.DataFrame(
        {
            "bid": ["A", "B"],
            "rcid": [1, 2],
            "valid_from": [np.nan, np.nan],
            "valid_to": [np.nan, np.nan],
        }
    )


def test_build_scores_end_to_end_has_no_lookahead() -> None:
    """``build_scores`` の既定ラグで、口コミ月 t を変えても月末 t までのスコアは不変、t+1 は変わる。"""
    data = _toy_sentiment()
    base = bs.build_scores(data, _toy_map())
    shock_month = pd.Timestamp("2016-01-31")  # 最初の 12 か月窓（2015-01〜12）より後
    shocked = data.copy()
    hit = shocked["date"] == shock_month
    for col in [
        "all",
        "management_sentiment",
        "career_advancement_sentiment",
        "culture_sentiment",
    ]:
        shocked.loc[hit, col] = 100.0
    after = bs.build_scores(shocked, _toy_map())
    for name in base:
        pd.testing.assert_frame_equal(
            base[name].loc[:shock_month], after[name].loc[:shock_month]
        )
    nxt = pd.Timestamp("2016-02-29")
    for name in ["sent12", "sent3", "mgmt12", "career12", "culture12"]:
        assert after[name].loc[nxt, "A"] != base[name].loc[nxt, "A"], name
    # 12 か月版の最初の値は 2016-01 末（口コミ月 2015-01〜12）
    assert base["sent12"]["A"].first_valid_index() == shock_month
    assert base["sent12"].loc[shock_month, "A"] == pytest.approx(0.55)


def test_build_scores_sent_chg_needs_both_windows() -> None:
    """``sent_chg`` は 3 か月・12 か月の両方が最低件数を満たすときだけ値を持つ。"""
    scores = bs.build_scores(_toy_sentiment(), _toy_map())
    t = pd.Timestamp("2016-03-31")
    assert np.isfinite(scores["sent12"].loc[t, "B"])  # 36 件 >= 30
    assert np.isnan(scores["sent3"].loc[t, "B"])  # 9 件 < 15
    assert np.isnan(scores["sent_chg"].loc[t, "B"])
    assert scores["sent_chg"].loc[t, "A"] == pytest.approx(
        scores["sent3"].loc[t, "A"] - scores["sent12"].loc[t, "A"]
    )


def _write_map(tmp_path: Path, accepted: list[object]) -> Path:
    """テスト用の対応表 CSV を書く。

    Args:
        tmp_path (Path): 書き出し先ディレクトリ。
        accepted (list[object]): 4 行分の ``accepted`` の値。

    Returns:
        Path: CSV のパス。
    """
    df = pd.DataFrame(
        {
            "bid": ["A", "B", "C", "D"],
            "rcid": [1.0, 2.0, np.nan, 1.0],
            "accepted": accepted,
            "valid_from": [np.nan, np.nan, np.nan, np.nan],
            "valid_to": [np.nan, 201601, np.nan, np.nan],
        }
    )
    path = tmp_path / "map.csv"
    df.to_csv(path, index=False)
    return path


def test_load_bid_map_filters_and_overrides(tmp_path: Path) -> None:
    """不採用行・rcid の無い行は落ち、``overrides`` の不採用と期間が効き、期間外は欠損になる。

    Args:
        tmp_path (Path): pytest の一時ディレクトリ。
    """
    path = _write_map(tmp_path, [True, True, True, False])
    overrides = {"A": {"valid_from": 201603, "reason": "renamed"}}
    m = bs.load_bid_map(path, overrides=overrides)
    assert m["bid"].tolist() == ["A", "B"]
    assert m.loc[m["bid"] == "A", "valid_from"].iat[0] == 201603
    m2 = bs.load_bid_map(path, overrides={"B": {"accepted": False, "reason": "x"}})
    assert m2["bid"].tolist() == ["A"]

    scores = bs.build_scores(_toy_sentiment(), m)
    sent12 = scores["sent12"]
    assert "D" not in sent12.columns and "C" not in sent12.columns
    assert np.isnan(sent12.loc["2016-02-29", "A"])  # valid_from より前
    assert np.isfinite(sent12.loc["2016-03-31", "A"])
    assert np.isfinite(sent12.loc["2016-01-31", "B"])
    assert np.isnan(sent12.loc["2016-02-29", "B"])  # valid_to より後


def test_load_bid_map_rejects_blank_accepted(tmp_path: Path) -> None:
    """``accepted`` の空欄を真とみなさずエラーにする。

    Args:
        tmp_path (Path): pytest の一時ディレクトリ。
    """
    path = _write_map(tmp_path, [True, None, True, False])
    with pytest.raises(ValueError, match="accepted"):
        bs.load_bid_map(path, overrides={})


def test_default_overrides_exist_in_map() -> None:
    """``MAP_OVERRIDES`` の bid がすべて実データの対応表にある（データがある環境のみ）。"""
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "sentiment"
        / "factset_bid_map.csv"
    )
    if not path.exists():
        pytest.skip("data/sentiment/factset_bid_map.csv が無い")
    m = bs.load_bid_map(path)
    assert not {"INDIOG1", "INDEAB3"} & set(m["bid"])
    row = m.set_index("bid")
    assert row.loc["INDDUD1", "valid_from"] == 201902
    assert row.loc["INDHHL1", "valid_from"] == 202012
    assert row.loc["INDB2D1", "valid_to"] == 202305


def test_restrict_masks_non_members() -> None:
    """ユニバース外の銘柄・月と、無限大は欠損になる。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    u = pd.DataFrame({"A": [0.5, np.nan], "B": [0.5, 0.5]}, index=idx)
    p = pd.DataFrame({"A": [1.0, 2.0], "B": [np.inf, 3.0], "Z": [9.0, 9.0]}, index=idx)
    out = bs.restrict(p, u)
    assert out.columns.tolist() == ["A", "B"]
    assert out["A"].tolist()[0] == 1.0 and np.isnan(out["A"].iloc[1])
    assert np.isnan(out["B"].iloc[0]) and out["B"].iloc[1] == 3.0
