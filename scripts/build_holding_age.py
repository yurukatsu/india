r"""出来高から「株の年齢分布」（最後に売買されてからの経過時間）を推定し、ロックイン検証用のスコアを ``input`` の alpha 形式で生成する。

インドの上場株のキャピタルゲイン課税は、保有 12 か月を超えると短期（STCG）から長期（LTCG）に切り替わる。
税率差が大きいほど、含み益を持つ短期保有者は 12 か月を越えるまで売りを待つ（ロックイン）と考えられる。
CGO（Grinblatt & Han 2005）は平均の含み益しか見ないので、この「12 か月の崖」を捉えられない。そこで、
年齢分布そのものを推定して、崖の前後の層の含み益・含み損をスコアにする。

**年齢分布（Grinblatt–Han 型の漸化式）**

銘柄の営業日 :math:`d` の浮動株回転率を :math:`V_d` とする。売買がランダムに起きると仮定すると、
月末 :math:`t` に「最後に売買されたのが日 :math:`d`」の株の割合は

.. math::

    w_{t,d} = V_d \prod_{d < j \le t} (1 - V_j),\qquad
    r_t = \prod_{t - K < j \le t} (1 - V_j)

で、:math:`r_t` は窓（:math:`K` 営業日、既定 5 年）より前から動いていない残り（窓の最初の価格で取得したとみなす）。
:math:`\sum_d w_{t,d} + r_t = 1` が厳密に成り立つ。

- :math:`V_d` = 日次回転率（売買株数 / 発行済株数、``market_panel_px/daily_turnover``）÷ 浮動株比率
  （``alpha/shareholdings/ff_pct``）× ``kappa``。``kappa`` は出来高のうち実際に持ち主が替わる割合
  （引き渡し比率の代わり。データが無いので既定 1、ノートブックで感応度を見る）。:math:`V_d` は ``VMAX`` で頭打ち。
- 上場日（パネルの最初の値付き日がパネル開始から ``IPO_MIN_DAYS`` 日以上後）は :math:`V = 1`（浮動株はすべて
  上場日に取得されたとみなす）。取得価格は上場日の終値で、公開価格ではない（上場初日の値上がり分の含み益は入らない）。
- 値の付かない日（売買なし・停止）は :math:`V = 0`、価格は直前の終値。

**課税区分の層**（月末 :math:`t` の取得日 :math:`d`。``alphaeval.tax.ledger`` と同じく 12 か月ちょうどは短期）

| 層 | 取得日 | 意味 |
| --- | --- | --- |
| 長期（LT） | :math:`d < t - 12m` | すでに LTCG 扱い（窓より前の残り :math:`r_t` を含む） |
| 短期（ST） | :math:`d \ge t - 12m` | まだ STCG 扱い |
| 崖の手前（near） | :math:`t - 12m \le d < t - 9m` | 3 か月以内に LTCG に切り替わる |
| 来月越える（cross） | :math:`t - 12m \le d < t - 11m` | 翌月中に LTCG に切り替わる |

含み益率は :math:`g_{t,d} = 1 - P_d / P_t`（正 = 含み益、:math:`P` は分割調整済み終値、配当は含まない）。

**スコア**（月末 :math:`t` に確定、月 :math:`t` の最終営業日までのデータ）

| スコア | 定義 |
| --- | --- |
| ``lt_share`` | 長期層の割合 :math:`\sum_{LT} w + r`（= 直近 12 か月の :math:`\prod (1-V)`） |
| ``near_share`` | 崖の手前の層の割合 |
| ``cross_share`` | 来月越える層の割合 |
| ``mean_age`` | 平均年齢（年、窓の 5 年で打ち切り） |
| ``float_to`` | 直近 12 か月の浮動株回転率 :math:`\sum V`（「1 / 回転率」の平均保有期間の逆数） |
| ``cgo_all`` | 全体の CGO :math:`\sum w g + r g_r`（Grinblatt–Han の CGO と同じ形） |
| ``cgo_st`` / ``cgo_lt`` | 短期層 / 長期層の中で正規化した CGO |
| ``st_gain`` | 短期層の含み益の量 :math:`\sum_{ST} w \max(g, 0)`（浮動株に対する比） |
| ``near_gain`` | 崖の手前の層の含み益の量 |
| ``cross_gain`` / ``cross_loss`` | 来月越える層の含み益 / 含み損の量 :math:`\sum_{cross} w \max(\pm g, 0)` |
| ``gain_all`` / ``loss_all`` | 全体の含み益 / 含み損の量（An 2016 の gain / loss overhang） |
| ``st_loss`` / ``lt_gain`` / ``lt_loss`` | 短期層の含み損、長期層の含み益・含み損の量（長期層は残り :math:`r` を含む） |
| ``lt_gain_tax`` / ``lt_gain_exempt`` | 長期層の含み益のうち、2018 年の経過措置の後も課税される部分 / 非課税になった部分（2018-02 以降のみ） |

**2018 年の経過措置**（Finance Act 2018、s.112A）: 2018-01-31 以前に取得した上場株の取得価格は
:math:`\max(P_d, \min(P_{GF}, P_t))`（:math:`P_{GF}` は 2018-01-31 の時価、ここでは終値）に置き換わる。
2018-01-31 までに積み上がった含み益は非課税のままなので、同じ含み益でも課税される部分と非課税の部分に分かれる。
``lt_gain_tax`` は置き換えた取得価格での含み益、``lt_gain_exempt`` = ``lt_gain`` − ``lt_gain_tax``。
窓の最初より前の残り :math:`r` は、窓の最初が 2018-01-31 以前のときだけ経過措置の対象とみなす（2023-02 以降は近似）。

浮動株比率: ``ff_pct`` のスコア月 :math:`m`（ファイル :math:`m-1` の値）を月 :math:`m` の営業日に使い、
12 か月まで前方補完する。それより前の日（銘柄の ``ff_pct`` が始まる前）は銘柄の最初の値で後方補完し、
一度も値が無い銘柄はその月の断面の中央値を使う。

**時点の扱い**: 月末 :math:`t` のスコアは、スコア月 :math:`t` までの ``ff_pct`` だけから作った日次の浮動株比率で
計算する（:func:`build_signals` が月末ごとに ``ff_pct`` を切ってから :func:`fill_monthly_ff` で埋める）。
後方補完の値と断面の中央値も月 :math:`t` までの値だけで決まるので、後の月の浮動株比率は入らない。
``ff_pct`` が 1 つも無い月末（2008-07 より前）は欠損。終値・回転率・上場日の判定はもともと月末 :math:`t` までの
データしか使わない。

（2026-12 に修正。以前は全期間の ``ff_pct`` を一度に埋めていたので、後で ``ff_pct`` が始まる銘柄の過去の日に後の値が
入り、断面の中央値にも後の月の値が入っていた。2008-07 より前の月末も、後の値で埋めて計算していた。）

出力:

- ``input/msci_india_imi/alpha/holding_age/{name}/YYYYMM.dat``: 各月ユニバースの構成銘柄に絞った素の値 + ``README.md``。
- ``data/holding_age/signals.pkl``（git 管理外）: 月末 × 全 BID のスコア（ユニバースで絞る前）。

Examples:
    全スコアを生成（10 秒ほど）::

        uv run python scripts/build_holding_age.py

    ノートブックで ``kappa`` を変えた版をメモリ上で作る（``ff_m`` は月次のまま渡す）::

        import sys; sys.path.insert(0, "../../scripts")
        from build_holding_age import build_signals, load_inputs
        close, turnover, ff_m = load_inputs(Path("../../data"), Path("../../input/msci_india_imi"))
        sig = build_signals(close, turnover, ff_m, kappa=0.4)
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.dates import to_int
from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_holding_age")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_PANEL_DIR = Path("market_panel_px")
DEFAULT_OUT_DIR = Path("data") / "holding_age"
GROUP = "holding_age"

WINDOW_YEARS = 5
"""年齢分布の窓（年）。これより前から動いていない株は窓の最初の価格で取得したとみなす。"""
VMAX = 0.3
"""1 日の浮動株回転率の上限（ブロック取引やデータ誤りの跳ねを抑える）。"""
IPO_MIN_DAYS = 30
"""最初の値付き日がパネル開始からこの日数より後なら上場日とみなす（:math:`V = 1`）。"""
MAX_FFILL_DAYS = 5
"""月末の価格として使う、直前の終値までの最大の営業日数（超えたら欠損）。"""
MIN_VALID_DAYS = 60
"""窓の中に必要な値付き日数（未満なら欠損）。"""
FF_FFILL_MONTHS = 12
"""浮動株比率を前方補完する最大の月数。"""
FF_FLOOR = 5.0
"""浮動株比率の下限（%）。極端に小さい値で回転率が跳ねるのを防ぐ。"""
GF_DATE = pd.Timestamp("2018-01-31")
"""2018 年の LTCG 課税の経過措置の基準日（この日以前の取得は、この日の時価で取得価格を置き換える）。"""
GF_START = pd.Timestamp("2018-02-01")
"""経過措置を反映した課税対象の含み益を計算し始める月末（予算案の公表 2018-02-01 以降）。"""

DESCRIPTIONS: dict[str, str] = {
    "lt_share": "長期層（取得から 12 か月超）の割合",
    "near_share": "崖の手前の層（取得から 9〜12 か月）の割合",
    "cross_share": "来月 LTCG に切り替わる層（取得から 11〜12 か月）の割合",
    "mean_age": "平均年齢（年、5 年で打ち切り）",
    "float_to": "直近 12 か月の浮動株回転率（ΣV）",
    "cgo_all": "全体の CGO（Σ w g）",
    "cgo_st": "短期層（12 か月以内）の CGO",
    "cgo_lt": "長期層（12 か月超）の CGO",
    "st_gain": "短期層の含み益の量（Σ_ST w max(g, 0)）",
    "near_gain": "崖の手前の層の含み益の量",
    "cross_gain": "来月越える層の含み益の量",
    "cross_loss": "来月越える層の含み損の量",
    "gain_all": "全体の含み益の量（An 2016 の gain overhang）",
    "loss_all": "全体の含み損の量（An 2016 の loss overhang）",
    "st_loss": "短期層の含み損の量",
    "lt_gain": "長期層の含み益の量",
    "lt_loss": "長期層の含み損の量",
    "lt_gain_tax": "長期層の含み益のうち 2018 年の経過措置の後も課税される部分（2018-02〜）",
    "lt_gain_exempt": "長期層の含み益のうち経過措置で非課税になった部分（2018-02〜）",
}
"""スコア名 → 説明（README 用）。"""

README_HEAD = """# 株の年齢分布（holding_age）

`scripts/build_holding_age.py` で、日次の浮動株回転率から Grinblatt–Han 型の漸化式で「最後に売買されてからの経過時間」
の分布を推定し、STCG / LTCG の 12 か月の崖の前後に分けたスコア。定義の詳細はスクリプトの docstring、評価は
`experiments/holding_age/`。月末 t に確定（月 t の最終営業日までのデータ。浮動株比率もスコア月 t までの値だけで埋める。
2026-12 に先読みを修正し、`ff_pct` の無い 2008-06 以前は出力しない）。各月ユニバースの構成銘柄に絞った素の値。

| スコア | 定義 | 期間 | カバレッジ |
| --- | --- | --- | --- |
"""


def age_weights(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""窓内の各日に「最後に売買された」株の割合と、窓より前から動いていない残りを返す。

    :math:`w_i = V_i \prod_{j > i} (1 - V_j)`、:math:`r = \prod_j (1 - V_j)`。

    Args:
        v (np.ndarray): 窓の日 × 銘柄の回転率（0〜1、欠損なし）。最後の行が月末。

    Returns:
        tuple[np.ndarray, np.ndarray]: ``w``（``v`` と同じ形）と ``r``（銘柄数）。各銘柄で ``w.sum(0) + r == 1``。

    Examples:
        >>> w, r = age_weights(np.array([[0.5], [0.5]]))
        >>> w[:, 0].tolist(), r.tolist()
        ([0.25, 0.5], [0.25])
        >>> w, r = age_weights(np.array([[1.0], [0.2]]))  # 1 日目に上場
        >>> w[:, 0].round(3).tolist(), r.tolist()
        ([0.8, 0.2], [0.0])
    """
    keep = 1.0 - v
    # after[i] = Π_{j > i} (1 - V_j)。後ろからの累積積を 1 つずらす
    rev = np.cumprod(keep[::-1], axis=0)[::-1]
    after = np.vstack([rev[1:], np.ones((1, v.shape[1]))])
    return v * after, rev[0]


def check_month_end_index(ff_monthly: pd.DataFrame) -> None:
    """浮動株比率が月次（index がすべて月末）であることを確かめる。

    :func:`build_signals` は月次の ``ff_pct`` を受け取り、月末ごとに切ってから日次に展開する。以前の版のように
    営業日に展開した浮動株比率を渡すと、黙って誤った値になるので、ここで止める。

    Args:
        ff_monthly (pd.DataFrame): 月末 × 銘柄の浮動株比率（%）。

    Raises:
        ValueError: index に月末でない日付があるとき。

    Examples:
        >>> check_month_end_index(pd.DataFrame({"A": [1.0]}, index=pd.to_datetime(["2020-01-31"])))
        >>> check_month_end_index(pd.DataFrame({"A": [1.0]}, index=pd.to_datetime(["2020-01-15"])))
        Traceback (most recent call last):
        ...
        ValueError: ff_monthly の index は月末でなければならない（日次に展開する前の ff_pct を渡す）: 2020-01-15
    """
    idx = pd.DatetimeIndex(ff_monthly.index)
    bad = idx[idx != idx + pd.offsets.MonthEnd(0)]
    if len(bad):
        raise ValueError(
            "ff_monthly の index は月末でなければならない（日次に展開する前の ff_pct を渡す）: "
            f"{bad[0]:%Y-%m-%d}"
        )


def fill_monthly_ff(
    ff_monthly: pd.DataFrame, months: pd.DatetimeIndex, bids: pd.Index
) -> pd.DataFrame:
    """月次の浮動株比率（%）を ``months`` の各月末にそろえて埋める。

    ``FF_FFILL_MONTHS`` か月まで前方補完、残りは銘柄の最初の値で後方補完、一度も値の無い銘柄はその月の断面の
    中央値。``FF_FLOOR`` と 100 で切る。後方補完と中央値は ``ff_monthly`` に入っている値をすべて使うので、
    時点を守るには、使ってよい月までに切った ``ff_monthly`` を渡す（:func:`build_signals` は月末ごとにそうする）。

    Args:
        ff_monthly (pd.DataFrame): 月末 × 銘柄の ``ff_pct``（%）。
        months (pd.DatetimeIndex): そろえる月末。
        bids (pd.Index): 銘柄。

    Returns:
        pd.DataFrame: ``months`` × ``bids`` の浮動株比率（%）。

    Examples:
        >>> m = pd.DataFrame({"A": [np.nan, 40.0], "B": [20.0, 60.0], "C": np.nan},
        ...                  index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
        >>> out = fill_monthly_ff(m, pd.date_range("2020-01-31", periods=3, freq="M"), pd.Index(["A", "B", "C"]))
        >>> out.to_numpy().tolist()
        [[40.0, 20.0, 30.0], [40.0, 60.0, 50.0], [40.0, 60.0, 50.0]]
    """
    m = ff_monthly.reindex(columns=bids)
    m = m.reindex(months.union(m.index)).reindex(months)
    m = m.ffill(limit=FF_FFILL_MONTHS).bfill()
    m = m.T.fillna(m.median(axis=1)).T  # 月ごとに断面の中央値で埋める
    return m.clip(lower=FF_FLOOR, upper=100.0)


def daily_ff(
    ff_monthly: pd.DataFrame, days: pd.DatetimeIndex, bids: pd.Index
) -> pd.DataFrame:
    """月次の浮動株比率（%）を営業日に展開する。

    スコア月 ``m`` の値を月 ``m`` の営業日に使う（埋め方は :func:`fill_monthly_ff`）。``ff_monthly`` の値を
    すべて使うので、1 つの時点で使うときは、その時点までに切った ``ff_monthly`` を渡す。

    Args:
        ff_monthly (pd.DataFrame): 月末 × 銘柄の ``ff_pct``（%）。
        days (pd.DatetimeIndex): 営業日。
        bids (pd.Index): 銘柄。

    Returns:
        pd.DataFrame: 営業日 × 銘柄の浮動株比率（%）。

    Examples:
        >>> m = pd.DataFrame({"A": [50.0, np.nan]}, index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
        >>> d = pd.to_datetime(["2020-01-15", "2020-02-14", "2020-03-02"])
        >>> daily_ff(m, pd.DatetimeIndex(d), pd.Index(["A"]))["A"].tolist()
        [50.0, 50.0, 50.0]
    """
    months = pd.date_range(
        days[0] + pd.offsets.MonthEnd(0), days[-1] + pd.offsets.MonthEnd(0), freq="M"
    )
    m = fill_monthly_ff(ff_monthly, months, bids)
    key = days + pd.offsets.MonthEnd(0)
    out = m.reindex(key)
    out.index = days
    return out


def daily_turnover_float(
    close: pd.DataFrame,
    turnover: pd.DataFrame,
    ff: pd.DataFrame,
    kappa: float = 1.0,
    vmax: float = VMAX,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """浮動株回転率 :math:`V` と、年齢分布の計算に使う価格（前方補完）を作る。

    上場前は :math:`V = 0`、上場日は :math:`V = 1`、上場後の値の無い日は :math:`V = 0`。

    Args:
        close (pd.DataFrame): 営業日 × 銘柄の分割調整済み終値。
        turnover (pd.DataFrame): 営業日 × 銘柄の回転率（売買株数 / 発行済株数）。
        ff (pd.DataFrame): 営業日 × 銘柄の浮動株比率（%、:func:`daily_ff`）。
        kappa (float): 出来高のうち持ち主が替わる割合。
        vmax (float): 1 日の :math:`V` の上限。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``v``（営業日 × 銘柄、0〜1）と ``price``（上場後を前方補完、上場前は NaN）。

    Examples:
        >>> d = pd.bdate_range("2020-01-01", periods=40)
        >>> c = pd.DataFrame({"A": [np.nan] * 35 + [10.0] * 5}, index=d)
        >>> t = pd.DataFrame({"A": [np.nan] * 35 + [0.01] * 5}, index=d)
        >>> f = pd.DataFrame({"A": 50.0}, index=d)
        >>> v, p = daily_turnover_float(c, t, f)
        >>> v["A"].iloc[34:39].tolist()
        [0.0, 1.0, 0.02, 0.02, 0.02]
    """
    listed, ipo = listing_masks(close)
    v = (turnover / (ff / 100.0) * kappa).clip(lower=0.0, upper=vmax)
    v = v.where(listed, 0.0).fillna(0.0).mask(ipo, 1.0)
    price = close.ffill().where(listed)
    return v, price


def listing_masks(close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """上場後かどうかと、上場日（:math:`V = 1` にする日）の真偽値を返す。

    どちらも各日までの終値だけで決まる（最初の値付き日がパネル開始から ``IPO_MIN_DAYS`` 日以上後なら上場日）。

    Args:
        close (pd.DataFrame): 営業日 × 銘柄の終値。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``listed``（最初の値付き日以降が真）と ``ipo``（上場日だけ真）。

    Examples:
        >>> d = pd.bdate_range("2020-01-01", periods=40)
        >>> c = pd.DataFrame({"A": [np.nan] * 35 + [1.0] * 5, "B": 1.0}, index=d)
        >>> listed, ipo = listing_masks(c)
        >>> int(listed["A"].sum()), ipo["A"].iloc[35], bool(ipo["B"].any())
        (5, True, False)
    """
    listed = close.notna().cummax()
    ipo = pd.DataFrame(False, index=close.index, columns=close.columns)
    days = close.index
    for bid, d in close.apply(lambda s: s.first_valid_index()).items():
        if d is not None and (d - days[0]).days >= IPO_MIN_DAYS:
            ipo.at[d, bid] = True
    return listed, ipo


def month_end_profile(
    v: np.ndarray,
    price: np.ndarray,
    valid: np.ndarray,
    dates: pd.DatetimeIndex,
    bands: Mapping[str, tuple[int, int]] | None = None,
    p_gf: np.ndarray | None = None,
    gf_date: pd.Timestamp = GF_DATE,
    gf_start: pd.Timestamp = GF_START,
) -> dict[str, np.ndarray]:
    """1 つの月末について、窓内の年齢分布からスコアを計算する。

    Args:
        v (np.ndarray): 窓の日 × 銘柄の :math:`V`（最後の行が月末）。
        price (np.ndarray): 同じ形の前方補完済み価格（上場前は NaN）。
        valid (np.ndarray): 同じ形の「その日に終値が付いた」真偽値。
        dates (pd.DatetimeIndex): 窓の日付（行に対応）。
        bands (Mapping[str, tuple[int, int]] | None): 追加で集計する年齢帯。名前 → ``(a, b)`` か月で、
            取得日が t − b か月以上 t − a か月未満の層について ``{名前}_share``・``{名前}_gain``・``{名前}_loss``
            （割合、含み益の量、含み損の量）を返す。例 ``{"b11": (11, 12)}`` は ``cross_*`` と同じ層。
        p_gf (np.ndarray | None): 銘柄ごとの 2018-01-31 の価格（:data:`GF_DATE`、無ければ NaN）。
            月末が ``gf_start`` 以降のとき ``lt_gain_tax``・``lt_gain_exempt`` を計算する（それ以外は NaN）。
        gf_date (pd.Timestamp): 経過措置の基準日（プラセボ検証では架空の日を渡す）。
        gf_start (pd.Timestamp): 課税対象の含み益を計算し始める日。

    Returns:
        dict[str, np.ndarray]: スコア名 → 銘柄ごとの値（:data:`DESCRIPTIONS` のキー + ``bands`` の分）。
        月末の価格が無い（直前 ``MAX_FFILL_DAYS`` 日に値が無い）銘柄、値付き日が ``MIN_VALID_DAYS`` 未満の銘柄は NaN。

    Examples:
        >>> d = pd.bdate_range("2019-01-01", "2020-12-31")
        >>> n = len(d)
        >>> out = month_end_profile(np.full((n, 1), 0.01), np.full((n, 1), 10.0), np.ones((n, 1), bool), d)
        >>> round(float(out["lt_share"][0]), 3), round(float(out["cgo_all"][0]), 6)
        (0.071, 0.0)
    """
    t = dates[-1]
    w, r = age_weights(v)
    p_t = price[-1]
    recent = valid[-(MAX_FFILL_DAYS + 1) :].any(axis=0)
    enough = valid.sum(axis=0) >= MIN_VALID_DAYS
    ok = recent & enough & np.isfinite(p_t) & (p_t > 0)

    # 窓の最初の値付き価格（残り r の取得価格）
    first_idx = np.argmax(np.isfinite(price), axis=0)
    p_first = price[first_idx, np.arange(price.shape[1])]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 1.0 - price / p_t  # 含み益率（正 = 含み益）
        g_r = 1.0 - p_first / p_t
    g = np.where(w > 0, g, 0.0)
    g = np.nan_to_num(g, nan=0.0)
    g_r = np.nan_to_num(g_r, nan=0.0)

    c12 = t - pd.DateOffset(months=12)
    c11 = t - pd.DateOffset(months=11)
    c9 = t - pd.DateOffset(months=9)
    d = dates.to_numpy()
    lt = (d < np.datetime64(c12))[:, None]
    st = ~lt
    near = ((d >= np.datetime64(c12)) & (d < np.datetime64(c9)))[:, None]
    cross = ((d >= np.datetime64(c12)) & (d < np.datetime64(c11)))[:, None]
    age = ((t - dates).days.to_numpy() / 365.25)[:, None]
    age_r = (t - dates[0]).days / 365.25
    last12 = st  # 短期層と同じ日（d ≥ t − 12m）

    gp, gn = np.maximum(g, 0.0), np.maximum(-g, 0.0)
    m_lt = (w * lt).sum(0) + r
    m_st = (w * st).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "lt_share": m_lt,
            "near_share": (w * near).sum(0),
            "cross_share": (w * cross).sum(0),
            "mean_age": (w * age).sum(0) + r * age_r,
            "float_to": (v * last12).sum(0),
            "cgo_all": (w * g).sum(0) + r * g_r,
            "cgo_st": np.where(m_st > 1e-6, (w * g * st).sum(0) / m_st, np.nan),
            "cgo_lt": np.where(
                m_lt > 1e-6, ((w * g * lt).sum(0) + r * g_r) / m_lt, np.nan
            ),
            "st_gain": (w * gp * st).sum(0),
            "near_gain": (w * gp * near).sum(0),
            "cross_gain": (w * gp * cross).sum(0),
            "cross_loss": (w * gn * cross).sum(0),
            "gain_all": (w * gp).sum(0) + r * np.maximum(g_r, 0.0),
            "loss_all": (w * gn).sum(0) + r * np.maximum(-g_r, 0.0),
            "st_loss": (w * gn * st).sum(0),
            "lt_gain": (w * gp * lt).sum(0) + r * np.maximum(g_r, 0.0),
            "lt_loss": (w * gn * lt).sum(0) + r * np.maximum(-g_r, 0.0),
        }
        nan = np.full(v.shape[1], np.nan)
        out["lt_gain_tax"], out["lt_gain_exempt"] = nan, nan
        if p_gf is not None and t >= gf_start:
            # 経過措置: 2018-01-31 以前の取得は取得価格を max(P_d, min(P_GF, P_t)) に置き換える
            pg = np.where(np.isfinite(p_gf), np.minimum(p_gf, p_t), -np.inf)
            pre = (d <= np.datetime64(gf_date))[:, None]
            basis = np.where(pre, np.maximum(price, pg), price)
            g_tax = np.nan_to_num(np.where(w > 0, 1.0 - basis / p_t, 0.0), nan=0.0)
            basis_r = np.maximum(p_first, pg) if dates[0] <= gf_date else p_first
            g_tax_r = np.nan_to_num(1.0 - basis_r / p_t, nan=0.0)
            tax = (w * np.maximum(g_tax, 0.0) * lt).sum(0) + r * np.maximum(
                g_tax_r, 0.0
            )
            out["lt_gain_tax"] = tax
            out["lt_gain_exempt"] = out["lt_gain"] - tax
        for name, (a, b) in (bands or {}).items():
            lo_d = np.datetime64(t - pd.DateOffset(months=b))
            hi_d = np.datetime64(t - pd.DateOffset(months=a))
            band = ((d >= lo_d) & (d < hi_d))[:, None]
            out[f"{name}_share"] = (w * band).sum(0)
            out[f"{name}_gain"] = (w * gp * band).sum(0)
            out[f"{name}_loss"] = (w * gn * band).sum(0)
    return {k: np.where(ok, x, np.nan) for k, x in out.items()}


def build_signals(
    close: pd.DataFrame,
    turnover: pd.DataFrame,
    ff_monthly: pd.DataFrame,
    kappa: float = 1.0,
    vmax: float = VMAX,
    window_years: int = WINDOW_YEARS,
    start: pd.Timestamp | None = None,
    bands: Mapping[str, tuple[int, int]] | None = None,
    gf_date: pd.Timestamp = GF_DATE,
    gf_start: pd.Timestamp = GF_START,
) -> dict[str, pd.DataFrame]:
    """全月末のスコアを、各月末に手に入る情報だけで作る。

    月末 :math:`t` ごとに、``ff_monthly`` をスコア月 :math:`t` までに切ってから :func:`fill_monthly_ff` で埋め、
    窓内の日の浮動株比率にする（後方補完の値と断面の中央値に後の月の値が入らない）。回転率 :math:`V` の作り方は
    :func:`daily_turnover_float` と同じ。``ff_monthly`` が 1 つも無い月末の行は作らない（欠損）。

    Args:
        close (pd.DataFrame): 営業日 × 銘柄の分割調整済み終値。
        turnover (pd.DataFrame): 営業日 × 銘柄の回転率（売買株数 / 発行済株数）。
        ff_monthly (pd.DataFrame): スコア月（月末）× 銘柄の浮動株比率（%、``alpha shareholdings/ff_pct``。
            日次に展開する前の値）。
        kappa (float): 出来高のうち持ち主が替わる割合。
        vmax (float): 1 日の :math:`V` の上限。
        window_years (int): 年齢分布の窓（年）。
        start (pd.Timestamp | None): この月末以降だけ計算する（``None`` なら全期間）。
        bands (Mapping[str, tuple[int, int]] | None): 追加の年齢帯（:func:`month_end_profile`）。
        gf_date (pd.Timestamp): 経過措置の基準日（プラセボ検証では架空の日を渡す）。
        gf_start (pd.Timestamp): 課税対象の含み益を計算し始める日。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → 月末 × 銘柄。

    Raises:
        ValueError: ``ff_monthly`` の index が月末でないとき（:func:`check_month_end_index`）。

    Examples:
        >>> d = pd.bdate_range("2019-01-01", "2020-06-30")
        >>> close = pd.DataFrame({"A": 10.0}, index=d)
        >>> to = pd.DataFrame({"A": 0.005}, index=d)
        >>> ff_m = pd.DataFrame({"A": [50.0]}, index=pd.to_datetime(["2019-06-30"]))
        >>> sig = build_signals(close, to, ff_m)
        >>> sig["lt_share"].index[0].date(), len(sig["lt_share"])  # 2019-05 以前は ff_pct が無い
        (datetime.date(2019, 6, 30), 13)
    """
    check_month_end_index(ff_monthly)
    close = close.sort_index()
    turnover = turnover.reindex_like(close)
    days = close.index
    bids = close.columns
    listed, ipo = listing_masks(close)
    price = close.ffill().where(listed)
    TO, LIS, IPO = turnover.to_numpy(float), listed.to_numpy(), ipo.to_numpy()
    P, VAL = price.to_numpy(), close.notna().to_numpy()
    ff_m = ff_monthly.reindex(columns=bids).sort_index()
    all_months = pd.date_range(
        days[0] + pd.offsets.MonthEnd(0), days[-1] + pd.offsets.MonthEnd(0), freq="M"
    )
    day_month = days + pd.offsets.MonthEnd(0)
    ends = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    if start is not None:
        ends = ends[ends >= start]
    p_gf = price.loc[:gf_date].iloc[-1].to_numpy() if days[0] <= gf_date else None
    rows: dict[str, dict[pd.Timestamp, np.ndarray]] = {}
    for e in ends:
        me = e + pd.offsets.MonthEnd(0)
        known = ff_m.loc[ff_m.index <= me]
        if not known.notna().any().any():
            continue
        i = days.get_loc(e)
        lo = days.searchsorted(e - pd.DateOffset(years=window_years), side="right")
        ff_t = fill_monthly_ff(known, all_months[all_months <= me], bids)
        ff_win = ff_t.reindex(day_month[lo : i + 1]).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.clip(TO[lo : i + 1] / (ff_win / 100.0) * kappa, 0.0, vmax)
        v = np.where(LIS[lo : i + 1], v, 0.0)
        v = np.where(IPO[lo : i + 1], 1.0, np.nan_to_num(v, nan=0.0))
        prof = month_end_profile(
            v,
            P[lo : i + 1],
            VAL[lo : i + 1],
            days[lo : i + 1],
            bands,
            p_gf,
            gf_date,
            gf_start,
        )
        for k, x in prof.items():
            rows.setdefault(k, {})[me] = x
    return {
        k: pd.DataFrame.from_dict(x, orient="index", columns=bids)
        for k, x in rows.items()
    }


def load_inputs(
    data_root: Path,
    input_root: Path,
    panel_dir: Path = DEFAULT_PANEL_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """日次の終値・回転率と、月次の浮動株比率を読む。

    浮動株比率は日次に展開しない（:func:`build_signals` が月末ごとに、その月までの値だけで展開する）。

    Args:
        data_root (Path): ``data`` ディレクトリ。
        input_root (Path): ``input/msci_india_imi``（``alpha/shareholdings/ff_pct`` を読む）。
        panel_dir (Path): 共有パネル（``data_root`` からの相対）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ``close``・``turnover``（営業日 × 銘柄）と
        ``ff_m``（スコア月 × 銘柄の ``ff_pct``、%）。

    Examples:
        >>> close, turnover, ff_m = load_inputs(Path("data"), Path("input/msci_india_imi"))  # doctest: +SKIP
    """
    d = data_root / panel_dir
    close = pd.read_pickle(d / "daily_close.pkl").sort_index()
    turnover = pd.read_pickle(d / "daily_turnover.pkl").reindex_like(close)
    ff_m = InputStore(input_root).alpha("shareholdings/ff_pct")
    return close, turnover, ff_m


def write_scores(
    scores: Mapping[str, pd.DataFrame], universe: pd.DataFrame, dest_root: Path
) -> pd.DataFrame:
    """ユニバースの構成銘柄に絞って ``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    書き出す前に ``{dest_root}/{name}/*.dat`` を消す（値の無くなった月のファイルを残さない）。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。
        dest_root (Path): ``alpha/holding_age`` ディレクトリ。

    Returns:
        pd.DataFrame: スコア名 × (``first``, ``last``, ``files``, ``coverage``) の要約。

    Examples:
        >>> write_scores(signals, univ, Path("input/msci_india_imi/alpha/holding_age"))  # doctest: +SKIP
    """
    lines, rows = [], []
    n_univ = universe.notna().sum(axis=1)
    for name, panel in scores.items():
        p = panel.reindex(index=universe.index, columns=universe.columns).where(
            universe.notna()
        )
        p = p.replace([np.inf, -np.inf], np.nan)
        for old in (dest_root / name).glob("*.dat"):
            old.unlink()  # 前回の出力の残り（今回は書かない月）を消す
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            x = row.dropna()
            if x.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, x)
            n += 1
            first = first or to_int(date)
            last = to_int(date)
            cov.append(len(x) / n_univ.loc[date])
        logger.info(
            "%s: %d ファイル（%s〜%s）、カバレッジ平均 %.3f",
            name,
            n,
            first,
            last,
            np.mean(cov),
        )
        rows.append(
            {
                "name": name,
                "first": first,
                "last": last,
                "files": n,
                "coverage": float(np.mean(cov)),
            }
        )
        lines.append(
            f"| `{name}` | {DESCRIPTIONS[name]} | {first}〜{last} | {np.mean(cov):.3f} |"
        )
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "README.md").write_text(
        README_HEAD + "\n".join(lines) + "\n", encoding="utf-8"
    )
    return pd.DataFrame(rows).set_index("name")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``input_root``, ``data_root``, ``out_dir``, ``start``, ``end``, ``kappa``。

    Examples:
        >>> parse_args(["--kappa", "0.5"]).kappa
        0.5
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--start", type=int, default=200301)
    p.add_argument("--end", type=int, default=202607)
    p.add_argument("--kappa", type=float, default=1.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    store = InputStore(args.input_root)
    universe = store.universe(args.start, args.end)
    close, turnover, ff_m = load_inputs(args.data_root, args.input_root)
    signals = build_signals(close, turnover, ff_m, kappa=args.kappa)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(signals, args.out_dir / "signals.pkl")
    write_scores(signals, universe, args.input_root / "alpha" / GROUP)


if __name__ == "__main__":
    main()
