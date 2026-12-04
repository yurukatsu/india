"""コアファクターから翌月リターンを予測する線形回帰（Ridge / Lasso / Elastic Net / OLS）のウォークフォワード学習。

旗艦アルファ ``composite/comp_ew`` の構成要素（コアファクター）を特徴量に、翌月リターン
（``drtn``、配当込み）を予測する線形モデルを、``india-ai-model``（``../india-ai-model``）と同じ学習方法で作る。

学習方法（``india-ai-model`` の ``common/{features,walkforward,runner}.py``・``models/ridge/model.py`` に合わせる）:

- **特徴量**: 各月ユニバースの構成銘柄の中で一様順位 ``(rank - 0.5) / n``（同順位は平均順位、欠損は 0.5）。
  ``peer`` 版は各特徴量の順位から GICS 産業グループ（``attributes/gics // 10000``）内の平均順位を引いた
  偏差（グループ内の非欠損 3 銘柄以上）を作り、それも日付内で一様順位にして加える（列名 ``{f}_pr``）。
- **ターゲット**: ``gauss`` = 翌月 ``drtn`` の日付内ガウス順位 ``Φ^{-1}((rank - 0.5) / n)``。
  ``ret`` = 翌月 ``drtn`` を日付内で 1% / 99% 点に winsorize してから日付内平均を引いた超過リターン
  （小数 / 月。予測値がそのまま期待超過リターンになる。期待リターンの較正用）。
  どちらも、構成銘柄のうちリターンのある銘柄が 50% 未満の月はターゲットを欠損にする（``min_obs_frac``）。
- **ウォークフォワード**: 拡大窓、学習開始 2007-01、初回再学習 2012-12、12 か月ごとに再学習、検証 12 か月、
  エンバーゴ = ホライズン = 1 か月。再学習点 ``T``（月末グリッド上の位置 ``iT``）で
  使える標本 ``i <= iT - h``、検証 ``iT - h - k < i <= iT - h``、学習 ``i <= iT - h - k - e``、予測 ``iT .. iT + 11``。
- **ハイパーパラメータ**: 再学習ごとに、検証期間の日付別順位 IC（予測 vs ターゲット）の平均が最大のものを選ぶ。
  検証期間は学習に戻さない（``refit_with_val = False``）。

特徴量セット（:data:`FEATURE_SETS`）:

- ``comp``: ``comp_ew`` のスリーブを構成すると推定したファクターの和集合 23 本。
  **スリーブの正確なレシピはリポジトリに無く、これは経験的な再構成である**: 各スリーブの Blom スコアを全コア・CGO
  ファクターの Blom スコアにプールした横断面回帰（2010〜2026、3 か月おき）で当てはめて特定した
  （``sleeve_a`` = 予想改訂 4 本で R² 0.92、``sleeve_b`` = ``mom12_1`` + ``cgo_60m`` で R² 0.76、
  ``sleeve_d`` = 財務規律 7 本で R² 0.89）。相関の高い近縁ファクターも加えてある。
- ``sleeve``: ``composite/sleeve_a``・``sleeve_b``・``sleeve_d`` の 3 本（``comp_ew`` の等ウェイトを学習で置き換える比較用）。
- ``all``: コア 123 本 + CGO 16 本。2007〜2026 のユニバース内で欠損率が 50% を超えるものは落とす（落としたものは
  ``data/ml_core/meta.json`` に記録）。

出力:

- ``input/msci_india_imi/alpha/ml_core/{name}/YYYYMM.dat``: 予測値（``#bid {name}`` + ``bid value``、スコア月 t、
  各月ユニバースの構成銘柄）。``gauss`` は予測ガウス順位、``ret`` は期待超過リターン（小数 / 月）。
- ``data/ml_core/{name}/pred.pkl``（``date``, ``bid``, ``score``, ``T``）、``fit_info.json``（再学習ごとの選んだ
  パラメータ・検証 IC・学習標本数・非ゼロ係数の数・グリッド全体の検証 IC）、``coefs.pkl``（再学習点 × 切片・係数）。
- ``data/ml_core/meta.json``: 特徴量セット、落としたファクター、ウォークフォワード設定、分割表、各変種の期間。

Examples:
    すべての変種を学習して書き出す（数分）::

        uv run python scripts/ml_core.py

    一部だけ::

        uv run python scripts/ml_core.py --variants ridge_comp lasso_comp

    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from ml_core import VARIANTS, make_splits, split_table
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from alphaeval.dates import to_int
from alphaeval.io import InputStore, write_score_file
from alphaeval.panel import forward_returns

logger = logging.getLogger("ml_core")

ROOT = Path(__file__).resolve().parents[1]
#: 既定の入力ルート
INPUT_ROOT = ROOT / "input" / "msci_india_imi"
#: 既定の中間データの出力先
DATA_DIR = ROOT / "data" / "ml_core"
#: alpha の出力グループ
ALPHA_GROUP = "ml_core"
#: 読み込む期間（スコア月）。2007 年より前はユニバースが 18〜46 銘柄しかないので使わない
START = 200701
RISK_MODEL = "GEMLT"
#: 欠損率がこれを超えるファクターは ``all`` から落とす
MAX_MISSING_FRAC = 0.5
#: ターゲットのある構成銘柄の比率がこれ未満の月はターゲットを欠損にする
MIN_OBS_FRAC = 0.5
#: 特徴量のある構成銘柄の比率がこれ未満の月は学習・検証に使わない（``sleeve`` の 2007 年など）
MIN_FEATURE_FRAC = 0.5
#: ``peer`` の産業グループの最小銘柄数
PEER_MIN_SIZE = 3
#: ``ret`` ターゲットの winsorize 分位
WINSOR_Q = 0.01

#: ``comp`` 特徴量（``comp_ew`` のスリーブの経験的な再構成。モジュールの docstring 参照）
COMP_FACTORS: tuple[str, ...] = (
    # sleeve_a（予想改訂）
    "core/rev1p",
    "core/rev1r",
    "core/rev3p",
    "core/rev3r",
    # sleeve_b（モメンタム + CGO）
    "core/mom12_1",
    "core/mom12",
    "core/mom60",
    "cgo/cgo_13m",
    "cgo/cgo_24m",
    "cgo/cgo_36m",
    "cgo/cgo_60m",
    # sleeve_d（財務規律）
    "core/xfin_bs",
    "core/xfin_cf",
    "core/xfin_sp",
    "core/dp_act",
    "core/dp_est",
    "core/npop",
    "core/npy",
    "core/gpy",
    "core/doe",
    "core/ta_grw_fy",
    "core/noa_grw_fy",
    "core/csi",
)
SLEEVE_FACTORS: tuple[str, ...] = (
    "composite/sleeve_a",
    "composite/sleeve_b",
    "composite/sleeve_d",
)
#: 特徴量セット。``all`` は :func:`list_all_factors` で解決する（``None``）
FEATURE_SETS: dict[str, tuple[str, ...] | None] = {
    "comp": COMP_FACTORS,
    "sleeve": SLEEVE_FACTORS,
    "all": None,
}

#: ハイパーパラメータのグリッド
RIDGE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
LASSO_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-5, -1, 9))
ENET_L1_RATIOS: tuple[float, ...] = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class VariantSpec:
    """学習する変種の定義。

    Attributes:
        model (str): ``ridge`` / ``lasso`` / ``enet`` / ``ols``。
        features (str): :data:`FEATURE_SETS` のキー。
        target (str): ``gauss`` または ``ret``。
        peer (bool): 産業グループ内偏差の特徴量を加えるか。
    """

    model: str
    features: str
    target: str = "gauss"
    peer: bool = False


#: 実行する変種（名前 → 定義）
VARIANTS: dict[str, VariantSpec] = {
    "ridge_comp": VariantSpec("ridge", "comp"),
    "lasso_comp": VariantSpec("lasso", "comp"),
    "enet_comp": VariantSpec("enet", "comp"),
    "ols_comp": VariantSpec("ols", "comp"),
    "ridge_comp_ret": VariantSpec("ridge", "comp", "ret"),
    "lasso_comp_ret": VariantSpec("lasso", "comp", "ret"),
    "enet_comp_ret": VariantSpec("enet", "comp", "ret"),
    "ols_comp_ret": VariantSpec("ols", "comp", "ret"),
    "ridge_comp_peer": VariantSpec("ridge", "comp", peer=True),
    "lasso_comp_peer": VariantSpec("lasso", "comp", peer=True),
    "enet_comp_peer": VariantSpec("enet", "comp", peer=True),
    "ridge_all": VariantSpec("ridge", "all"),
    "lasso_all": VariantSpec("lasso", "all"),
    "enet_all": VariantSpec("enet", "all"),
    "ridge_sleeve": VariantSpec("ridge", "sleeve"),
    "ols_sleeve": VariantSpec("ols", "sleeve"),
}


# ---------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True)
class WalkForwardConfig:
    """ウォークフォワードの設定（``india-ai-model`` の ``WalkForwardConfig`` の拡大窓部分）。

    Attributes:
        first_retrain (str): 初回の再学習月（その月の月末に揃える）。
        retrain_every (int): 再学習の間隔（月）。
        train_start (str): 学習に使う最初の月。
        val_months (int): 検証期間の長さ（月）。
        embargo_months (int | None): 学習と検証の間のエンバーゴ（月）。``None`` ならホライズン。
    """

    first_retrain: str = "2012-12-31"
    retrain_every: int = 12
    train_start: str = "2007-01-31"
    val_months: int = 12
    embargo_months: int | None = None


@dataclass
class Split:
    """1 回の再学習の分割。

    Attributes:
        T (pd.Timestamp): 再学習点（月末）。
        train (list[pd.Timestamp]): 学習に使うスコア月。
        val (list[pd.Timestamp]): 検証に使うスコア月。
        predict (list[pd.Timestamp]): このモデルで予測するスコア月。
    """

    T: pd.Timestamp
    train: list[pd.Timestamp] = field(default_factory=list)
    val: list[pd.Timestamp] = field(default_factory=list)
    predict: list[pd.Timestamp] = field(default_factory=list)


def _month_index(dates: pd.DatetimeIndex, date: str, side: str) -> int:
    """月末グリッド上で ``date`` と同じ年月の位置（無ければ ``side`` 側の最寄り）を返す。

    Args:
        dates (pd.DatetimeIndex): 昇順の月末日付。
        date (str): 日付。
        side (str): ``left``（以降の最初）または ``right``（以前の最後）。

    Returns:
        int: 位置。

    Examples:
        >>> d = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> _month_index(d, "2020-02-15", "left")
        1
    """
    d = pd.Timestamp(date)
    hit = np.flatnonzero((dates.year == d.year) & (dates.month == d.month))
    if len(hit):
        return int(hit[0])
    if side == "left":
        return int(np.searchsorted(dates.values, np.datetime64(d), side="left"))
    return int(np.searchsorted(dates.values, np.datetime64(d), side="right")) - 1


def make_splits(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    cfg: WalkForwardConfig,
    horizon: int = 1,
) -> list[Split]:
    """月末グリッド上で拡大窓のウォークフォワード分割を作る（``india-ai-model`` の ``make_splits``）。

    再学習点の位置 ``iT``、ホライズン ``h``、検証長 ``k``、エンバーゴ ``e``（``>= h``）について

    - 使える標本: ``i <= iT - h``（ターゲットが ``T`` までに確定している）
    - 検証: ``iT - h - k < i <= iT - h``
    - 学習: ``train_start <= i <= iT - h - k - e``
    - 予測: ``iT <= i < iT + retrain_every``（最後は ``dates`` の末尾まで）

    Args:
        dates (Sequence[pd.Timestamp] | pd.DatetimeIndex): 昇順の月末日付（特徴量のあるスコア月すべて）。
        cfg (WalkForwardConfig): 設定。
        horizon (int): ターゲットのホライズン（月）。

    Returns:
        list[Split]: 再学習点ごとの分割。

    Raises:
        ValueError: エンバーゴがホライズン未満、または学習期間が 12 か月未満のとき。

    Examples:
        >>> d = pd.date_range("2007-01-31", "2014-06-30", freq="M")
        >>> s = make_splits(d, WalkForwardConfig())
        >>> [x.T.strftime("%Y-%m") for x in s]
        ['2012-12', '2013-12']
        >>> s[0].train[-1].strftime("%Y-%m"), s[0].val[0].strftime("%Y-%m"), s[0].val[-1].strftime("%Y-%m")
        ('2011-10', '2011-12', '2012-11')
        >>> s[1].predict[-1].strftime("%Y-%m")
        '2014-06'
    """
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    h = int(horizon)
    k = cfg.val_months
    e = cfg.embargo_months if cfg.embargo_months is not None else h
    if e < h:
        raise ValueError(f"embargo_months={e} はホライズン {h} 以上にしてください")
    i_start = _month_index(dates, cfg.train_start, "left")
    i_last = n - 1
    iT = _month_index(dates, cfg.first_retrain, "left")
    splits: list[Split] = []
    while iT <= i_last:
        va_hi = iT - h
        va_lo = va_hi - k
        tr_hi = va_lo - e
        if tr_hi - i_start < 12:
            raise ValueError(f"T={dates[iT].date()} で学習期間が短すぎます")
        pr_hi = min(iT + cfg.retrain_every, i_last + 1)
        splits.append(
            Split(
                T=dates[iT],
                train=list(dates[i_start : tr_hi + 1]),
                val=list(dates[va_lo + 1 : va_hi + 1]),
                predict=list(dates[iT:pr_hi]),
            )
        )
        iT += cfg.retrain_every
    return splits


def split_table(splits: Sequence[Split]) -> pd.DataFrame:
    """分割を表にする（再学習点ごとに学習・検証・予測の期間と月数）。

    Args:
        splits (Sequence[Split]): :func:`make_splits` の戻り値。

    Returns:
        pd.DataFrame: ``T`` をインデックスに ``train_start`` / ``train_end`` / ``n_train_months`` /
        ``val_start`` / ``val_end`` / ``predict_start`` / ``predict_end`` / ``n_predict_months`` 列。

    Examples:
        >>> d = pd.date_range("2007-01-31", "2013-12-31", freq="M")
        >>> split_table(make_splits(d, WalkForwardConfig()))["n_train_months"].tolist()
        [58, 70]
    """
    rows = []
    for s in splits:
        rows.append(
            {
                "T": s.T,
                "train_start": s.train[0],
                "train_end": s.train[-1],
                "n_train_months": len(s.train),
                "val_start": s.val[0],
                "val_end": s.val[-1],
                "predict_start": s.predict[0],
                "predict_end": s.predict[-1],
                "n_predict_months": len(s.predict),
            }
        )
    return pd.DataFrame(rows).set_index("T")


# ---------------------------------------------------------------------------- features / target


def rank_uniform(values: pd.DataFrame, by: np.ndarray) -> pd.DataFrame:
    """グループ（日付）内の一様順位 ``(rank - 0.5) / n``。欠損は欠損のまま。

    Args:
        values (pd.DataFrame): 行 = 標本（日付 × 銘柄の縦持ち）、列 = 特徴量。
        by (np.ndarray): 行ごとのグループキー（日付）。

    Returns:
        pd.DataFrame: 同じ形の順位（0〜1）。

    Examples:
        >>> v = pd.DataFrame({"x": [3.0, 1.0, np.nan, 2.0]})
        >>> rank_uniform(v, np.array([0, 0, 0, 1]))["x"].tolist()
        [0.75, 0.25, nan, 0.5]
    """
    g = values.groupby(by, sort=False)
    r = g.rank(method="average")
    n = g.transform("count")
    return (r - 0.5) / n


def peer_deviation(
    ranked: pd.DataFrame,
    dates: np.ndarray,
    groups: np.ndarray,
    min_size: int = PEER_MIN_SIZE,
) -> pd.DataFrame:
    """順位から（日付, 産業グループ）内の平均順位を引いた偏差。

    グループ内で非欠損の銘柄が ``min_size`` 未満、グループが欠損、または自身が欠損なら欠損。

    Args:
        ranked (pd.DataFrame): :func:`rank_uniform` の順位（欠損はそのまま）。
        dates (np.ndarray): 行ごとの日付キー。
        groups (np.ndarray): 行ごとの産業グループ（欠損は NaN）。
        min_size (int): グループの最小銘柄数。

    Returns:
        pd.DataFrame: 列名 ``{f}_pr`` の偏差。

    Examples:
        >>> r = pd.DataFrame({"x": [0.1, 0.3, 0.5, 0.9]})
        >>> d = np.zeros(4, dtype=int)
        >>> peer_deviation(r, d, np.array([1, 1, 1, 2.0]))["x_pr"].round(2).tolist()
        [-0.2, 0.0, 0.2, nan]
    """
    g = pd.Series(groups, index=ranked.index)
    key = pd.Series(dates, index=ranked.index).astype(str) + "|" + g.astype(str)
    key = key.where(g.notna())
    grp = ranked.groupby(key.to_numpy(), dropna=True)
    mean = grp.transform("mean")
    cnt = grp.transform("count")
    mean = mean.where(cnt >= min_size)
    dev = ranked - mean.reindex(ranked.index)
    return dev.add_suffix("_pr")


def gauss_target(y: pd.Series, dates: np.ndarray) -> pd.Series:
    """日付内のガウス順位 ``Φ^{-1}((rank - 0.5) / n)``（欠損は欠損のまま）。

    Args:
        y (pd.Series): 翌月リターン（縦持ち）。
        dates (np.ndarray): 行ごとの日付キー。

    Returns:
        pd.Series: ガウス順位。

    Examples:
        >>> gauss_target(pd.Series([0.1, -0.2, np.nan, 0.0]), np.zeros(4)).round(3).tolist()
        [0.967, -0.967, nan, 0.0]
    """
    u = rank_uniform(y.to_frame("y"), dates)["y"]
    return pd.Series(norm.ppf(u.to_numpy(dtype=float)), index=y.index)


def ret_target(y: pd.Series, dates: np.ndarray, q: float = WINSOR_Q) -> pd.Series:
    """日付内で ``q`` / ``1 - q`` 分位に winsorize してから日付内平均を引いた超過リターン。

    Args:
        y (pd.Series): 翌月リターン（小数、縦持ち）。
        dates (np.ndarray): 行ごとの日付キー。
        q (float): winsorize の分位。

    Returns:
        pd.Series: 超過リターン（日付内平均 0）。

    Examples:
        >>> y = pd.Series([0.0, 0.1, 0.2, 10.0])
        >>> ret_target(y, np.zeros(4), q=0.0).round(3).tolist()
        [-2.575, -2.475, -2.375, 7.425]
        >>> abs(float(ret_target(y, np.zeros(4), q=0.25).sum())) < 1e-12
        True
    """
    g = y.groupby(dates, sort=False)
    lo = g.transform(lambda s: s.quantile(q))
    hi = g.transform(lambda s: s.quantile(1.0 - q))
    w = y.clip(lower=lo, upper=hi)
    return w - w.groupby(dates, sort=False).transform("mean")


def mask_low_coverage(
    y: pd.Series, dates: np.ndarray, min_frac: float = MIN_OBS_FRAC
) -> pd.Series:
    """値のある行の比率が ``min_frac`` 未満の日付を丸ごと欠損にする。

    Args:
        y (pd.Series): 縦持ちの値（行 = その日付の構成銘柄すべて）。
        dates (np.ndarray): 行ごとの日付キー。
        min_frac (float): 必要な比率。

    Returns:
        pd.Series: 同じ形の値。

    Examples:
        >>> y = pd.Series([1.0, np.nan, np.nan, 2.0, 3.0])
        >>> mask_low_coverage(y, np.array([0, 0, 0, 1, 1])).tolist()
        [nan, nan, nan, 2.0, 3.0]
    """
    frac = y.notna().groupby(dates, sort=False).transform("mean")
    return y.where(frac >= min_frac)


def to_long(panel: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    """日付 × 銘柄のパネルを、``mask`` が真のセルだけ行優先（日付 → 銘柄）で 1 次元に並べる。

    Args:
        panel (pd.DataFrame): ユニバースと同じ形に揃えたパネル。
        mask (np.ndarray): ユニバースの構成銘柄（bool、同じ形）。

    Returns:
        np.ndarray: 値（float）。

    Examples:
        >>> p = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
        >>> to_long(p, np.array([[True, False], [True, True]])).tolist()
        [1.0, 3.0, 4.0]
    """
    return panel.to_numpy(dtype=float)[mask]


@dataclass
class Dataset:
    """縦持ちの学習データ（行 = 月 × 構成銘柄、日付 → 銘柄の順）。

    Attributes:
        dates (np.ndarray): 行ごとのスコア月（datetime64）。
        bids (np.ndarray): 行ごとの銘柄コード。
        X (np.ndarray): 特徴量（float64、順位、欠損は 0.5）。
        feature_names (list[str]): 列名。
        y (dict[str, np.ndarray]): ターゲット（``gauss`` / ``ret``、欠損は NaN）。
        usable_dates (pd.DatetimeIndex): 特徴量が十分にある月（学習・検証に使える月）。
    """

    dates: np.ndarray
    bids: np.ndarray
    X: np.ndarray
    feature_names: list[str]
    y: dict[str, np.ndarray]
    usable_dates: pd.DatetimeIndex


def build_dataset(
    raw: dict[str, pd.DataFrame],
    universe: pd.DataFrame,
    fwd: pd.DataFrame,
    gics: pd.DataFrame | None = None,
    peer: bool = False,
    min_obs_frac: float = MIN_OBS_FRAC,
    min_feature_frac: float = MIN_FEATURE_FRAC,
) -> Dataset:
    """生のファクターパネルから順位特徴量とターゲットを作る。

    Args:
        raw (dict[str, pd.DataFrame]): 特徴量名 → 日付 × 銘柄の生の値（ユニバースと同じ形に揃えたもの）。
        universe (pd.DataFrame): ユニバース（非構成銘柄は NaN）。
        fwd (pd.DataFrame): 翌月リターン（スコア月 t に t+1 のリターン、小数）。
        gics (pd.DataFrame | None): GICS コード（``peer`` のときに必要）。
        peer (bool): 産業グループ内偏差を加えるか。
        min_obs_frac (float): ターゲットのある構成銘柄の比率の下限。
        min_feature_frac (float): いずれかの特徴量がある構成銘柄の比率の下限（下回る月は学習・検証に使わない）。

    Returns:
        Dataset: 縦持ちのデータ。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> u = pd.DataFrame(1.0, index=idx, columns=["A", "B", "C"])
        >>> x = pd.DataFrame([[1.0, 2.0, np.nan], [3.0, 2.0, 1.0]], index=idx, columns=u.columns)
        >>> f = pd.DataFrame([[0.1, 0.0, -0.1], [np.nan] * 3], index=idx, columns=u.columns)
        >>> ds = build_dataset({"x": x}, u, f)
        >>> ds.X[:, 0].tolist()
        [0.25, 0.75, 0.5, 0.8333333333333334, 0.5, 0.16666666666666666]
        >>> np.isnan(ds.y["gauss"][3:]).all()
        True
    """
    mask = universe.notna().to_numpy()
    rr, cc = np.nonzero(mask)
    dates = universe.index.to_numpy()[rr]
    bids = universe.columns.to_numpy()[cc]
    names = list(raw)
    vals = pd.DataFrame(
        {n: to_long(raw[n].reindex_like(universe), mask) for n in names}
    )
    ranked = rank_uniform(vals, dates)
    parts = [ranked]
    if peer:
        if gics is None:
            raise ValueError("peer には gics が必要です")
        ig = to_long(gics.reindex_like(universe), mask) // 10000
        dev = peer_deviation(ranked, dates, ig)
        parts.append(rank_uniform(dev, dates))
    feats = pd.concat(parts, axis=1)
    X = feats.fillna(0.5).to_numpy(dtype=np.float64)
    has_any = vals.notna().any(axis=1).groupby(dates, sort=False).mean()
    usable = pd.DatetimeIndex(has_any.index[has_any.to_numpy() >= min_feature_frac])
    y_raw = mask_low_coverage(
        pd.Series(to_long(fwd.reindex_like(universe), mask)), dates, min_obs_frac
    )
    y = {
        "gauss": gauss_target(y_raw, dates).to_numpy(),
        "ret": ret_target(y_raw, dates).to_numpy(),
    }
    return Dataset(dates, bids, X, list(feats.columns), y, usable.sort_values())


# ---------------------------------------------------------------------------- models


def ic_per_date(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> pd.Series:
    """日付ごとの順位 IC（Spearman）。予測が全員同値の日付は NaN。

    ``india-ai-model`` の ``ic_per_date_fast`` と同じ。

    Args:
        pred (np.ndarray): 予測。
        y (np.ndarray): ターゲット（欠損なし）。
        dates (np.ndarray): 行ごとの日付。

    Returns:
        pd.Series: 日付 → IC。

    Examples:
        >>> d = np.array([0, 0, 0, 1, 1, 1])
        >>> ic_per_date(np.array([1, 2, 3, 1, 2, 3.0]), np.array([1, 2, 3, 3, 2, 1.0]), d).tolist()
        [1.0, -1.0]
    """
    df = pd.DataFrame({"d": dates, "p": pred, "y": y})
    g = df.groupby("d", sort=True)
    rp = g["p"].rank()
    ry = g["y"].rank()
    rp = rp - rp.groupby(df["d"]).transform("mean")
    ry = ry - ry.groupby(df["d"]).transform("mean")
    num = (rp * ry).groupby(df["d"]).sum()
    den = np.sqrt((rp * rp).groupby(df["d"]).sum() * (ry * ry).groupby(df["d"]).sum())
    return num / den.replace(0, np.nan)


def mean_ic(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    """日付別順位 IC の平均（全日付が NaN なら NaN）。

    Args:
        pred (np.ndarray): 予測。
        y (np.ndarray): ターゲット。
        dates (np.ndarray): 行ごとの日付。

    Returns:
        float: 平均 IC。

    Examples:
        >>> mean_ic(np.ones(4), np.arange(4.0), np.zeros(4))
        nan
    """
    return float(ic_per_date(pred, y, dates).mean())


def param_grid(model: str) -> list[dict[str, float]]:
    """モデルのハイパーパラメータのグリッド。

    Args:
        model (str): ``ridge`` / ``lasso`` / ``enet`` / ``ols``。

    Returns:
        list[dict[str, float]]: パラメータの辞書のリスト（``ols`` は空の辞書 1 つ）。

    Examples:
        >>> len(param_grid("ridge")), len(param_grid("lasso")), len(param_grid("enet")), param_grid("ols")
        (6, 9, 27, [{}])
    """
    if model == "ridge":
        return [{"alpha": a} for a in RIDGE_ALPHAS]
    if model == "lasso":
        return [{"alpha": a} for a in LASSO_ALPHAS]
    if model == "enet":
        return [
            {"alpha": a, "l1_ratio": r} for r in ENET_L1_RATIOS for a in LASSO_ALPHAS
        ]
    if model == "ols":
        return [{}]
    raise ValueError(f"未知のモデル: {model}")


def make_estimator(model: str, params: dict[str, float]) -> Any:
    """sklearn の推定器を作る（切片あり）。

    Args:
        model (str): ``ridge`` / ``lasso`` / ``enet`` / ``ols``。
        params (dict[str, float]): :func:`param_grid` の 1 要素。

    Returns:
        Any: 未学習の推定器。

    Examples:
        >>> type(make_estimator("enet", {"alpha": 1e-3, "l1_ratio": 0.5})).__name__
        'ElasticNet'
    """
    if model == "ridge":
        return Ridge(alpha=params["alpha"])
    if model == "lasso":
        return Lasso(alpha=params["alpha"], max_iter=100000, tol=1e-6, precompute=True)
    if model == "enet":
        return ElasticNet(
            alpha=params["alpha"],
            l1_ratio=params["l1_ratio"],
            max_iter=100000,
            tol=1e-6,
            precompute=True,
        )
    if model == "ols":
        return LinearRegression()
    raise ValueError(f"未知のモデル: {model}")


@dataclass
class FitResult:
    """1 回の再学習の結果。

    Attributes:
        estimator (Any): 選んだパラメータの学習済み推定器。
        params (dict[str, float]): 選んだパラメータ。
        val_ic (float): 選んだパラメータの検証 IC。
        grid (list[dict[str, Any]]): グリッド全体の ``params``・``val_ic``・``converged``（座標降下が収束したか）。
        index (int): 選んだパラメータの ``grid`` 内の位置。
    """

    estimator: Any
    params: dict[str, float]
    val_ic: float
    grid: list[dict[str, Any]]
    index: int = 0


def fit_select(
    model: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    d_va: np.ndarray,
    grid: Sequence[dict[str, float]] | None = None,
    make: Callable[[str, dict[str, float]], Any] = make_estimator,
) -> FitResult:
    """グリッドの各パラメータで学習し、検証の平均順位 IC が最大のものを選ぶ。

    ``india-ai-model`` の ridge ``Model.fit`` と同じ（同点は先のもの。検証 IC が NaN = 予測が定数のものは選ばない。
    すべて NaN なら先頭）。

    Args:
        model (str): モデル名。
        X_tr (np.ndarray): 学習の特徴量。
        y_tr (np.ndarray): 学習のターゲット。
        X_va (np.ndarray): 検証の特徴量。
        y_va (np.ndarray): 検証のターゲット。
        d_va (np.ndarray): 検証の行ごとの日付。
        grid (Sequence[dict[str, float]] | None): パラメータのグリッド（既定は :func:`param_grid`）。
        make (Callable[[str, dict[str, float]], Any]): 推定器を作る関数。

    Returns:
        FitResult: 選んだ推定器と検証 IC。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.uniform(size=(400, 2)); y = X[:, 0] + 0.1 * rng.normal(size=400)
        >>> d = np.repeat(np.arange(4), 100)
        >>> r = fit_select("ridge", X, y, X, y, d, grid=[{"alpha": 1.0}, {"alpha": 1e6}])
        >>> r.params, r.val_ic > 0.9
        ({'alpha': 1.0}, True)
    """
    grid = list(grid) if grid is not None else param_grid(model)
    best: tuple[float, int, Any] | None = None
    records = []
    for j, p in enumerate(grid):
        est = make(model, p)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            est.fit(X_tr, y_tr)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        ic = mean_ic(est.predict(X_va), y_va, d_va) if len(X_va) else float("nan")
        records.append({**p, "val_ic": ic, "converged": converged})
        score = ic if np.isfinite(ic) else -np.inf
        if best is None or score > best[0]:
            best = (score, j, est)
    assert best is not None
    _, j, est = best
    return FitResult(est, dict(grid[j]), records[j]["val_ic"], records, j)


def coefficients(
    estimator: Any, feature_names: Sequence[str], scale: float = 1.0
) -> pd.Series:
    """切片と係数を ``scale`` 倍して返す。

    Args:
        estimator (Any): 学習済みの線形推定器。
        feature_names (Sequence[str]): 特徴量名。
        scale (float): ターゲットを標準化して学習したときの元の単位への倍率。

    Returns:
        pd.Series: ``intercept`` と各特徴量の係数。

    Examples:
        >>> m = LinearRegression().fit(np.array([[0.0], [1.0]]), np.array([1.0, 3.0]))
        >>> coefficients(m, ["x"], 2.0).round(6).tolist()
        [2.0, 4.0]
    """
    coef = np.asarray(estimator.coef_, dtype=float).ravel() * scale
    return pd.Series(
        np.r_[float(estimator.intercept_) * scale, coef],
        index=["intercept", *feature_names],
    )


def run_walkforward(
    ds: Dataset,
    model: str,
    target: str,
    cfg: WalkForwardConfig,
    horizon: int = 1,
    grid: Sequence[dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    """1 変種のウォークフォワード学習と予測。

    ``ret`` ターゲットは学習期間のターゲットの標準偏差で割って学習し、予測と係数を元の単位（小数 / 月）に戻す
    （Ridge・OLS では結果は変わらない。Lasso / Elastic Net の ``alpha`` のグリッドをターゲットの単位に依らなくするため）。

    Args:
        ds (Dataset): :func:`build_dataset` の戻り値。
        model (str): ``ridge`` / ``lasso`` / ``enet`` / ``ols``。
        target (str): ``gauss`` または ``ret``。
        cfg (WalkForwardConfig): ウォークフォワードの設定。
        horizon (int): ホライズン（月）。
        grid (Sequence[dict[str, float]] | None): パラメータのグリッド（既定は :func:`param_grid`）。

    Returns:
        tuple[pd.DataFrame, list[dict[str, Any]], pd.DataFrame]: 予測（``date`` / ``bid`` / ``score`` / ``T``）、
        再学習ごとの情報、係数（再学習点 × ``intercept`` + 特徴量）。

    Examples:
        >>> idx = pd.date_range("2007-01-31", "2013-03-31", freq="M")
        >>> rng = np.random.default_rng(0)
        >>> u = pd.DataFrame(1.0, index=idx, columns=[f"S{i}" for i in range(60)])
        >>> x = pd.DataFrame(rng.normal(size=u.shape), index=idx, columns=u.columns)
        >>> f = x * 0.01 + pd.DataFrame(rng.normal(size=u.shape), index=idx, columns=u.columns) * 0.01
        >>> ds = build_dataset({"x": x}, u, f)
        >>> pred, info, coefs = run_walkforward(ds, "ols", "gauss", WalkForwardConfig())
        >>> pred["date"].min().strftime("%Y-%m"), len(info), coefs.loc[:, "x"].iloc[0] > 0
        ('2012-12', 1, True)
    """
    all_dates = pd.DatetimeIndex(np.unique(ds.dates))
    splits = make_splits(all_dates, cfg, horizon)
    y_all = ds.y[target]
    has_y = ~np.isnan(y_all)
    usable = np.isin(ds.dates, ds.usable_dates.values)
    preds, infos, coefs = [], [], {}
    for s in splits:
        t0 = time.time()
        tr = (
            np.isin(ds.dates, np.array(s.train, dtype="datetime64[ns]"))
            & has_y
            & usable
        )
        va = np.isin(ds.dates, np.array(s.val, dtype="datetime64[ns]")) & has_y & usable
        pr = np.isin(ds.dates, np.array(s.predict, dtype="datetime64[ns]"))
        scale = float(np.std(y_all[tr])) if target == "ret" else 1.0
        res = fit_select(
            model,
            ds.X[tr],
            y_all[tr] / scale,
            ds.X[va],
            y_all[va] / scale,
            ds.dates[va],
            grid,
        )
        score = res.estimator.predict(ds.X[pr]) * scale
        preds.append(
            pd.DataFrame(
                {"date": ds.dates[pr], "bid": ds.bids[pr], "score": score, "T": s.T}
            )
        )
        c = coefficients(res.estimator, ds.feature_names, scale)
        coefs[s.T] = c
        infos.append(
            {
                "T": str(s.T.date()),
                "n_train": int(tr.sum()),
                "n_val": int(va.sum()),
                "n_train_months": len(np.unique(ds.dates[tr])),
                "train_start": str(pd.Timestamp(ds.dates[tr].min()).date()),
                "train_end": str(pd.Timestamp(ds.dates[tr].max()).date()),
                "val_start": str(pd.Timestamp(ds.dates[va].min()).date()),
                "val_end": str(pd.Timestamp(ds.dates[va].max()).date()),
                "params": res.params,
                "val_ic": res.val_ic,
                "n_nonzero": int((c.drop("intercept").abs() > 0).sum()),
                "converged": res.grid[res.index]["converged"],
                "target_scale": scale,
                "grid": res.grid,
                "seconds": round(time.time() - t0, 2),
            }
        )
    pred = pd.concat(preds, ignore_index=True).sort_values(
        ["date", "bid"], kind="mergesort"
    )
    coef_df = pd.DataFrame(coefs).T
    coef_df.index.name = "T"
    return pred.reset_index(drop=True), infos, coef_df


# ---------------------------------------------------------------------------- data I/O


def list_all_factors(input_root: Path = INPUT_ROOT) -> list[str]:
    """``alpha/core`` と ``alpha/cgo`` のファクター名（``core/...``・``cgo/...``）を列挙する。

    Args:
        input_root (Path): 入力ルート。

    Returns:
        list[str]: ファクター名（グループ → 名前の昇順）。
    """
    out = []
    for grp in ("core", "cgo"):
        base = Path(input_root) / "alpha" / grp
        out += [f"{grp}/{p.name}" for p in sorted(base.iterdir()) if p.is_dir()]
    return out


def missing_fraction(raw: dict[str, pd.DataFrame], universe: pd.DataFrame) -> pd.Series:
    """ユニバース内の欠損率（全月プール）。

    Args:
        raw (dict[str, pd.DataFrame]): 特徴量名 → パネル。
        universe (pd.DataFrame): ユニバース。

    Returns:
        pd.Series: 特徴量名 → 欠損率。

    Examples:
        >>> u = pd.DataFrame([[1.0, 1.0, np.nan]])
        >>> missing_fraction({"x": pd.DataFrame([[1.0, np.nan, 5.0]])}, u).tolist()
        [0.5]
    """
    mask = universe.notna().to_numpy()
    return pd.Series(
        {
            n: float(np.isnan(to_long(p.reindex_like(universe), mask)).mean())
            for n, p in raw.items()
        }
    )


def write_alpha(pred: pd.DataFrame, name: str, input_root: Path = INPUT_ROOT) -> Path:
    """予測を ``alpha/ml_core/{name}/YYYYMM.dat`` に書き出す（既存のファイルは消してから書く）。

    Args:
        pred (pd.DataFrame): ``date`` / ``bid`` / ``score`` 列。
        name (str): スコア名。
        input_root (Path): 入力ルート。

    Returns:
        Path: 出力ディレクトリ。

    Examples:
        >>> import tempfile
        >>> root = Path(tempfile.mkdtemp())
        >>> p = pd.DataFrame({"date": pd.to_datetime(["2020-01-31"] * 2), "bid": ["INDAAA1", "INDAAB1"],
        ...                   "score": [0.5, -0.5]})
        >>> _ = write_alpha(p, "demo", root)
        >>> InputStore(root).alpha("ml_core/demo").iloc[0].tolist()
        [0.5, -0.5]
    """
    out = Path(input_root) / "alpha" / ALPHA_GROUP / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for d, g in pred.groupby("date"):
        write_score_file(
            out / f"{to_int(pd.Timestamp(d))}.dat", name, g.set_index("bid")["score"]
        )
    return out


@dataclass
class Inputs:
    """全変種で共有する入力。

    Attributes:
        universe (pd.DataFrame): ユニバース（日付 × 銘柄）。
        fwd (pd.DataFrame): 翌月 ``drtn``（スコア月 t）。
        gics (pd.DataFrame): GICS コード。
        raw (dict[str, pd.DataFrame]): ファクター名 → パネル（ユニバースと同じ形）。
        feature_sets (dict[str, list[str]]): 特徴量セット名 → ファクター名（``all`` は欠損率で絞った後）。
        dropped (dict[str, float]): ``all`` から落としたファクター → 欠損率。
    """

    universe: pd.DataFrame
    fwd: pd.DataFrame
    gics: pd.DataFrame
    raw: dict[str, pd.DataFrame]
    feature_sets: dict[str, list[str]]
    dropped: dict[str, float]


def load_inputs(
    input_root: Path = INPUT_ROOT, sets: Sequence[str] = tuple(FEATURE_SETS)
) -> Inputs:
    """ユニバース・翌月リターン・GICS・ファクターを読む。

    Args:
        input_root (Path): 入力ルート。
        sets (Sequence[str]): 読む特徴量セット。

    Returns:
        Inputs: 共有の入力。
    """
    store = InputStore(input_root)
    univ = store.universe(START, None)
    end = to_int(univ.index[-1])
    rtn = store.returns(RISK_MODEL, "rtn", START, None)
    fwd = forward_returns(rtn.reindex(columns=univ.columns), 1).reindex(
        index=univ.index
    )
    gics = store.alpha("attributes/gics", START, end).reindex_like(univ)
    resolved: dict[str, list[str]] = {}
    for s in sets:
        v = FEATURE_SETS[s]
        resolved[s] = list(v) if v is not None else list_all_factors(input_root)
    names = sorted({n for v in resolved.values() for n in v})
    raw = {
        n: store.alpha(n, START, end).reindex_like(univ).where(univ.notna())
        for n in names
    }
    dropped: dict[str, float] = {}
    if "all" in resolved:
        miss = missing_fraction({n: raw[n] for n in resolved["all"]}, univ)
        dropped = {
            k: round(float(v), 4) for k, v in miss[miss > MAX_MISSING_FRAC].items()
        }
        resolved["all"] = [n for n in resolved["all"] if n not in dropped]
    logger.info(
        "入力: ユニバース %s〜%s、ファクター %d 本、all から除外 %d 本",
        univ.index[0].date(),
        univ.index[-1].date(),
        len(raw),
        len(dropped),
    )
    return Inputs(univ, fwd, gics, raw, resolved, dropped)


def run_variant(
    name: str,
    spec: VariantSpec,
    inputs: Inputs,
    cfg: WalkForwardConfig,
    data_dir: Path = DATA_DIR,
    input_root: Path | None = INPUT_ROOT,
) -> dict[str, Any]:
    """1 変種を学習し、予測・係数・情報を書き出す。

    Args:
        name (str): 変種名。
        spec (VariantSpec): 定義。
        inputs (Inputs): :func:`load_inputs` の戻り値。
        cfg (WalkForwardConfig): ウォークフォワードの設定。
        data_dir (Path): ``data/ml_core`` の出力先。
        input_root (Path | None): alpha の出力ルート（``None`` なら alpha を書かない）。

    Returns:
        dict[str, Any]: ``meta.json`` に載せる要約（期間・特徴量数・所要時間）。
    """
    t0 = time.time()
    feats = inputs.feature_sets[spec.features]
    raw = {n.split("/", 1)[1]: inputs.raw[n] for n in feats}
    ds = build_dataset(raw, inputs.universe, inputs.fwd, inputs.gics, peer=spec.peer)
    pred, info, coefs = run_walkforward(ds, spec.model, spec.target, cfg)
    out = Path(data_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    pred.to_pickle(out / "pred.pkl")
    coefs.to_pickle(out / "coefs.pkl")
    (out / "fit_info.json").write_text(
        json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if input_root is not None:
        write_alpha(pred, name, input_root)
    summary = {
        **asdict(spec),
        "n_features": len(ds.feature_names),
        "first_date": str(pred["date"].min().date()),
        "last_date": str(pred["date"].max().date()),
        "n_months": int(pred["date"].nunique()),
        "first_usable_date": str(ds.usable_dates[0].date()),
        "seconds": round(time.time() - t0, 1),
    }
    logger.info("%s: %s", name, json.dumps(summary, ensure_ascii=False))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: 引数。

    Examples:
        >>> parse_args(["--variants", "ridge_comp", "--no-alpha"]).variants
        ['ridge_comp']
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS)
    )
    p.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--no-alpha", action="store_true", help="alpha ファイルを書かない")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """全変種（または指定した変種）を学習して書き出す。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    a = parse_args(argv)
    cfg = WalkForwardConfig()
    sets = sorted({VARIANTS[v].features for v in a.variants})
    inputs = load_inputs(a.input_root, sets)
    input_root = None if a.no_alpha else a.input_root
    # 1 変種は数秒〜数十秒なので直列で回す（fork したプロセスで BLAS のスレッドが競合して極端に遅くなった）
    results = {
        v: run_variant(v, VARIANTS[v], inputs, cfg, a.data_dir, input_root)
        for v in a.variants
    }
    meta_path = Path(a.data_dir) / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"variants": {}}
    meta["variants"].update(results)
    all_dates = pd.DatetimeIndex(inputs.universe.index)
    meta.update(
        {
            "walkforward": {**asdict(cfg), "horizon": 1, "refit_with_val": False},
            "feature_sets": {
                **meta.get("feature_sets", {}),
                **{k: v for k, v in inputs.feature_sets.items()},
            },
            "comp_note": "comp は comp_ew のスリーブの経験的な再構成（スリーブ Blom の横断面回帰で特定）",
            "dropped_from_all": inputs.dropped or meta.get("dropped_from_all", {}),
            "rank": "uniform (rank-0.5)/n within date over universe, NaN -> 0.5",
            "targets": {
                "gauss": "日付内ガウス順位の翌月 drtn",
                "ret": f"翌月 drtn を日付内 {WINSOR_Q:.0%}/{1 - WINSOR_Q:.0%} で winsorize し日付内平均を引いたもの（小数/月）",
            },
            "min_obs_frac": MIN_OBS_FRAC,
            "min_feature_frac": MIN_FEATURE_FRAC,
            "grids": {
                "ridge": list(RIDGE_ALPHAS),
                "lasso": list(LASSO_ALPHAS),
                "enet": {"alpha": list(LASSO_ALPHAS), "l1_ratio": list(ENET_L1_RATIOS)},
            },
            "splits": split_table(make_splits(all_dates, cfg, 1))
            .reset_index()
            .astype(str)
            .to_dict(orient="records"),
        }
    )
    Path(a.data_dir).mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("meta -> %s", meta_path)


if __name__ == "__main__":
    main()
