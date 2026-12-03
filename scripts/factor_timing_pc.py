"""ポートフォリオ特性によるファクタータイミング（Kagkadis–Nolte–Nolte–Vasilas 2024, RAPS）のインド版。

論文の手順（定式化は ``experiments/factor_timing/README.md`` の 03・04 の節）:

1. ポートフォリオ特性（:func:`portfolio_characteristics`）: 各ファクター :math:`n` のロング脚・ショート脚について、
   銘柄特性 :math:`m` の平均の差を月末 :math:`t` に記録し、:math:`N\\times M` の行列 :math:`C_t` を作る。
   各月、特性ごとにファクター間で標準化する（:func:`cross_section_standardize`）。
   インド版では、特性は **全期間そろうファクターのスコアそのもの**（118 本）と agnostic の割安度 2 本。
   銘柄の値はユニバース内のパーセンタイル − 0.5（外れ値に頑健）。
2. 左辺の圧縮（:func:`pc_loadings`）: ファクターリターンを PCA または RPPCA（:math:`\\gamma=10`）で上位
   :math:`K` 本の主成分（PC）に圧縮する。PC :math:`i` の特性は :math:`H_{t,i}=w_i'C_t`。
3. 右辺の回転（:func:`rotation_scores`）: :math:`H_i` を PCA または PLS で成分に回す。
4. 予測（:func:`pc_char_forecasts`）: 第 1 成分だけの OLS（単一成分）か、全成分の LASSO。回転後の成分は直交するので、
   LASSO はソフト閾値の閉形式になる（:func:`soft_threshold_path`）。罰則は、直近 ``val_months`` か月の逐次予測の
   2 乗誤差が最小のものを PC ごと・月ごとに選ぶ（論文の逐次クロスバリデーション）。
   PC の予測 :math:`\\hat z` を :math:`\\hat R=W\\hat z` で個別ファクターに戻す。
5. ベンチマーク: 過去平均、PC 平均（特性を使わない :math:`W\\bar z`）、1 / 12 か月ファクターモメンタム、
   PC 自身の B/P（HKS、:func:`pc_own_predictor_forecasts`）、自身の発行スプレッド（:func:`univariate_forecasts`）、
   ファクターごとの全特性 LASSO（:func:`asset_lasso_forecasts`、論文 5 章の簡易版）。
6. 評価（:func:`forecast_summary`, :func:`dm_stat`, :func:`factor_strategies`）: Total OOS :math:`R^2`、
   修正 Diebold–Mariano、予測と実現のクロスセクション相関、符号的中率、LSS / TSFM / CSFM。

予測の行の約束は ``factor_timing`` と同じ: 行 :math:`t`（月末 :math:`t`）の予測は、:math:`t` までの情報で作った
:math:`R_{t+1}` の予測。学習には :math:`R_{u+1}` が月末 :math:`t` までに実現したペア（:math:`u\\le t-1`）だけを使う。

出力（``build``）: ``data/factor_timing/``

- ``pchar.npz``: ``ls``（Q5−Q1）、``q5u``（Q5 − ユニバース）、``q1u``（Q1 − ユニバース）の
  （スコア月, 資産, 特性）配列と ``months`` / ``assets`` / ``chars``

Examples:
    ポートフォリオ特性を作る（``factor_timing.py`` のパネルの後。3 分ほど）::

        uv run python scripts/factor_timing_pc.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import lasso_path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import factor_timing as ft  # noqa: E402
from build_style_dtw import build_style_scores  # noqa: E402

from alphaeval.io import InputStore  # noqa: E402

logger = logging.getLogger("factor_timing_pc")

#: 罰則 :math:`\\lambda=\\text{frac}\\times\\lambda_{\\max}` の候補（1 = 定数項だけ、0 = 全成分の OLS）。
DEFAULT_FRACS: tuple[float, ...] = (*np.geomspace(1.0, 0.01, 25).tolist(), 0.0)

#: ファクターごとの全特性 LASSO（:func:`asset_lasso_forecasts`）の罰則の候補。
ASSET_FRACS: tuple[float, ...] = tuple(np.geomspace(1.0, 0.02, 20).tolist())

#: 特性に加える agnostic の割安度。
EXTRA_CHARS: tuple[str, ...] = ("agnostic/afa_ts", "agnostic/afa_ridge")

STYLES: tuple[str, ...] = (
    "Stock Value", "Flow Value", "Profitability", "Growth", "Shareholder Return",
    "Momentum", "Volatility", "Financial Quality", "Size",
)  # fmt: skip


# ---------------------------------------------------------------------------- パネル


def centered_ranks(x: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """ユニバース内のパーセンタイル :math:`(\\mathrm{rank}-0.5)/N - 0.5`（範囲 :math:`(-0.5, 0.5)`）。

    Args:
        x (pd.DataFrame): 月末 × 銘柄の特性。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。

    Returns:
        pd.DataFrame: 同じ形。ユニバース外・欠損は NaN。

    Examples:
        >>> x = pd.DataFrame([[3.0, 1.0, 2.0, np.nan]])
        >>> centered_ranks(x, x.notna()).round(3).iloc[0].tolist()
        [0.333, -0.333, 0.0, nan]
    """
    s = x.where(universe)
    n = s.notna().sum(axis=1)
    return s.rank(axis=1).sub(0.5).div(n, axis=0) - 0.5


def portfolio_characteristics(
    legs: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
    char_ranks: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """ファクター（資産）ごとの脚の特性の平均の差を（月, 資産, 特性）の配列で返す。

    各脚の平均は、その特性が欠損でない銘柄だけで取る。脚が空、または特性のある銘柄が無い月は NaN。

    Args:
        legs (Mapping[str, tuple[pd.DataFrame, pd.DataFrame]]): 資産名 → (Q5, Q1) の真偽値（月末 × 銘柄）。
        char_ranks (Mapping[str, pd.DataFrame]): 特性名 → :func:`centered_ranks`（同じ形）。
        universe (pd.DataFrame): 月末 × 銘柄の真偽値。

    Returns:
        dict[str, np.ndarray]: ``ls``（Q5 − Q1）、``q5u``（Q5 − ユニバース）、``q1u``（Q1 − ユニバース）。
            形は (月, 資産, 特性)、float32。

    Examples:
        >>> u = pd.DataFrame([[True] * 4])
        >>> top = pd.DataFrame([[False, False, False, True]])
        >>> bot = pd.DataFrame([[True, False, False, False]])
        >>> r = {"c": pd.DataFrame([[-0.375, -0.125, 0.125, 0.375]])}
        >>> out = portfolio_characteristics({"f": (top, bot)}, r, u)
        >>> float(out["ls"][0, 0, 0]), float(out["q5u"][0, 0, 0]), float(out["q1u"][0, 0, 0])
        (0.75, 0.375, -0.375)
    """
    names = list(legs)
    chars = list(char_ranks)
    T = len(universe)
    P = np.stack([char_ranks[c].to_numpy(dtype=float) for c in chars], axis=2)
    ok = np.isfinite(P)
    P0 = np.where(ok, P, 0.0)
    okf = ok.astype(float)
    U = universe.to_numpy(dtype=float)
    out = {
        k: np.full((T, len(names), len(chars)), np.nan, dtype=np.float32)
        for k in ("ls", "q5u", "q1u")
    }
    top = np.stack([legs[n][0].to_numpy(dtype=float) for n in names], axis=1)
    bot = np.stack([legs[n][1].to_numpy(dtype=float) for n in names], axis=1)

    def leg_mean(mask: np.ndarray, t: int) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (mask @ P0[t]) / (mask @ okf[t])

    for t in range(T):
        u = (U[t] * np.isfinite(U[t]))[None, :]
        mu = leg_mean(u, t)[0]
        m5 = leg_mean(top[t], t)
        m1 = leg_mean(bot[t], t)
        out["ls"][t] = m5 - m1
        out["q5u"][t] = m5 - mu
        out["q1u"][t] = m1 - mu
    return out


def cross_section_standardize(
    C: np.ndarray, ref: Sequence[int] | None = None
) -> np.ndarray:
    """各月・各特性を資産間で標準化し、欠損を 0（平均）で埋める（論文 2 章）。

    Args:
        C (np.ndarray): (月, 資産, 特性)。
        ref (Sequence[int] | None): 平均・標準偏差を取る資産の位置（省略時は全資産）。参照に入らない資産
            （スタイルなど）も同じ平均・標準偏差で変換する。

    Returns:
        np.ndarray: 同じ形の float64。

    Examples:
        >>> C = np.array([[[1.0], [3.0], [np.nan]]])
        >>> cross_section_standardize(C)[0, :, 0].tolist()
        [-1.0, 1.0, 0.0]
    """
    C = np.asarray(C, dtype=float)
    R = C if ref is None else C[:, list(ref), :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(R, axis=1, keepdims=True)
        sd = np.nanstd(R, axis=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
    return np.nan_to_num((C - mu) / sd)


def complete_factors(meta: pd.DataFrame, n_months: int = 223) -> list[str]:
    """全期間（既定 223 か月）のリターンがそろう common / indian のファクター（反転版を除く）。

    Args:
        meta (pd.DataFrame): ``factor_timing`` の ``meta.csv``。
        n_months (int): 必要な月数。

    Returns:
        list[str]: ファクター名。
    """
    m = meta[
        meta["group"].isin(["core", "alt", "india"])
        & ~meta["negated"]
        & (meta["n_months"] >= n_months)
    ]
    return m["name"].tolist()


def build(
    input_root: Path,
    out_dir: Path,
    start: int = ft.START,
    end: int = ft.END,
) -> None:
    """ポートフォリオ特性を作って ``out_dir/pchar.npz`` に保存する。

    資産は ``meta.csv`` の common / indian（反転版を除く）とスタイル 9 本。特性は全期間そろうファクターのスコアと
    :data:`EXTRA_CHARS`。

    Args:
        input_root (Path): ``input/msci_india_imi``。
        out_dir (Path): ``factor_timing`` のパネルの出力先（``meta.csv`` を読む）。
        start (int): 開始スコア月（YYYYMM）。
        end (int): 終了スコア月（YYYYMM）。
    """
    store = InputStore(input_root)
    meta = pd.read_csv(out_dir / "meta.csv")
    univ_w = store.universe(start, end)
    months, cols = univ_w.index, univ_w.columns
    univ = univ_w.notna()

    def mon(df: pd.DataFrame) -> pd.DataFrame:
        return df.reindex(index=months, columns=cols)

    base = meta[meta["group"].isin(["core", "alt", "india"]) & ~meta["negated"]]
    char_names = complete_factors(meta) + list(EXTRA_CHARS)
    style = {f"style/{k}": mon(v) for k, v in build_style_scores(store, univ_w).items()}
    scores = {n: mon(store.alpha(n, start, end)) for n in base["name"]}
    scores.update(style)
    for c in EXTRA_CHARS:
        scores.setdefault(c, mon(store.alpha(c, start, end)))
    logger.info("スコア %d 本を読んだ", len(scores))
    ranks = {c: centered_ranks(scores[c], univ) for c in char_names}
    assets = [*base["name"], *style]
    legs = {a: ft.leg_masks(scores[a], univ) for a in assets}
    res = portfolio_characteristics(legs, ranks, univ)
    np.savez_compressed(
        out_dir / "pchar.npz",
        months=months.to_numpy(),
        assets=np.array(assets),
        chars=np.array(char_names),
        **res,
    )
    logger.info(
        "保存: %s（資産 %d、特性 %d）",
        out_dir / "pchar.npz",
        len(assets),
        len(char_names),
    )


def load_pchar(out_dir: str | Path = ft.DEFAULT_OUT_DIR) -> dict[str, object]:
    """:func:`build` の出力を読む。

    Args:
        out_dir (str | Path): 出力先。

    Returns:
        dict[str, object]: ``months``（DatetimeIndex）、``assets`` / ``chars``（list）、``ls`` / ``q5u`` / ``q1u``
            （(月, 資産, 特性) の float64 配列）。

    Examples:
        >>> pc = load_pchar("../../data/factor_timing")  # doctest: +SKIP
    """
    z = np.load(Path(out_dir) / "pchar.npz", allow_pickle=False)
    return {
        "months": pd.DatetimeIndex(z["months"]),
        "assets": z["assets"].tolist(),
        "chars": z["chars"].tolist(),
        **{k: z[k].astype(float) for k in ("ls", "q5u", "q1u")},
    }


def select_characteristics(
    pc: Mapping[str, object],
    names: Sequence[str],
    index: pd.DatetimeIndex,
    kind: str = "ls",
) -> np.ndarray:
    """資産名（反転版 ``-`` を含む）の特性を (月, 資産, 特性) で取り出し、``index`` の月にそろえる。

    反転版は、``ls`` では符号を反転し、``q5u`` では元の ``q1u``（元の Q1 がロング脚になる）を使う。

    Args:
        pc (Mapping[str, object]): :func:`load_pchar` の出力。
        names (Sequence[str]): 資産名。
        index (pd.DatetimeIndex): 月末（リターンのパネルの行）。
        kind (str): ``ls``（Q5 − Q1）か ``lo``（ロング脚 − ユニバース）。

    Returns:
        np.ndarray: (len(index), len(names), 特性)。``pchar`` に無い月は NaN。
    """
    pos = {a: i for i, a in enumerate(pc["assets"])}
    rows = pc["months"].get_indexer(index)
    out = np.full((len(index), len(names), len(pc["chars"])), np.nan)
    have = rows >= 0
    for j, n in enumerate(names):
        neg = n.startswith("-")
        i = pos[n.lstrip("-")]
        if kind == "ls":
            src = -pc["ls"][:, i, :] if neg else pc["ls"][:, i, :]
        elif kind == "lo":
            src = pc["q1u"][:, i, :] if neg else pc["q5u"][:, i, :]
        else:
            raise ValueError(kind)
        out[have, j, :] = src[rows[have]]
    return out


# ---------------------------------------------------------------------------- 推定の部品


def pc_loadings(
    R: np.ndarray, k: int, method: str = "pca", gamma: float = 10.0
) -> np.ndarray:
    """リターンの主成分のローディング :math:`W`（:math:`N\\times K`、列は単位ベクトル）。

    ``pca`` は共分散行列、``rppca`` は :math:`R'R/T+\\gamma\\bar R\\bar R'`（Lettau–Pelger）の固有ベクトル。
    符号はローディングの和が正になる向きにそろえる（予測には影響しない）。

    Args:
        R (np.ndarray): :math:`T\\times N` のリターン（欠損なし）。
        k (int): 主成分の数。
        method (str): ``pca`` / ``rppca``。
        gamma (float): RPPCA の :math:`\\gamma`。

    Returns:
        np.ndarray: :math:`N\\times K`。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> f = rng.normal(size=(500, 1))
        >>> R = f @ np.array([[3.0, 4.0]]) / 5 + 0.01 * rng.normal(size=(500, 2))
        >>> pc_loadings(R, 1).round(2).ravel().tolist()
        [0.6, 0.8]
    """
    T = len(R)
    if method == "pca":
        S = np.cov(R, rowvar=False, bias=True)
    elif method == "rppca":
        m = R.mean(axis=0)
        S = R.T @ R / T + gamma * np.outer(m, m)
    else:
        raise ValueError(method)
    val, vec = np.linalg.eigh(S)
    W = vec[:, np.argsort(val)[::-1][:k]]
    return W * np.where(W.sum(axis=0) < 0, -1.0, 1.0)


def nipals_rotation(X: np.ndarray, y: np.ndarray, n_components: int) -> np.ndarray:
    """単変量 :math:`y` の PLS（NIPALS）で、中心化済みの :math:`X` をスコアに写す行列 :math:`W(P'W)^{-1}` を返す。

    スコア :math:`XR` の列は互いに直交する。

    Args:
        X (np.ndarray): :math:`T\\times M`（中心化済み）。
        y (np.ndarray): 長さ :math:`T`（中心化済み）。
        n_components (int): 成分数の上限。

    Returns:
        np.ndarray: :math:`M\\times k`（:math:`k\\le` ``n_components``、退化したら打ち切る）。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(100, 4)); X -= X.mean(0)
        >>> y = X[:, 0] + rng.normal(size=100); y -= y.mean()
        >>> S = X @ nipals_rotation(X, y, 3)
        >>> bool(abs(S[:, 0] @ S[:, 1]) < 1e-8)
        True
    """
    Xk, yk = X.copy(), y.copy()
    Ws, Ps = [], []
    for _ in range(n_components):
        w = Xk.T @ yk
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            break
        w /= nw
        t = Xk @ w
        tt = t @ t
        if tt < 1e-12:
            break
        p = Xk.T @ t / tt
        Xk = Xk - np.outer(t, p)
        yk = yk - (yk @ t / tt) * t
        Ws.append(w)
        Ps.append(p)
    if not Ws:
        return np.zeros((X.shape[1], 0))
    W, P = np.column_stack(Ws), np.column_stack(Ps)
    return W @ np.linalg.inv(P.T @ W)


def rotation_scores(
    H: np.ndarray,
    z: np.ndarray,
    h_new: np.ndarray,
    method: str = "pls",
    n_components: int = 20,
    clip_z: float | None = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """PC の特性 :math:`H`（学習）と予測時点の :math:`h` を、PCA または PLS の成分スコアに写す。

    :math:`H` の各列を学習期間の平均・標準偏差で標準化し（``clip_z`` で打ち切り）、PCA（分散の大きい順）か
    PLS（:math:`z` との共分散）で回す。返すスコアは学習期間で中心化・直交していて、各列の標準偏差は 1 に揃える。

    Args:
        H (np.ndarray): :math:`T\\times M` の学習期間の特性。
        z (np.ndarray): 長さ :math:`T` の翌月の PC リターン。
        h_new (np.ndarray): 長さ :math:`M` の予測時点の特性。
        method (str): ``pca`` / ``pls``。
        n_components (int): 成分数の上限（:math:`T-2` と :math:`M` でも打ち切る）。
        clip_z (float | None): 標準化した特性の打ち切り。

    Returns:
        tuple[np.ndarray, np.ndarray]: (学習スコア :math:`T\\times k`, 予測時点のスコア 長さ :math:`k`)。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> H = rng.normal(size=(60, 5)); z = rng.normal(size=60)
        >>> X, x = rotation_scores(H, z, H[-1], "pca", 3)
        >>> X.shape, bool(np.allclose(X.T @ X / 60, np.eye(3)))
        ((60, 3), True)
    """
    mu, sd = H.mean(axis=0), H.std(axis=0)
    use = sd > 1e-12
    Hs = (H[:, use] - mu[use]) / sd[use]
    hs = (h_new[use] - mu[use]) / sd[use]
    if clip_z is not None:
        Hs, hs = np.clip(Hs, -clip_z, clip_z), np.clip(hs, -clip_z, clip_z)
    mc = Hs.mean(axis=0)
    Hs, hs = Hs - mc, hs - mc
    k = max(0, min(n_components, Hs.shape[1], len(Hs) - 2))
    if k == 0:
        return np.zeros((len(Hs), 0)), np.zeros(0)
    if method == "pca":
        _, _, Vt = np.linalg.svd(Hs, full_matrices=False)
        Rot = Vt[:k].T
    elif method == "pls":
        Rot = nipals_rotation(Hs, z - z.mean(), k)
    else:
        raise ValueError(method)
    X, x = Hs @ Rot, hs @ Rot
    s = X.std(axis=0)
    keep = s > 1e-10
    return X[:, keep] / s[keep], x[keep] / s[keep]


def soft_threshold_path(
    X: np.ndarray, z: np.ndarray, x_new: np.ndarray, fracs: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """直交・標準化済みの説明変数での LASSO の解（ソフト閾値）による予測の経路。

    目的関数 :math:`\\frac{1}{2T}\\lVert z-\\bar z-X\\beta\\rVert^2+\\lambda\\lVert\\beta\\rVert_1` は、
    :math:`X'X/T=I` なら :math:`\\hat\\beta_m=\\mathrm{sign}(c_m)\\max(|c_m|-\\lambda,0)`、
    :math:`c=X'(z-\\bar z)/T`。:math:`\\lambda=\\text{frac}\\times\\max_m|c_m|`。

    Args:
        X (np.ndarray): :math:`T\\times k`（中心化・直交・各列の分散 1）。
        z (np.ndarray): 長さ :math:`T`。
        x_new (np.ndarray): 長さ :math:`k`。
        fracs (Sequence[float]): :math:`\\lambda/\\lambda_{\\max}` の候補。

    Returns:
        tuple[np.ndarray, np.ndarray]: (予測 長さ F, 選ばれた成分数 長さ F)。

    Examples:
        >>> X = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
        >>> z = np.array([2.0, 0.0, 1.0, -1.0])
        >>> p, n = soft_threshold_path(X, z, np.array([1.0, 0.0]), [1.0, 0.5, 0.0])
        >>> p.tolist(), n.tolist()
        ([0.5, 1.0, 1.5], [0, 1, 2])
    """
    zbar = float(z.mean())
    fr = np.asarray(fracs, dtype=float)
    if X.shape[1] == 0:
        return np.full(len(fr), zbar), np.zeros(len(fr), dtype=int)
    c = X.T @ (z - zbar) / len(z)
    lam = fr[:, None] * np.abs(c).max()
    b = np.sign(c)[None, :] * np.maximum(np.abs(c)[None, :] - lam, 0.0)
    return zbar + b @ x_new, (b != 0).sum(axis=1)


def choose_by_validation(
    errors: np.ndarray, t: int, val_months: int, min_val: int = 12
) -> int | None:
    """月 :math:`t` の直前 ``val_months`` か月の 2 乗誤差の合計が最小の候補の位置。

    Args:
        errors (np.ndarray): (月, 候補) の 2 乗誤差（行 :math:`v` は月 :math:`v` の予測の誤差。未実現は NaN）。
        t (int): 予測する月の位置（:math:`v\\le t-1` だけを使う）。
        val_months (int): 検証の月数。
        min_val (int): 必要な検証月数（未満なら ``None``）。

    Returns:
        int | None: 候補の位置。

    Examples:
        >>> e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 9.0]])
        >>> choose_by_validation(e, 2, 2, 1), choose_by_validation(e, 3, 3, 1)
        (1, 0)
    """
    win = errors[max(0, t - val_months) : t]
    win = win[np.isfinite(win).all(axis=1)]
    if len(win) < min_val:
        return None
    return int(np.argmin(win.sum(axis=0)))


def _frame(x: np.ndarray, index: pd.Index, columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(x, index=index, columns=list(columns))


# ---------------------------------------------------------------------------- 予測


def pc_char_forecasts(
    ret: pd.DataFrame,
    C: np.ndarray,
    k: int = 5,
    left: str = "pca",
    right: str = "pls",
    n_components: int = 20,
    fracs: Sequence[float] = DEFAULT_FRACS,
    oos_start: str = "2012-12-31",
    min_train: int = 36,
    val_months: int = 24,
    gamma: float = 10.0,
    clip_z: float | None = 4.0,
    extra: pd.DataFrame | None = None,
) -> dict[str, object]:
    """論文本体のモデル（左辺 PCA / RPPCA × 右辺 PCA / PLS、単一成分と LASSO）を拡大窓で推定する。

    各月 :math:`s` で、:math:`u\\le s-1` のリターン :math:`R_{u+1}` から :math:`W_s` を推定し、PC :math:`i` の
    :math:`(H_{u,i}, z_{u+1,i})` で回転と予測を推定する。LASSO の罰則は、各月 :math:`s` の予測の経路を保存しておき、
    :math:`[s-\\text{val},s-1]` の月の 2 乗誤差（各月の推定で作った PC リターンに対する誤差）で選ぶ。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター（欠損なし）。
        C (np.ndarray): (len(ret), ファクター, 特性) の標準化済みポートフォリオ特性（行 :math:`t` = 月末 :math:`t`）。
        k (int): PC の数。
        left (str): ``pca`` / ``rppca``。
        right (str): ``pca`` / ``pls``。
        n_components (int): 右辺の成分数の上限。
        fracs (Sequence[float]): LASSO の罰則の候補（:math:`\\lambda/\\lambda_{\\max}`）。
        oos_start (str): 最初の予測の月末。
        min_train (int): 推定に必要な学習ペア数（検証用の予測もこれ以上で作る）。
        val_months (int): 逐次クロスバリデーションの月数。
        gamma (float): RPPCA の :math:`\\gamma`。
        clip_z (float | None): 標準化した特性の打ち切り。
        extra (pd.DataFrame | None): PC に含めない資産（スタイルなど）のリターン月 × 資産。各月、学習期間の
            PC リターンへの回帰係数 :math:`B` で :math:`B\\hat z` を予測にする。

    Returns:
        dict[str, object]: ``lasso`` / ``single`` / ``pc_mean`` / ``hist_mean``（月 × ファクター、``extra`` が
            あれば列に追加）、``n_selected``（月 × PC）、``frac``（月 × PC）、``pc_forecast``（月 × PC の LASSO 予測）。
    """
    months = ret.index
    R = ret.to_numpy(dtype=float)
    Y = ret.shift(-1).to_numpy(dtype=float)
    T, N = R.shape
    F = len(fracs)
    E = 0 if extra is None else extra.shape[1]
    Ye = None if extra is None else extra.shift(-1).to_numpy(dtype=float)
    path = np.full((T, k, F), np.nan)
    zact = np.full((T, k), np.nan)
    nsel_path = np.zeros((T, k, F), dtype=int)
    single = np.full((T, k), np.nan)
    zmean = np.full((T, k), np.nan)
    Ws: dict[int, np.ndarray] = {}
    Bs: dict[int, np.ndarray] = {}
    hm = np.full((T, N + E), np.nan)
    first = int(months.searchsorted(pd.Timestamp(oos_start)))
    for s in range(T):
        tr = np.arange(s)
        tr = tr[np.isfinite(Y[tr]).all(axis=1)]
        if len(tr) < min_train or not np.isfinite(C[s]).all():
            continue
        Rt = Y[tr]
        W = pc_loadings(Rt, k, left, gamma)
        Z = Rt @ W
        Ws[s] = W
        hm[s, :N] = Rt.mean(axis=0)
        if Ye is not None:
            ok = np.isfinite(Ye[tr]).all(axis=1)
            Zx = np.column_stack([np.ones(ok.sum()), Z[ok]])
            Bs[s] = np.linalg.lstsq(Zx, Ye[tr][ok], rcond=None)[0][1:].T
            hm[s, N:] = Ye[tr][ok].mean(axis=0)
        if np.isfinite(Y[s]).all():
            zact[s] = Y[s] @ W
        for i in range(k):
            H = np.einsum("unm,n->um", C[tr], W[:, i])
            h = C[s].T @ W[:, i]
            X, x = rotation_scores(H, Z[:, i], h, right, n_components, clip_z)
            path[s, i], nsel_path[s, i] = soft_threshold_path(X, Z[:, i], x, fracs)
            zmean[s, i] = Z[:, i].mean()
            if X.shape[1] > 0:
                b1 = X[:, 0] @ (Z[:, i] - Z[:, i].mean()) / len(Z)
                single[s, i] = zmean[s, i] + b1 * x[0]
            else:
                single[s, i] = zmean[s, i]
    err = (path - zact[:, :, None]) ** 2
    lasso = np.full((T, N + E), np.nan)
    sing = np.full((T, N + E), np.nan)
    pcm = np.full((T, N + E), np.nan)
    nsel = np.full((T, k), np.nan)
    frac = np.full((T, k), np.nan)
    zhat = np.full((T, k), np.nan)
    for s in range(first, T):
        if s not in Ws:
            continue
        for i in range(k):
            j = choose_by_validation(err[:, i, :], s, val_months)
            if j is None:
                break
            zhat[s, i] = path[s, i, j]
            nsel[s, i] = nsel_path[s, i, j]
            frac[s, i] = fracs[j]
        if not np.isfinite(zhat[s]).all():
            continue
        W = Ws[s]
        lasso[s, :N] = W @ zhat[s]
        sing[s, :N] = W @ single[s]
        pcm[s, :N] = W @ zmean[s]
        if E:
            B = Bs[s]
            lasso[s, N:] = B @ zhat[s]
            sing[s, N:] = B @ single[s]
            pcm[s, N:] = B @ zmean[s]
    hm[:first] = np.nan
    cols = list(ret.columns) + ([] if extra is None else list(extra.columns))
    pcs = [f"PC{i + 1}" for i in range(k)]
    return {
        "lasso": _frame(lasso, months, cols),
        "single": _frame(sing, months, cols),
        "pc_mean": _frame(pcm, months, cols),
        "hist_mean": _frame(hm, months, cols).where(
            _frame(lasso, months, cols).notna()
        ),
        "n_selected": _frame(nsel, months, pcs),
        "frac": _frame(frac, months, pcs),
        "pc_forecast": _frame(zhat, months, pcs),
    }


def pc_own_predictor_forecasts(
    ret: pd.DataFrame,
    pred: pd.DataFrame,
    k: int = 5,
    left: str = "pca",
    oos_start: str = "2012-12-31",
    min_train: int = 36,
    gamma: float = 10.0,
) -> pd.DataFrame:
    """各 PC を、そのウェイトで合成した予測変数 1 本（:math:`w_i'x_t`）で予測する（Haddad–Kozak–Santosh の B/M）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター（欠損なし）。
        pred (pd.DataFrame): 月末 × ファクターの予測変数（B/P スプレッドなど、``ret`` と同じ形）。
        k (int): PC の数。
        left (str): ``pca`` / ``rppca``。
        oos_start (str): 最初の予測の月末。
        min_train (int): 学習ペアの最小数。
        gamma (float): RPPCA の :math:`\\gamma`。

    Returns:
        pd.DataFrame: 月 × ファクターの予測。
    """
    months = ret.index
    Y = ret.shift(-1).to_numpy(dtype=float)
    P = pred.reindex(index=months, columns=ret.columns).to_numpy(dtype=float)
    T, N = Y.shape
    out = np.full((T, N), np.nan)
    for s in range(int(months.searchsorted(pd.Timestamp(oos_start))), T):
        tr = np.arange(s)
        tr = tr[np.isfinite(Y[tr]).all(axis=1) & np.isfinite(P[tr]).all(axis=1)]
        if len(tr) < min_train or not np.isfinite(P[s]).all():
            continue
        W = pc_loadings(Y[tr], k, left, gamma)
        Z = Y[tr] @ W
        X = P[tr] @ W
        x = P[s] @ W
        zh = np.empty(k)
        for i in range(k):
            b = np.polyfit(X[:, i], Z[:, i], 1)
            zh[i] = b[0] * x[i] + b[1]
        out[s] = W @ zh
    return _frame(out, months, ret.columns)


def univariate_forecasts(
    ret: pd.DataFrame,
    pred: pd.DataFrame,
    oos_start: str = "2012-12-31",
    min_train: int = 36,
) -> pd.DataFrame:
    """ファクターごとに、自身の予測変数 1 本の OLS を拡大窓で推定して予測する（発行スプレッドなど）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        pred (pd.DataFrame): 月末 × ファクターの予測変数。
        oos_start (str): 最初の予測の月末。
        min_train (int): 学習ペアの最小数。

    Returns:
        pd.DataFrame: 月 × ファクターの予測。

    Examples:
        >>> idx = pd.date_range("2000-01-31", periods=50, freq="M")
        >>> x = pd.DataFrame({"a": np.arange(50.0)}, index=idx)
        >>> r = (2 * x.shift(1) + 1).fillna(1.0)
        >>> round(univariate_forecasts(r, x, "2003-12-31", 10).loc["2003-12-31", "a"], 6)
        95.0
    """
    months = ret.index
    Y = ret.shift(-1).to_numpy(dtype=float)
    P = pred.reindex(index=months, columns=ret.columns).to_numpy(dtype=float)
    T, N = Y.shape
    out = np.full((T, N), np.nan)
    for s in range(int(months.searchsorted(pd.Timestamp(oos_start))), T):
        for n in range(N):
            y, x = Y[:s, n], P[:s, n]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < min_train or not np.isfinite(P[s, n]) or x[ok].std() == 0:
                continue
            b = np.polyfit(x[ok], y[ok], 1)
            out[s, n] = b[0] * P[s, n] + b[1]
    return _frame(out, months, ret.columns)


def momentum_forecasts(ret: pd.DataFrame, window: int) -> pd.DataFrame:
    """ファクターモメンタムの予測: 直近 ``window`` か月の平均リターン（行 :math:`t` は月 :math:`t` までの実現）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        window (int): 月数（1 なら前月のリターン）。

    Returns:
        pd.DataFrame: 月 × ファクターの予測。

    Examples:
        >>> r = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        >>> momentum_forecasts(r, 2)["a"].tolist()
        [nan, 1.5, 2.5]
    """
    return ret.rolling(window, min_periods=window).mean()


def _asset_lasso_one(
    y_next: np.ndarray,
    X_all: np.ndarray,
    first: int,
    fracs: Sequence[float],
    min_train: int,
    val_months: int,
    clip_z: float,
) -> np.ndarray:
    warnings.simplefilter("ignore")
    T = len(y_next)
    F = len(fracs)
    path = np.full((T, F), np.nan)
    for s in range(T):
        tr = np.arange(s)
        tr = tr[np.isfinite(y_next[tr])]
        if len(tr) < min_train or not np.isfinite(X_all[s]).all():
            continue
        X = X_all[tr]
        mu, sd = X.mean(axis=0), X.std(axis=0)
        use = sd > 1e-12
        Xs = np.clip((X[:, use] - mu[use]) / sd[use], -clip_z, clip_z)
        xs = np.clip((X_all[s, use] - mu[use]) / sd[use], -clip_z, clip_z)
        mc = Xs.mean(axis=0)
        Xs, xs = Xs - mc, xs - mc
        y = y_next[tr]
        yc = y - y.mean()
        amax = np.abs(Xs.T @ yc).max() / len(y)
        alphas = np.asarray(fracs) * amax
        _, coefs, _ = lasso_path(Xs, yc, alphas=alphas, max_iter=2000, tol=1e-4)
        path[s] = y.mean() + xs @ coefs
    err = (path - y_next[:, None]) ** 2
    out = np.full(T, np.nan)
    for s in range(first, T):
        if not np.isfinite(path[s]).any():
            continue
        j = choose_by_validation(err, s, val_months)
        if j is not None:
            out[s] = path[s, j]
    return out


def asset_lasso_forecasts(
    ret: pd.DataFrame,
    C: np.ndarray,
    fracs: Sequence[float] = ASSET_FRACS,
    oos_start: str = "2012-12-31",
    min_train: int = 36,
    val_months: int = 24,
    clip_z: float = 4.0,
    n_jobs: int = 4,
) -> pd.DataFrame:
    """ファクターごとに、自身のポートフォリオ特性すべて（:math:`C_{t,n,\\cdot}`）の LASSO で予測する（論文 5 章）。

    罰則は :func:`pc_char_forecasts` と同じ逐次クロスバリデーションで選ぶ。特性の数が学習月数より多いので、
    OLS に近い小さい罰則は候補に入れない（:data:`ASSET_FRACS`）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        C (np.ndarray): (len(ret), ファクター, 特性)。
        fracs (Sequence[float]): 罰則の候補。
        oos_start (str): 最初の予測の月末。
        min_train (int): 学習ペアの最小数。
        val_months (int): 検証の月数。
        clip_z (float): 標準化した特性の打ち切り。
        n_jobs (int): 並列数。

    Returns:
        pd.DataFrame: 月 × ファクターの予測。
    """
    months = ret.index
    Y = ret.shift(-1).to_numpy(dtype=float)
    first = int(months.searchsorted(pd.Timestamp(oos_start)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cols = Parallel(n_jobs=n_jobs)(
            delayed(_asset_lasso_one)(
                Y[:, n], C[:, n, :], first, fracs, min_train, val_months, clip_z
            )
            for n in range(Y.shape[1])
        )
    return _frame(np.column_stack(cols), months, ret.columns)


# ---------------------------------------------------------------------------- 評価


def _actual(ret: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    return ret.shift(-1).reindex(index=forecast.index, columns=forecast.columns)


def dm_stat(
    ret: pd.DataFrame,
    forecast: pd.DataFrame,
    bench: pd.DataFrame,
    lags: int = 3,
) -> float:
    """修正 Diebold–Mariano（Gu–Kelly–Xiu）: 各月の 2 乗誤差の差（基準 − モデル）をファクター間で平均し、NW t 値を取る。

    正ならモデルの誤差が小さい。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecast (pd.DataFrame): 月 × ファクターのモデルの予測。
        bench (pd.DataFrame): 同じ形の基準の予測。
        lags (int): NW のラグ数。

    Returns:
        float: t 値。
    """
    a = _actual(ret, forecast)
    b = bench.reindex(index=forecast.index, columns=forecast.columns)
    ok = a.notna() & forecast.notna() & b.notna()
    d = ((a - b) ** 2 - (a - forecast) ** 2).where(ok).mean(axis=1).dropna()
    return ft.nw_tstat(d.to_numpy(), lags)


def cs_corr(
    ret: pd.DataFrame, forecast: pd.DataFrame, method: str = "pearson"
) -> pd.Series:
    """各月の予測と翌月の実現のファクター間の相関（論文 Table 3）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecast (pd.DataFrame): 月 × ファクターの予測。
        method (str): ``pearson`` / ``spearman``。

    Returns:
        pd.Series: 月 × 相関。

    Examples:
        >>> r = pd.DataFrame([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        >>> f = pd.DataFrame([[3.0, 2.0, 1.0], [np.nan] * 3])
        >>> cs_corr(r, f).tolist()
        [-1.0]
    """
    a = _actual(ret, forecast)
    ok = a.notna() & forecast.notna()
    f, a = forecast.where(ok), a.where(ok)
    if method == "spearman":
        f, a = f.rank(axis=1), a.rank(axis=1)
    fc = f.sub(f.mean(axis=1), axis=0)
    ac = a.sub(a.mean(axis=1), axis=0)
    num = (fc * ac).sum(axis=1)
    den = np.sqrt((fc**2).sum(axis=1) * (ac**2).sum(axis=1))
    return (num / den).where(ok.sum(axis=1) >= 3).dropna()


def forecast_summary(
    ret: pd.DataFrame,
    forecasts: Mapping[str, pd.DataFrame],
    bench: pd.DataFrame,
    dm_against: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """予測の精度の表（Total OOS :math:`R^2`、ファクター別の中央値、DM、相関、符号的中率）。

    全モデルで予測がそろう（月, ファクター）だけで比べる。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecasts (Mapping[str, pd.DataFrame]): モデル名 → 予測。
        bench (pd.DataFrame): 過去平均。
        dm_against (Mapping[str, pd.DataFrame] | None): DM の比較相手（名前 → 予測）。列 ``dm_{名前}`` を足す。

    Returns:
        pd.DataFrame: モデル × ``r2_total``（%）, ``r2_median``（%）, ``cw_t``, ``corr``（%）, ``corr_t``,
            ``rank_corr``（%）, ``hit``（%）、``dm_*``。
    """
    a = _actual(ret, bench)
    common = a.notna() & bench.notna()
    for f in forecasts.values():
        common &= f.reindex(index=a.index, columns=a.columns).notna()
    rows = {}
    for name, f in forecasts.items():
        f = f.reindex(index=a.index, columns=a.columns).where(common)
        bm = bench.where(common)
        av = a.where(common)
        x, y, z = (v.stack().to_numpy() for v in (av, f, bm))
        per = ft.timing_table(ret, f, bm)
        c = cs_corr(ret, f)
        rc = cs_corr(ret, f, "spearman")
        row = {
            "r2_total": 100 * ft.oos_r2(x, y, z),
            "r2_median": 100 * per["r2_oos"].median(),
            "cw_t": ft.clark_west_t(x, y, z),
            "corr": 100 * c.mean(),
            "corr_t": ft.nw_tstat(c.to_numpy()),
            "rank_corr": 100 * rc.mean(),
            "hit": 100 * float(np.mean(np.sign(x) == np.sign(y))),
        }
        for k, g in (dm_against or {}).items():
            row[f"dm_{k}"] = dm_stat(ret, f, g.where(common))
        rows[name] = row
    return pd.DataFrame(rows).T


def factor_strategies(
    ret: pd.DataFrame,
    forecast: pd.DataFrame,
    share: float = 0.1,
    cap: float = 2.0,
    min_vol_obs: int = 24,
) -> dict[str, pd.Series]:
    """予測でファクターを売買する 3 戦略（論文 5 節）の月次リターン（リターン月のラベル）と回転率。

    - ``LSS``: 予測の上位 ``share`` を等ウェイトで買い、下位を売る。
    - ``TSFM``: :math:`s=\\mathrm{clip}(\\hat R/\\sigma,\\pm\\text{cap})`。正の側と負の側をそれぞれスコア合計で正規化
      （論文の式 (10)）。:math:`\\sigma` は月 :math:`t` までの拡大窓の標準偏差。
    - ``CSFM``: 予測からその月のファクター間の中央値を引いてから TSFM と同じ。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecast (pd.DataFrame): 月 × ファクターの予測。
        share (float): LSS の上位・下位の割合。
        cap (float): スコアの上限。
        min_vol_obs (int): :math:`\\sigma` に必要な月数。

    Returns:
        dict[str, pd.Series]: ``LSS`` / ``TSFM`` / ``CSFM``（リターン）と ``turnover_*``（片道、各脚の合計 1 に対する月次）。
    """
    a = _actual(ret, forecast)
    f = forecast.where(a.notna())
    sig = ret.expanding(min_periods=min_vol_obs).std().reindex(index=f.index)
    n = f.notna().sum(axis=1)
    p = f.rank(axis=1).sub(0.5).div(n, axis=0)
    top = (p >= 1 - share).astype(float).where(f.notna())
    bot = (p < share).astype(float).where(f.notna())
    w_lss = top.div(top.sum(axis=1), axis=0) - bot.div(bot.sum(axis=1), axis=0)

    def signed(score: pd.DataFrame) -> pd.DataFrame:
        s = score.div(sig).clip(-cap, cap)
        pos, neg = s.clip(lower=0), (-s).clip(lower=0)
        w = pos.div(pos.sum(axis=1), axis=0).fillna(0) - neg.div(
            neg.sum(axis=1), axis=0
        ).fillna(0)
        return w.where(s.notna())

    ws = {
        "LSS": w_lss,
        "TSFM": signed(f),
        "CSFM": signed(f.sub(f.median(axis=1), axis=0)),
    }
    out: dict[str, pd.Series] = {}
    for k, w in ws.items():
        w = w.where(f.notna())
        r = (w * a).sum(axis=1, min_count=1).where(n > 0)
        r.index = r.index + pd.offsets.MonthEnd(1)
        out[k] = r.dropna()
        to = (w.fillna(0).diff().abs().sum(axis=1) / 4).where(n > 0).iloc[1:]
        out[f"turnover_{k}"] = to.dropna()
    return out


def strategy_table(
    ret: pd.DataFrame, forecasts: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """:func:`factor_strategies` の成績の表（年率平均 %、SR、NW t、最大 DD %、片道回転率 年）。

    Args:
        ret (pd.DataFrame): リターン月 × ファクター。
        forecasts (Mapping[str, pd.DataFrame]): モデル名 → 予測。

    Returns:
        pd.DataFrame: (モデル, 戦略) × 指標。
    """
    rows = {}
    for name, f in forecasts.items():
        st = factor_strategies(ret, f)
        for k in ("LSS", "TSFM", "CSFM"):
            p = ft.perf(st[k])
            rows[(name, k)] = {
                "ann": 100 * p["ann"],
                "sr": p["sr"],
                "t": p["t"],
                "maxdd": 100 * p["maxdd"],
                "turnover": 12 * st[f"turnover_{k}"].mean(),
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
    p.add_argument("--input-root", type=Path, default=ft.DEFAULT_INPUT_ROOT)
    p.add_argument("--out-dir", type=Path, default=ft.DEFAULT_OUT_DIR)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """ポートフォリオ特性を作る。

    Args:
        argv (Sequence[str] | None): 引数。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.simplefilter("ignore", RuntimeWarning)
    a = parse_args(argv)
    build(a.input_root, a.out_dir)


if __name__ == "__main__":
    main()
