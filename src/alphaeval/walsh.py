r"""ブール型の銘柄選択ルールの Walsh（フーリエ）分解と回転率の予測。

Wang, Rachev and Fabozzi (2026), "The Logic of Factor Portfolios: Boolean Rules, Interactions, and
Trading Costs" (arXiv:2611.09834) の枠組みを実装する。

**設定**: シグナル :math:`j` の横断面順位 :math:`u_j \in (0, 1]` に対するリテラル
:math:`x_j = 1\{u_j > q_j\}`（:math:`p_j = \Pr[x_j = 1]`）の関数 :math:`f(x)` を「ルール」と呼ぶ。
上位分位の保有、AND / OR、「:math:`k` 個中 :math:`c` 個以上」のスクリーンはすべてこの形。

**分解**: :math:`p` 偏り基底 :math:`\phi_j = (x_j - p_j)/\sqrt{p_j(1-p_j)}`、
:math:`\phi_S = \prod_{j \in S}\phi_j` で :math:`f = \sum_S \hat f(S)\phi_S`。
:math:`p_j = 1/2` なら :math:`\phi_j = 2x_j - 1`（Walsh 関数）に一致する。

- 交互作用プロファイル :math:`w_S = \hat f(S)^2 / \sum_{T \ne \emptyset}\hat f(T)^2`
- 交互作用シェア :math:`\sum_{|S| \ge 2} w_S`

**回転率**: 各リテラルが銘柄ごとに独立な 2 状態マルコフ連鎖（月次自己相関 :math:`\rho_j`）なら
:math:`\rho_S = \prod_{j \in S}\rho_j` で、

.. math::

    E[(f_{t+1} - f_t)^2] = 2\sum_{S \ne \emptyset}(1 - \rho_S)\hat f(S)^2, \qquad
    \tau(f) = (1-\beta)\sum_{S \ne \emptyset} w_S (1 - \rho_S)

（:math:`\beta = \Pr[f = 1]` はカバレッジ、:math:`\tau` は片道 = 保有銘柄のうち翌月に外れる割合）。

部分集合 :math:`S` は整数のビットマスク（ビット :math:`j` が立つ = :math:`j \in S`）で表す。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

Rule = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# ルールの構成
# ---------------------------------------------------------------------------
def hypercube(n: int) -> np.ndarray:
    """:math:`\\{0,1\\}^n` の全点を返す（行 = 点、列 = リテラル。行番号のビット j が列 j）。

    Args:
        n (int): リテラル数。

    Returns:
        np.ndarray: 形状 ``(2**n, n)`` の 0/1 整数配列。

    Examples:
        >>> hypercube(2).tolist()
        [[0, 0], [1, 0], [0, 1], [1, 1]]
    """
    idx = np.arange(2**n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(int)


def and_rule(x: np.ndarray) -> np.ndarray:
    """全リテラルが 1 なら 1（積集合）。

    Args:
        x (np.ndarray): 形状 ``(m, n)`` の 0/1 配列。

    Returns:
        np.ndarray: 形状 ``(m,)`` の 0/1 配列。

    Examples:
        >>> and_rule(hypercube(2)).tolist()
        [0, 0, 0, 1]
    """
    return x.min(axis=1)


def or_rule(x: np.ndarray) -> np.ndarray:
    """いずれかのリテラルが 1 なら 1（和集合）。

    Args:
        x (np.ndarray): 形状 ``(m, n)`` の 0/1 配列。

    Returns:
        np.ndarray: 形状 ``(m,)`` の 0/1 配列。

    Examples:
        >>> or_rule(hypercube(2)).tolist()
        [0, 1, 1, 1]
    """
    return x.max(axis=1)


def threshold_rule(c: int, below: bool = False) -> Rule:
    """「:math:`\\sum_j x_j \\ge c`」のルールを返す（``below=True`` なら :math:`\\sum_j x_j < c`）。

    除外スクリーン（悪い条件 :math:`x_j` に :math:`c` 個以上該当したら除外）の **残存** 集合は
    ``threshold_rule(c, below=True)``。

    Args:
        c (int): 閾値（該当数）。
        below (bool): ``True`` なら否定（:math:`c` 未満で 1）。

    Returns:
        Rule: 0/1 配列 ``(m, n)`` → 0/1 配列 ``(m,)`` の関数。

    Examples:
        >>> threshold_rule(2)(hypercube(2)).tolist()
        [0, 0, 0, 1]
        >>> threshold_rule(1, below=True)(hypercube(2)).tolist()
        [1, 0, 0, 0]
    """

    def rule(x: np.ndarray) -> np.ndarray:
        hit = x.sum(axis=1) >= c
        return (~hit if below else hit).astype(int)

    return rule


# ---------------------------------------------------------------------------
# 分解
# ---------------------------------------------------------------------------
def _as_vector(value: float | Sequence[float], n: int) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()
    return arr


def walsh_coefficients(
    rule: Rule | np.ndarray, n: int, p: float | Sequence[float] = 0.5
) -> np.ndarray:
    """:math:`p` 偏り基底でのフーリエ係数 :math:`\\hat f(S) = E_p[f(x)\\phi_S(x)]` を返す。

    Args:
        rule (Rule | np.ndarray): ルール関数、または :func:`hypercube` の行順に並べた値（長さ ``2**n``）。
        n (int): リテラル数。
        p (float | Sequence[float]): 各リテラルの :math:`\\Pr[x_j = 1]`。

    Returns:
        np.ndarray: 長さ ``2**n``。要素 ``S``（ビットマスク）が :math:`\\hat f(S)`。``[0]`` は平均。

    Examples:
        >>> c = walsh_coefficients(and_rule, 2)  # x1 AND x2 = (1 + χ1 + χ2 + χ12)/4
        >>> c.round(3).tolist()
        [0.25, 0.25, 0.25, 0.25]
    """
    x = hypercube(n)
    f = np.asarray(rule(x) if callable(rule) else rule, dtype=float)
    pv = _as_vector(p, n)
    prob = np.prod(np.where(x == 1, pv, 1 - pv), axis=1)
    phi = (x - pv) / np.sqrt(pv * (1 - pv))
    coefs = np.empty(2**n)
    for s in range(2**n):
        cols = [j for j in range(n) if (s >> j) & 1]
        basis = np.prod(phi[:, cols], axis=1) if cols else np.ones(len(x))
        coefs[s] = float(np.sum(prob * f * basis))
    return coefs


def subset_order(n: int) -> np.ndarray:
    """各部分集合（ビットマスク）の位数 :math:`|S|` を返す。

    Args:
        n (int): リテラル数。

    Returns:
        np.ndarray: 長さ ``2**n`` の整数配列。

    Examples:
        >>> subset_order(2).tolist()
        [0, 1, 1, 2]
    """
    return hypercube(n).sum(axis=1)


def subset_persistence(n: int, rho: float | Sequence[float]) -> np.ndarray:
    """:math:`\\rho_S = \\prod_{j \\in S}\\rho_j`（:math:`\\rho_\\emptyset = 1`）を返す。

    Args:
        n (int): リテラル数。
        rho (float | Sequence[float]): 各リテラルの月次自己相関。

    Returns:
        np.ndarray: 長さ ``2**n``。

    Examples:
        >>> subset_persistence(2, 0.9).round(2).tolist()
        [1.0, 0.9, 0.9, 0.81]
    """
    rv = _as_vector(rho, n)
    x = hypercube(n)
    return np.prod(np.where(x == 1, rv, 1.0), axis=1)


@dataclass
class WalshProfile:
    """ルールの分解と回転率・コストの予測。

    Attributes:
        coefs (np.ndarray): フーリエ係数 :math:`\\hat f(S)`（ビットマスク順）。
        weights (np.ndarray): 交互作用プロファイル :math:`w_S`（``[0] = 0``）。
        order (np.ndarray): 各 :math:`S` の位数。
        rho_s (np.ndarray): :math:`\\rho_S`。
        coverage (float): :math:`\\beta = E[f]`（0/1 ルールのとき組入割合）。
        variance (float): :math:`\\mathrm{Var}(f) = \\sum_{S \\ne \\emptyset}\\hat f(S)^2`。
    """

    coefs: np.ndarray
    weights: np.ndarray
    order: np.ndarray
    rho_s: np.ndarray
    coverage: float
    variance: float

    def order_shares(self) -> pd.Series:
        """位数別の分散シェア :math:`\\sum_{|S| = d} w_S` を返す。

        Returns:
            pd.Series: 位数 → シェア。
        """
        s = pd.Series(self.weights).groupby(self.order).sum()
        return s.drop(index=0, errors="ignore")

    @property
    def interaction_share(self) -> float:
        """交互作用シェア :math:`\\sum_{|S| \\ge 2} w_S`。"""
        return float(self.weights[self.order >= 2].sum())

    @property
    def tau_bar(self) -> float:
        """:math:`\\bar\\tau = \\sum_{S \\ne \\emptyset} w_S (1 - \\rho_S)`。"""
        return float(np.sum(self.weights * (1 - self.rho_s)))

    @property
    def turnover(self) -> float:
        """片道月次回転率 :math:`\\tau = (1 - \\beta)\\bar\\tau`（0/1 ルール）。"""
        return (1 - self.coverage) * self.tau_bar

    def quadratic_cost(self, max_order: int | None = None) -> float:
        """:math:`E[(f_{t+1} - f_t)^2] = 2\\sum (1 - \\rho_S)\\hat f(S)^2`。

        Args:
            max_order (int | None): 指定時は :math:`|S| \\le` ``max_order`` に打ち切った :math:`f^{\\le d}` のコスト。

        Returns:
            float: 二次（インパクト）コストの比例量。
        """
        keep = self.order >= 1
        if max_order is not None:
            keep &= self.order <= max_order
        return float(2 * np.sum(((1 - self.rho_s) * self.coefs**2)[keep]))

    def persistence(self, max_order: int | None = None) -> float:
        """月次自己相関 :math:`\\mathrm{corr}(f_t, f_{t+1}) = \\sum w_S \\rho_S`（打ち切り版も可）。

        Args:
            max_order (int | None): 打ち切り位数。

        Returns:
            float: 自己相関。
        """
        keep = self.order >= 1
        if max_order is not None:
            keep &= self.order <= max_order
        c2 = self.coefs[keep] ** 2
        return float(np.sum(c2 * self.rho_s[keep]) / np.sum(c2))


def walsh_profile(
    rule: Rule | np.ndarray,
    n: int,
    p: float | Sequence[float] = 0.5,
    rho: float | Sequence[float] = 1.0,
) -> WalshProfile:
    """ルールの Walsh 分解と、リテラル持続性 :math:`\\rho_j` の下での回転率予測をまとめて返す。

    Args:
        rule (Rule | np.ndarray): ルール。
        n (int): リテラル数。
        p (float | Sequence[float]): :math:`\\Pr[x_j = 1]`。
        rho (float | Sequence[float]): リテラルの月次自己相関 :math:`\\rho_j`。

    Returns:
        WalshProfile: 分解結果。

    Examples:
        >>> prof = walsh_profile(and_rule, 2, p=0.5, rho=0.9)  # 論文 表 3, k = 2
        >>> round(prof.interaction_share, 3), round(prof.tau_bar, 3), round(prof.turnover, 4)
        (0.333, 0.13, 0.0975)
    """
    coefs = walsh_coefficients(rule, n, p)
    order = subset_order(n)
    var = float(np.sum(coefs[1:] ** 2))
    weights = np.zeros_like(coefs)
    if var > 0:
        weights[1:] = coefs[1:] ** 2 / var
    return WalshProfile(
        coefs=coefs,
        weights=weights,
        order=order,
        rho_s=subset_persistence(n, rho),
        coverage=float(coefs[0]),
        variance=var,
    )


def exact_turnover(
    rule: Rule, n: int, p: float | Sequence[float], rho: float | Sequence[float]
) -> float:
    """独立な 2 状態マルコフ連鎖のリテラルで、:math:`\\Pr[f_{t+1} = 0 \\mid f_t = 1]` を総当たりで計算する。

    :func:`walsh_profile` の ``turnover`` を検証するためのもの。

    Args:
        rule (Rule): 0/1 ルール。
        n (int): リテラル数。
        p (float | Sequence[float]): :math:`\\Pr[x_j = 1]`。
        rho (float | Sequence[float]): 月次自己相関。

    Returns:
        float: 片道回転率。

    Examples:
        >>> round(exact_turnover(and_rule, 2, 0.5, 0.9), 4)  # 1 − a²、a = p + ρ(1 − p) = 0.95
        0.0975
    """
    pv, rv = _as_vector(p, n), _as_vector(rho, n)
    x = hypercube(n)
    f = rule(x)
    # 1 → 1 の確率 a、0 → 1 の確率 b
    a = pv + rv * (1 - pv)
    b = (1 - rv) * pv
    prob0 = np.prod(np.where(x == 1, pv, 1 - pv), axis=1)
    p1 = np.where(x == 1, a, b)  # 現在の状態から翌月 1 になる確率（行 = 現在の点）
    trans = np.prod(
        np.where(x[None, :, :] == 1, p1[:, None, :], 1 - p1[:, None, :]), axis=2
    )
    joint = prob0[:, None] * trans
    beta = float(np.sum(prob0 * f))
    return float(np.sum(joint[f == 1][:, f == 0]) / beta)


# ---------------------------------------------------------------------------
# 潜在正規モデル（順位と閾値リテラルの持続性の対応）
# ---------------------------------------------------------------------------
def literal_persistence_gaussian(r: float, q: float = 0.5) -> float:
    """潜在スコアが相関 :math:`r` の 2 変量正規のとき、:math:`1\\{\\Phi(Z) > q\\}` の月次自己相関を返す。

    :math:`q = 1/2` では :math:`(2/\\pi)\\arcsin r`（Sheppard）。一般の :math:`q` は 2 変量正規の CDF で計算する。

    Args:
        r (float): 潜在スコアの月次相関。
        q (float): 閾値（上位 20% なら 0.8）。

    Returns:
        float: リテラルの自己相関。

    Examples:
        >>> round(literal_persistence_gaussian(0.95, 0.5), 3)
        0.798
    """
    z = stats.norm.ppf(q)
    p = 1 - q
    both = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([-z, -z])
    return float((both - p**2) / (p * (1 - p)))


def rank_persistence_gaussian(r: float) -> float:
    """潜在スコアが相関 :math:`r` の 2 変量正規のとき、順位 :math:`\\Phi(Z)` の自己相関 :math:`(6/\\pi)\\arcsin(r/2)`。

    Args:
        r (float): 潜在スコアの月次相関。

    Returns:
        float: 順位の自己相関（Spearman）。

    Examples:
        >>> round(rank_persistence_gaussian(0.95), 3)
        0.945
    """
    return float(6 / np.pi * np.arcsin(r / 2))


def latent_from_literal(rho_literal: float, q: float = 0.5) -> float:
    """:func:`literal_persistence_gaussian` の逆関数（リテラル自己相関 → 潜在相関 :math:`r`）。

    Args:
        rho_literal (float): リテラルの自己相関。
        q (float): 閾値。

    Returns:
        float: 潜在相関 :math:`r`。

    Examples:
        >>> round(latent_from_literal(literal_persistence_gaussian(0.9, 0.8), 0.8), 4)
        0.9
    """
    return float(
        optimize.brentq(
            lambda r: literal_persistence_gaussian(r, q) - rho_literal, -0.999, 0.9999
        )
    )


def latent_from_rank(rho_rank: float) -> float:
    """:func:`rank_persistence_gaussian` の逆関数（順位自己相関 → 潜在相関 :math:`r`）。

    Args:
        rho_rank (float): 順位の自己相関。

    Returns:
        float: 潜在相関 :math:`r`。

    Examples:
        >>> round(latent_from_rank(rank_persistence_gaussian(0.8)), 4)
        0.8
    """
    return float(2 * np.sin(np.pi * rho_rank / 6))


# ---------------------------------------------------------------------------
# パネルからの実測
# ---------------------------------------------------------------------------
def rank_panel(score: pd.DataFrame) -> pd.DataFrame:
    """各日付の横断面順位 :math:`u \\in (0, 1]`（値 / 銘柄数）を返す。

    Args:
        score (pd.DataFrame): 日付 × 銘柄のスコア（ユニバース外は NaN）。

    Returns:
        pd.DataFrame: 同形の順位。

    Examples:
        >>> s = pd.DataFrame({"A": [1.0], "B": [3.0], "C": [2.0], "D": [np.nan]})
        >>> rank_panel(s).iloc[0].tolist()[:3]
        [0.3333333333333333, 1.0, 0.6666666666666666]
    """
    return score.rank(axis=1, method="average").div(score.notna().sum(axis=1), axis=0)


def lag_correlation(panel: pd.DataFrame) -> pd.Series:
    """各月 :math:`t` について、:math:`t` と :math:`t+1` の両方に値がある銘柄での横断面相関を返す。

    0/1 リテラルなら論文の :math:`\\rho_j`、順位なら順位の持続性になる。

    Args:
        panel (pd.DataFrame): 日付 × 銘柄の値。

    Returns:
        pd.Series: 日付 :math:`t+1` を添字とする相関。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> v = pd.DataFrame({"A": [1, 1], "B": [0, 0], "C": [1, 0], "D": [0, 1]}, index=idx, dtype=float)
        >>> lag_correlation(v).tolist()
        [0.0]
    """
    a = panel.iloc[:-1].to_numpy(dtype=float)
    b = panel.iloc[1:].to_numpy(dtype=float)
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        m = np.isfinite(a[i]) & np.isfinite(b[i])
        if m.sum() > 2 and a[i][m].std() > 0 and b[i][m].std() > 0:
            out[i] = np.corrcoef(a[i][m], b[i][m])[0, 1]
    return pd.Series(out, index=panel.index[1:])


def membership_turnover(member: pd.DataFrame, count_exits: bool = True) -> pd.Series:
    """0/1 の組入パネルの片道回転率 :math:`\\Pr[f_{t+1} = 0 \\mid f_t = 1]`（等ウェイト、ドリフト無視）を返す。

    Args:
        member (pd.DataFrame): 日付 × 銘柄の 0/1（ユニバース外・判定不能は NaN）。
        count_exits (bool): ``True`` なら :math:`t+1` に NaN になった（ユニバースから消えた）保有銘柄を
            「外れた」に数える。``False`` なら両月に値がある銘柄だけで数える（論文の理論値と比べるとき）。

    Returns:
        pd.Series: 日付 :math:`t+1` を添字とする回転率。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> m = pd.DataFrame({"A": [1, 1], "B": [1, 0], "C": [0, 1], "D": [1, np.nan]}, index=idx)
        >>> round(membership_turnover(m).iloc[0], 4), membership_turnover(m, count_exits=False).iloc[0]
        (0.6667, 0.5)
    """
    a = member.iloc[:-1].fillna(0).to_numpy() == 1
    b = member.iloc[1:].fillna(0).to_numpy() == 1
    if not count_exits:
        a &= member.iloc[1:].notna().to_numpy()
    held = a.sum(axis=1)
    out = np.where(held > 0, (a & ~b).sum(axis=1) / np.maximum(held, 1), np.nan)
    return pd.Series(out, index=member.index[1:])
