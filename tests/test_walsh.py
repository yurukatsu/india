"""alphaeval.walsh のテスト（論文 表 3 の再現と総当たり計算との一致）。"""

import numpy as np
import pytest

from alphaeval.walsh import (
    and_rule,
    exact_turnover,
    latent_from_literal,
    literal_persistence_gaussian,
    or_rule,
    threshold_rule,
    walsh_coefficients,
    walsh_profile,
)

# 論文 表 3（p = 1/2, ρ = 0.9）: k → (交互作用シェア, τ̄, AND カバレッジ, AND τ, OR カバレッジ, OR τ)
TABLE3_AND_OR = {
    1: (0.000, 0.100, 0.500, 0.050, 0.500, 0.050),
    2: (0.333, 0.130, 0.250, 0.098, 0.750, 0.033),
    3: (0.571, 0.163, 0.125, 0.143, 0.875, 0.020),
    4: (0.733, 0.198, 0.063, 0.185, 0.938, 0.012),
    5: (0.839, 0.234, 0.031, 0.226, 0.969, 0.007),
}
# 多数決: k → (交互作用シェア, τ̄, τ)
TABLE3_MAJORITY = {
    1: (0.000, 0.100, 0.050),
    3: (0.250, 0.143, 0.071),
    5: (0.297, 0.170, 0.085),
}


@pytest.mark.parametrize("k", sorted(TABLE3_AND_OR))
def test_table3_and_or(k: int) -> None:
    share, tau_bar, cov_and, tau_and, cov_or, tau_or = TABLE3_AND_OR[k]
    pa = walsh_profile(and_rule, k, 0.5, 0.9)
    po = walsh_profile(or_rule, k, 0.5, 0.9)
    assert pa.interaction_share == pytest.approx(share, abs=5.01e-4)
    assert po.interaction_share == pytest.approx(share, abs=5.01e-4)
    assert pa.tau_bar == pytest.approx(tau_bar, abs=5.01e-4)
    assert pa.coverage == pytest.approx(cov_and, abs=5.01e-4)
    assert pa.turnover == pytest.approx(tau_and, abs=5.01e-4)
    assert po.coverage == pytest.approx(cov_or, abs=5.01e-4)
    assert po.turnover == pytest.approx(tau_or, abs=5.01e-4)


@pytest.mark.parametrize("k", sorted(TABLE3_MAJORITY))
def test_table3_majority(k: int) -> None:
    share, tau_bar, tau = TABLE3_MAJORITY[k]
    prof = walsh_profile(threshold_rule((k + 1) // 2), k, 0.5, 0.9)
    assert prof.interaction_share == pytest.approx(share, abs=5.01e-4)
    assert prof.tau_bar == pytest.approx(tau_bar, abs=5.01e-4)
    assert prof.turnover == pytest.approx(tau, abs=5.01e-4)


@pytest.mark.parametrize(
    ("rule", "n", "p", "rho"),
    [
        (and_rule, 3, [0.2, 0.5, 0.7], [0.9, 0.6, 0.8]),
        (or_rule, 4, 0.3, 0.85),
        (threshold_rule(2, below=True), 5, 0.2, 0.9),
        (threshold_rule(3), 5, [0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.6, 0.7, 0.8, 0.95]),
    ],
)
def test_formula_matches_exact_markov(rule, n, p, rho) -> None:
    # 命題 2 / 系 2: 予測式は独立マルコフ連鎖の総当たり計算と一致する
    prof = walsh_profile(rule, n, p, rho)
    assert prof.turnover == pytest.approx(exact_turnover(rule, n, p, rho), rel=1e-10)


def test_and_closed_form() -> None:
    # 命題 3: τ(AND) = 1 − Π a_j、a_j = p_j + ρ_j(1 − p_j)
    p, rho = np.array([0.2, 0.5, 0.7]), np.array([0.9, 0.6, 0.8])
    a = p + rho * (1 - p)
    assert walsh_profile(and_rule, 3, p, rho).turnover == pytest.approx(1 - a.prod())


def test_parseval() -> None:
    prof = walsh_profile(threshold_rule(2), 5, 0.2, 0.9)
    beta = prof.coverage
    assert prof.variance == pytest.approx(beta * (1 - beta))
    assert prof.weights.sum() == pytest.approx(1.0)


def test_degree_one_truncation_keeps_mean_and_linear_part() -> None:
    c = walsh_coefficients(and_rule, 2)
    assert c.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_gaussian_literal_inverse() -> None:
    for q in (0.5, 0.8, 0.9):
        for r in (0.5, 0.9, 0.97):
            assert latent_from_literal(
                literal_persistence_gaussian(r, q), q
            ) == pytest.approx(r, abs=1e-6)
