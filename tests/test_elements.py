"""Tests for bladedyn.elements."""

import numpy as np
import pytest

from bladedyn.elements import (
    beam_mass,
    beam_stiffness,
    shape_functions,
    shape_functions_dx,
    shape_functions_dx2,
)


@pytest.mark.parametrize("le", [0.05, 0.3])
def test_shape_functions_nodal_values(le: float) -> None:
    r_nodes = np.array([-1.0, 1.0])
    N = shape_functions(r=r_nodes, le=le)
    Ndx = shape_functions_dx(r=r_nodes, le=le)
    stacked = np.stack([N[0], Ndx[0], N[1], Ndx[1]])
    np.testing.assert_allclose(stacked, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("le", [0.05, 0.3])
def test_first_derivative_finite_differences(le: float) -> None:
    r = np.array([-0.7, 0.1, 0.6])
    x = (r + 1) * le / 2
    h = 1e-6 * le
    r_plus = 2 * (x + h) / le - 1
    r_minus = 2 * (x - h) / le - 1
    dN_fd = (shape_functions(r=r_plus, le=le) - shape_functions(r=r_minus, le=le)) / (
        2 * h
    )
    dN = shape_functions_dx(r=r, le=le)
    np.testing.assert_allclose(dN_fd, dN, rtol=1e-6, atol=1e-6 * np.abs(dN).max())


@pytest.mark.parametrize("le", [0.05, 0.3])
def test_second_derivative_finite_differences(le: float) -> None:
    r = np.array([-0.7, 0.1, 0.6])
    x = (r + 1) * le / 2
    h = 1e-6 * le
    r_plus = 2 * (x + h) / le - 1
    r_minus = 2 * (x - h) / le - 1
    dN2_fd = (
        shape_functions_dx(r=r_plus, le=le) - shape_functions_dx(r=r_minus, le=le)
    ) / (2 * h)
    dN2 = shape_functions_dx2(r=r, le=le)
    np.testing.assert_allclose(dN2_fd, dN2, rtol=1e-6, atol=1e-6 * np.abs(dN2).max())


STIFFNESS_CASES = [
    (729.6, 0.05),  # project blade, 10 elements
    (729.6, 0.5),  # project blade, 1 element
    (2e3, 1.7),  # arbitrary values
]


@pytest.mark.parametrize("EI, le", STIFFNESS_CASES)
def test_beam_stiffness_matrix_symmetry(EI: float, le: float) -> None:
    K = beam_stiffness(EI=EI, le=le)
    np.testing.assert_allclose(K, K.T, atol=1e-12)


@pytest.mark.parametrize("EI, le", STIFFNESS_CASES)
def test_beam_stiffness_matrix_matches_quadrature(EI: float, le: float) -> None:
    r, w = np.polynomial.legendre.leggauss(
        2
    )  # 2 Gauss points are sufficient for exact integration
    det_J = le / 2  # dx/dr
    W = np.diag(w * det_J)
    Ndx2 = shape_functions_dx2(r=r, le=le)
    K_gauss = EI * Ndx2.T @ W @ Ndx2
    K = beam_stiffness(EI=EI, le=le)
    np.testing.assert_allclose(K_gauss, K, rtol=1e-12)


@pytest.mark.parametrize("EI, le", STIFFNESS_CASES)
def test_rigid_body_translation_forceless(EI: float, le: float) -> None:
    K = beam_stiffness(EI=EI, le=le)
    u = np.array([1.0, 0.0, 1.0, 0.0])
    residual = K @ u
    scale = np.abs(K).max() * np.abs(u).max()
    np.testing.assert_allclose(residual, np.zeros(4), atol=1e-12 * scale)


@pytest.mark.parametrize("EI, le", STIFFNESS_CASES)
def test_rigid_body_rotation_forceless(EI: float, le: float) -> None:
    K = beam_stiffness(EI=EI, le=le)
    u = np.array([0.0, 1.0, le, 1.0])  # linear approximation
    residual = K @ u
    scale = np.abs(K).max() * np.abs(u).max()
    np.testing.assert_allclose(residual, np.zeros(4), atol=1e-12 * scale)


MASS_CASES = [
    (5.316, 0.05),  # project blade, 10 elements
    (5.316, 0.5),  # project blade, 1 element
    (2.3, 1.7),  # arbitrary values
]


@pytest.mark.parametrize("rhoA, le", MASS_CASES)
def test_beam_mass_matrix_symmetry(rhoA: float, le: float) -> None:
    M = beam_mass(rhoA=rhoA, le=le)
    np.testing.assert_allclose(M, M.T, atol=1e-12)


@pytest.mark.parametrize("rhoA, le", MASS_CASES)
def test_beam_mass_matrix_matches_quadrature(rhoA: float, le: float) -> None:
    r, w = np.polynomial.legendre.leggauss(
        4
    )  # 4 Gauss points are sufficient for exact integration
    det_J = le / 2  # dx/dr
    W = np.diag(w * det_J)
    N = shape_functions(r=r, le=le)
    M_gauss = rhoA * N.T @ W @ N
    M = beam_mass(rhoA=rhoA, le=le)
    np.testing.assert_allclose(M_gauss, M, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("rhoA, le", MASS_CASES)
def test_rigid_body_translation_mass_consistency(rhoA: float, le: float) -> None:
    M = beam_mass(rhoA=rhoA, le=le)
    u = np.array([1.0, 0.0, 1.0, 0.0])
    m_rbm = u.T @ M @ u
    m_ges = rhoA * le
    np.testing.assert_allclose(m_rbm, m_ges, rtol=1e-12)


@pytest.mark.parametrize("rhoA, le", MASS_CASES)
def test_rigid_body_rotation_mass_consistency(rhoA: float, le: float) -> None:
    M = beam_mass(rhoA=rhoA, le=le)
    u = np.array([0.0, 1.0, le, 1.0])  # linear approximation
    I_rbm = u.T @ M @ u  # moment of inertia
    m_ges = rhoA * le
    I_ges = 1 / 3 * m_ges * le**2
    np.testing.assert_allclose(I_rbm, I_ges, rtol=1e-12)
