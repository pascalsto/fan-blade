"""Tests for bladedyn.mesh."""

import numpy as np
import pytest

from bladedyn.mesh import Mesh, uniform_mesh

N_ELEMENTS = [1, 2, 7]
BLADE_LENGTH = 0.5  # [m]
VALID_N_ELEMENTS = 2


@pytest.fixture(params=N_ELEMENTS)
def n_el(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def mesh(n_el: int) -> Mesh:
    return uniform_mesh(blade_length=BLADE_LENGTH, n_elements=n_el)


def test_counts(mesh: Mesh, n_el: int) -> None:
    assert mesh.n_elements == n_el
    assert mesh.n_nodes == n_el + 1
    assert mesh.n_dofs == 2 * (n_el + 1)


def test_x_nodes_shape(mesh: Mesh, n_el: int) -> None:
    assert mesh.x_nodes.shape == (n_el + 1,)


def test_element_dofs_shape(mesh: Mesh, n_el: int) -> None:
    assert mesh.element_dofs.shape == (n_el, 4)


def test_node_coordinates_root(mesh: Mesh) -> None:
    assert mesh.x_nodes[0] == 0.0


def test_node_coordinates_tip(mesh: Mesh) -> None:
    assert mesh.x_nodes[-1] == BLADE_LENGTH


def test_x_nodes_monotonicity(mesh: Mesh) -> None:
    assert np.all(mesh.element_lengths > 0)


def test_element_lengths(mesh: Mesh, n_el: int) -> None:
    expected = np.full(n_el, BLADE_LENGTH / n_el)
    np.testing.assert_allclose(mesh.element_lengths, expected, atol=1e-12)


def test_sum_element_lengths(mesh: Mesh) -> None:
    np.testing.assert_allclose(np.sum(mesh.element_lengths), BLADE_LENGTH, atol=1e-12)


@pytest.mark.parametrize(
    "n_el, expected",
    [(1, [[0, 1, 2, 3]]), (3, [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]])],
)
def test_element_dofs(n_el: int, expected: list[list[int]]) -> None:
    mesh = uniform_mesh(blade_length=BLADE_LENGTH, n_elements=n_el)
    np.testing.assert_array_equal(mesh.element_dofs, expected)


def test_shared_nodes(mesh: Mesh) -> None:
    right_node_dofs = mesh.element_dofs[:-1, 2:]
    left_node_dofs = mesh.element_dofs[1:, :2]
    np.testing.assert_array_equal(right_node_dofs, left_node_dofs)


def test_for_gaps_in_dofs(mesh: Mesh, n_el: int) -> None:
    expected = np.arange(0, 2 * (n_el + 1))
    dofs = np.unique(mesh.element_dofs)
    np.testing.assert_array_equal(dofs, expected)


def test_element_dofs_dtype(mesh: Mesh) -> None:
    assert np.issubdtype(mesh.element_dofs.dtype, np.integer)


@pytest.mark.parametrize("n_elements", [0, -2])
def test_invalid_n_elements(n_elements: int) -> None:
    with pytest.raises(ValueError, match="Minimum number of elements"):
        uniform_mesh(blade_length=BLADE_LENGTH, n_elements=n_elements)


@pytest.mark.parametrize("blade_length", [0, np.nan, -2])
def test_invalid_blade_length(blade_length: float) -> None:
    with pytest.raises(ValueError, match="Blade length"):
        uniform_mesh(blade_length=blade_length, n_elements=VALID_N_ELEMENTS)
