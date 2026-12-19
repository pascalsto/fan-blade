"""Create a mesh and assign node coordinates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Mesh:
    """Mesh for 1D beam element. Should be generated via uniform_mesh.

    Attributes
    ----------
    x_nodes : NDArray[np.float64]
        Position of the nodes [m], shape (n_nodes, ).
        [x_1, ..., x_n].
    element_dofs : NDArray[np.intp]
        Degrees of freedom of each element [-], shape (n_elements, 4).
        [[0, 1, 2, 3], [2, 3, 4, 5], [...]]
    """

    x_nodes: NDArray[np.float64]
    element_dofs: NDArray[np.intp]

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.x_nodes)

    @property
    def n_elements(self) -> int:
        """Number of elements."""
        return len(self.x_nodes) - 1

    @property
    def n_dofs(self) -> int:
        """Number of degrees of freedom."""
        return 2 * len(self.x_nodes)

    @property
    def element_lengths(self) -> NDArray[np.float64]:
        """Element lengths [m]."""
        return np.diff(self.x_nodes)


def uniform_mesh(blade_length: float, n_elements: int) -> Mesh:
    """Create a uniform mesh.

    Parameters
    ----------
    blade_length : float
        Length of the blade [m].
    n_elements : int
        Number of elements [-].

    Returns
    -------
    Mesh
        Uniform mesh with n_elements + 1 equally spaced nodes from the
        blade root (x = 0) to the tip (x = blade_length).
    """
    if n_elements < 1:
        raise ValueError(f"Minimum number of elements is 1. Currently: {n_elements}.")
    if not blade_length > 0:
        raise ValueError(
            f"Blade length must be greater than 0. Currently: {blade_length} [m]."
        )

    x_nodes = np.linspace(0, blade_length, n_elements + 1)

    e = np.arange(n_elements)
    element_dofs = 2 * e[:, None] + np.arange(4)

    return Mesh(x_nodes=x_nodes, element_dofs=element_dofs)
