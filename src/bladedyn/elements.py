"""Element matrices and shape functions."""

import numpy as np
from numpy.typing import NDArray


def beam_stiffness(EI: float, le: float) -> NDArray[np.float64]:
    """Element stiffness matrix for a 1D beam element.

    Parameters
    ----------
    EI : float
        Bending stiffness [Nm^2].
    le : float
        Element length [m].

    Returns
    -------
    NDArray[np.float64]
        Element stiffness matrix, shape (4, 4). [w1, theta1, w2, theta2].
    """
    return (
        EI
        / le**3
        * np.array(
            [
                [12, 6 * le, -12, 6 * le],
                [6 * le, 4 * le**2, -6 * le, 2 * le**2],
                [-12, -6 * le, 12, -6 * le],
                [6 * le, 2 * le**2, -6 * le, 4 * le**2],
            ]
        )
    )


def beam_mass(rhoA: float, le: float) -> NDArray[np.float64]:
    """Mass matrix of an Euler-Bernoulli beam element.

    Parameters
    ----------
    rhoA : float
        Mass per unit length [kg/m].
    le : float
        Element length [m].

    Returns
    -------
    NDArray[np.float64]
        Element mass matrix, shape (4, 4). [w1, theta1, w2, theta2].
    """
    return (
        rhoA
        * le
        / 420
        * np.array(
            [
                [156, 22 * le, 54, -13 * le],
                [22 * le, 4 * le**2, 13 * le, -3 * le**2],
                [54, 13 * le, 156, -22 * le],
                [-13 * le, -3 * le**2, -22 * le, 4 * le**2],
            ]
        )
    )


def shape_functions(r: NDArray[np.float64], le: float) -> NDArray[np.float64]:
    """Evaluate Hermite shape functions.

    Parameters
    ----------
    r : NDArray[np.float64]
        Natural coordinate of the reference element [-].
    le : float
        Element length [m].

    Returns
    -------
    NDArray[np.float64]
        Matrix with evaluated shape functions at given points r.
        Shape (n_points, 4).
    """
    x = le / 2 * (r + 1)
    N1 = 1 - 3 * (x / le) ** 2 + 2 * (x / le) ** 3
    N2 = x - 2 * x**2 / le + x**3 / le**2
    N3 = 3 * (x / le) ** 2 - 2 * (x / le) ** 3
    N4 = -(x**2) / le + x**3 / le**2
    return np.stack([N1, N2, N3, N4], axis=1)


def shape_functions_dx(r: NDArray[np.float64], le: float) -> NDArray[np.float64]:
    """Evaluate the first derivative of the shape functions.

    Parameters
    ----------
    r : NDArray[np.float64]
        Natural coordinate of the reference element [-].
    le : float
        Element length [m].

    Returns
    -------
    NDArray[np.float64]
        Matrix with evaluated shape function derivatives at given points r.
        Shape (n_points, 4).
    """
    x = le / 2 * (r + 1)
    N1dx = -6 * x / le**2 + 6 * x**2 / le**3
    N2dx = 1 - 4 * x / le + 3 * (x / le) ** 2
    N3dx = 6 * x / le**2 - 6 * x**2 / le**3
    N4dx = -2 * x / le + 3 * (x / le) ** 2
    return np.stack([N1dx, N2dx, N3dx, N4dx], axis=1)


def shape_functions_dx2(r: NDArray[np.float64], le: float) -> NDArray[np.float64]:
    """Evaluate the second derivative of the shape functions.

    Parameters
    ----------
    r : NDArray[np.float64]
        Natural coordinate of the reference element [-].
    le : float
        Element length [m].

    Returns
    -------
    NDArray[np.float64]
        Matrix with evaluated shape function second derivatives at given points r.
        Shape (n_points, 4).
    """
    x = le / 2 * (r + 1)
    N1dx2 = -6 / le**2 + 12 * x / le**3
    N2dx2 = -4 / le + 6 * x / le**2
    N3dx2 = 6 / le**2 - 12 * x / le**3
    N4dx2 = -2 / le + 6 * x / le**2
    return np.stack([N1dx2, N2dx2, N3dx2, N4dx2], axis=1)
