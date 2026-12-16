"""Tests for bladedyn.params."""

import dataclasses

import numpy as np
import pytest

from bladedyn.params import Geometry, Material


@pytest.mark.parametrize(
    "E, density",
    [
        (-1.0, 7850),  # E < 0
        (1.0, -7850),  # density < 0
        (0.0, 7850),  # E = 0
        (1.0, 0.0),  # density = 0
        (float("nan"), 7850),  # E is NaN
        (1.0, float("nan")),  # density is NaN
    ],
)
def test_material_rejects_non_positive(E: float, density: float) -> None:
    with pytest.raises(ValueError):
        Material(E=E, density=density)


@pytest.mark.parametrize("field", ["length", "chord", "thickness"])
@pytest.mark.parametrize("value", (-1.0, 0.0, float("nan")))
def test_geometry_rejects_non_positive(field: str, value: float) -> None:
    kwargs = {"hub_radius": 0.3, "length": 0.5, "chord": 0.15, "thickness": 0.008}
    kwargs[field] = value
    with pytest.raises(ValueError):
        Geometry(**kwargs)


def test_geometry_accepts_zero_hub_radius() -> None:
    Geometry(hub_radius=0.0, length=0.5, chord=0.15, thickness=0.008)


@pytest.mark.parametrize("hub_radius", (-1.0, float("nan")))
def test_geometry_rejects_negative_hub_radius(hub_radius: float) -> None:
    with pytest.raises(ValueError):
        Geometry(hub_radius=hub_radius, length=0.5, chord=0.15, thickness=0.008)


@pytest.fixture
def geometry() -> Geometry:
    """Flat-plate blade, SI units."""
    return Geometry(hub_radius=0.3, length=0.5, chord=0.15, thickness=0.008)


def test_area(geometry: Geometry) -> None:
    # Hand calculation: A = 0.15 m * 0.008 m
    np.testing.assert_allclose(geometry.area, 1.2e-3, rtol=1e-12)


def test_inertia_flap(geometry: Geometry) -> None:
    # Hand calculation: I = 0.15 * 0.008**3 / 12
    np.testing.assert_allclose(geometry.inertia_flap, 6.4e-9, rtol=1e-12)


def test_inertia_ratio_edge_to_flap(geometry: Geometry) -> None:
    # Independent physical relation: I_edge / I_flap = (c / t)**2 = 18.75**2
    ratio = geometry.inertia_edge / geometry.inertia_flap
    np.testing.assert_allclose(ratio, 351.5625, rtol=1e-12)


def test_geometry_is_immutable(geometry: Geometry) -> None:
    # frozen=True must prevent accidental modification
    with pytest.raises(dataclasses.FrozenInstanceError):
        geometry.length = 1.0
