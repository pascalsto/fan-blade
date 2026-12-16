"""Assign material as well as geometry properties."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """Linear elastic, isotropic material.

    Attributes
    ----------
    E : float
        Young's modulus [Pa].
    density : float
        Mass density [kg/m^3].
    """

    E: float
    density: float

    def __post_init__(self) -> None:
        """Validate input parameters."""
        for name in ["E", "density"]:
            value = getattr(self, name)
            if not value > 0:
                raise ValueError(f"{name} has the value {value}. Must be positive.")


@dataclass(frozen=True)
class Geometry:
    """Class for initializing the geometry parameters of the FE-model.

    Attributes
    ----------
    hub_radius : float
        Distance from the rotation axis to the root of the blade [m].
    length : float
        Blade length from the root to the tip [m].
    chord : float
        Chord length [m].
    thickness : float
        Plate thickness [m].
    """

    hub_radius: float
    length: float
    chord: float
    thickness: float

    def __post_init__(self) -> None:
        """Validate input parameters."""
        for name in ["length", "chord", "thickness"]:
            value = getattr(self, name)
            if not value > 0:
                raise ValueError(f"{name} has the value {value}. Must be positive.")
        if not self.hub_radius >= 0:
            raise ValueError(
                f"hub_radius has the value {self.hub_radius}. Must be non-negative."
            )

    @property
    def area(self) -> float:
        """Cross-sectional area in [m^2]."""
        return self.chord * self.thickness

    @property
    def inertia_edge(self) -> float:
        """Second moment of inertia through the chord (edgewise) (y) in [m^4]."""
        return (self.thickness * self.chord**3) / 12

    @property
    def inertia_flap(self) -> float:
        """Second moment of inertia through the thickness (flapwise) (z) in [m^4]."""
        return (self.chord * self.thickness**3) / 12
