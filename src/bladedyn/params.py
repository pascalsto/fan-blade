"""Assign material as well as geometry properties."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """Linear elastic, isotropic material.
    
    E: Young's modulus [N/mm^2],
    density: Density [t/mm^3].
    """

    E: float
    density: float


@dataclass(frozen=True)
class Geometry:
    """Class for initializing the geometry parameters of the FE-model.
    
    hub_radius [m], length [m], cord [m], thickness [m].
    --> area [m^2], Iy [m^4], Iz [m^4].
    """

    hub_radius: float
    length: float
    chord: float
    thickness: float

    @property
    def area(self) -> float:
        """Cross-sectional area in [m^3]."""
        return self.chord * self.thickness

    @property
    def inertia_edge(self) -> float:
        """Second moment of inertia through the chord (edgewise) (y) in [m^4]."""
        return (self.thickness * self.chord**3) / 12

    @property
    def inertia_flap(self) -> float:
        """Second moment of inertia through the thickness (flapwise) (z) in [m^4]."""
        return (self.chord * self.thickness**3) / 12
