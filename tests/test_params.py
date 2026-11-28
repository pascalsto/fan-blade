def test_params():
    """Test if material class works"""
    from bladedyn.params import Geometry, Material

    # Material parameter
    E = 21e4  # N/mm^2
    density = 7.85e9  # t/mm^3

    # Geometry parameter
    hub_radius = 0.3  # m
    length = 0.5  # m
    chord = 0.15  # m
    thickness = 8e-3  # m

    material = Material(E, density)
    geometry = Geometry(hub_radius, length, chord, thickness)
    print(material.E)
    print(geometry.length)


if __name__ == "__main__":
    test_params()
