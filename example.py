"""Kepler's third law from eight planets, without being told the formula."""

from unitlaw import find_law, groups

# Semi-major axis in millions of km and sidereal period in days, from NASA's fact sheet for each
# planet: https://nssdc.gsfc.nasa.gov/planetary/planetfact.html
PLANETS = {
    "Mercury": (57.909, 87.969),
    "Venus": (108.210, 224.701),
    "Earth": (149.598, 365.256),
    "Mars": (227.956, 686.980),
    "Jupiter": (778.479, 4332.589),
    "Saturn": (1432.041, 10755.699),
    "Uranus": (2867.043, 30685.400),
    "Neptune": (4514.953, 60189.018),
}
UNITS = {"T": "s", "a": "m", "GM": "m^3 s^-2"}
DATA = {
    "T": [days * 86400 for _, days in PLANETS.values()],
    "a": [axis * 1e9 for axis, _ in PLANETS.values()],
    "GM": [1.32712e20] * len(PLANETS),
}

if __name__ == "__main__":
    group = groups(UNITS)[0]
    print("without units:", " * ".join(f"{name}^{power}" for name, power in group.items()))
    law = find_law("T", UNITS, DATA)
    print(law, f"  (typical error {law.spread:.2%}, theory says 2 pi = 6.2832)")
