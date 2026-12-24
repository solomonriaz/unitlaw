import math
from fractions import Fraction

import numpy as np
import pytest

from example import DATA, UNITS
from unitlaw import find_law, groups, parse_unit


def test_kepler():
    law = find_law("T", UNITS, DATA)
    assert law.from_units
    assert law.powers == {"a": 1.5, "GM": -0.5}
    assert law.constant == pytest.approx(2 * math.pi, rel=2e-3)


def test_units():
    assert parse_unit("N m") == parse_unit("J") == parse_unit("W s")
    assert parse_unit("V") == parse_unit("ohm A") == parse_unit("J C^-1")
    assert parse_unit("m^1/2")[1] == Fraction(1, 2)
    for bad in ("furlong", "m^", "m**2"):
        with pytest.raises(ValueError):
            parse_unit(bad)


def test_every_group_really_has_no_units():
    units = {"F": "N", "rho": "kg m^-3", "v": "m s^-1", "d": "m", "mu": "Pa s", "g": "m s^-2"}
    found = groups(units)
    assert len(found) == 6 - 3
    for group in found:
        total = [sum(p * parse_unit(units[n])[i] for n, p in group.items()) for i in range(7)]
        assert total == [0] * 7


def test_what_units_leave_open_comes_from_the_data():
    rng = np.random.default_rng(0)
    # Pressure drop in a pipe, laminar: the answer has a length and a width, which units confuse.
    mu, length, speed, width = (rng.uniform(1, 9, 50) for _ in range(4))
    drop = 32 * mu * length * speed / width**2
    law = find_law(
        "drop",
        {"drop": "Pa", "mu": "Pa s", "length": "m", "speed": "m s^-1", "width": "m"},
        {"drop": drop, "mu": mu, "length": length, "speed": speed, "width": width},
    )
    assert not law.from_units
    assert law.constant == pytest.approx(32)
    assert law.powers == pytest.approx({"mu": 1, "length": 1, "speed": 1, "width": -2})


def test_impossible_and_bad_input():
    with pytest.raises(ValueError, match="no combination"):
        find_law("m", {"m": "kg", "a": "m", "t": "s"}, {"m": [1], "a": [1], "t": [1]})
    with pytest.raises(ValueError, match="positive"):
        find_law("a", {"a": "m", "b": "m"}, {"a": [1.0], "b": [-1.0]})


@pytest.mark.parametrize("rows", [[1.0], [2.0, 2.0, 2.0]])
def test_data_that_cannot_settle_the_law_is_refused(rows):
    # Many laws go through a single point, so a perfect fit would mean nothing.
    units = {"F": "N", "rho": "kg m^-3", "v": "m s^-1", "d": "m", "mu": "Pa s"}
    with pytest.raises(ValueError, match="not varied enough"):
        find_law("F", units, {name: rows for name in units})
