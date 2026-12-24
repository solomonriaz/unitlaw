"""Find a physical law from units first and data second.

The units of a formula have to match on both sides. That alone fixes most of it: Buckingham's pi
theorem (1914) says the quantities can only appear in a few combinations without units. Those are
found exactly, with fractions. Data is needed only for what is left, often a single constant.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

BASE = ("kg", "m", "s", "A", "K", "mol", "cd")
_NAMED = {
    "N": "kg m s^-2",
    "Pa": "kg m^-1 s^-2",
    "J": "kg m^2 s^-2",
    "W": "kg m^2 s^-3",
    "Hz": "s^-1",
    "C": "A s",
    "V": "kg m^2 s^-3 A^-1",
    "ohm": "kg m^2 s^-3 A^-2",
    "F": "kg^-1 m^-2 s^4 A^2",
    "H": "kg m^2 s^-2 A^-2",
}


def parse_unit(text: str) -> tuple[Fraction, ...]:
    """Exponents of the base units: "kg m^2 s^-2" or "W m^-2". An empty string has no units."""
    total = [Fraction(0)] * len(BASE)
    for part in text.split():
        match = re.fullmatch(r"([A-Za-z]+)(?:\^(-?\d+(?:/\d+)?))?", part)
        if not match or match[1] not in (*BASE, *_NAMED):
            raise ValueError(f"cannot read the unit {part!r}")
        power = Fraction(match[2] or 1)
        if match[1] in BASE:
            total[BASE.index(match[1])] += power
        else:
            for i, inner in enumerate(parse_unit(_NAMED[match[1]])):
                total[i] += inner * power
    return tuple(total)


@dataclass(frozen=True)
class Law:
    """target = constant * product of inputs^powers, plus how well that fits the data."""

    target: str
    constant: float
    powers: dict[str, float]
    from_units: bool  # True if units fixed every power and the data only gave the constant
    spread: float  # typical relative error on the data

    def predict(self, values: Mapping[str, Sequence[float]]) -> np.ndarray:
        out = np.array(self.constant)
        for name, power in self.powers.items():
            out = out * np.asarray(values[name], dtype=float) ** power
        return out

    def __str__(self) -> str:
        parts = [f"{self.constant:.5g}"]
        for name, power in self.powers.items():
            exact = Fraction(power).limit_denominator(12)
            shown = str(exact) if abs(exact - power) < 1e-9 else f"{power:.3f}"
            parts.append(name if shown == "1" else f"{name}^{shown}" if shown != "0" else "")
        return f"{self.target} = " + " * ".join(p for p in parts if p)


def groups(units: Mapping[str, str]) -> list[dict[str, Fraction]]:
    """Every independent combination without units, as exact powers."""
    names = list(units)
    columns = [parse_unit(units[n]) for n in names]
    return [
        {n: p for n, p in zip(names, vector) if p}
        for vector in _nullspace([list(row) for row in zip(*columns)])
    ]


def find_law(target: str, units: Mapping[str, str], data: Mapping[str, Sequence[float]]) -> Law:
    """The best power law for `target` among those whose units are right."""
    inputs = [n for n in units if n != target]
    values = {n: np.asarray(data[n], dtype=float) for n in units}
    for name, column in values.items():
        if not (np.isfinite(column).all() and (column > 0).all()):
            raise ValueError(f"{name} must be positive and finite")
    start = _solve([parse_unit(units[n]) for n in inputs], parse_unit(units[target]))
    if start is None:
        raise ValueError(f"no combination of {', '.join(inputs)} has the units of {target}")
    free = [[g.get(n, Fraction(0)) for n in inputs] for g in groups({n: units[n] for n in inputs})]

    logs = np.column_stack([np.log(values[n]) for n in inputs])
    base = logs @ np.array([float(p) for p in start])
    rest = np.log(values[target]) - base
    design = np.column_stack([np.ones(len(rest)), *(logs @ np.array(g, dtype=float) for g in free)])
    fit, _, rank, _ = np.linalg.lstsq(design, rest, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(
            f"units leave {len(free)} powers open, and the data is not varied enough to fix them"
        )
    powers = np.array([float(p) for p in start])
    for weight, group in zip(fit[1:], free):
        powers = powers + weight * np.array(group, dtype=float)
    error = rest - design @ fit
    return Law(
        target,
        float(math.exp(fit[0])),
        dict(zip(inputs, map(float, powers))),
        not free,
        float(np.sqrt(np.mean(error**2))),
    )


def _reduce(rows: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    rows = [row[:] for row in rows]
    pivots: list[int] = []
    for column in range(len(rows[0]) if rows else 0):
        at = len(pivots)
        pick = next((i for i in range(at, len(rows)) if rows[i][column]), None)
        if pick is None:
            continue
        rows[at], rows[pick] = rows[pick], rows[at]
        rows[at] = [v / rows[at][column] for v in rows[at]]
        for i, row in enumerate(rows):
            if i != at and row[column]:
                rows[i] = [v - row[column] * w for v, w in zip(row, rows[at])]
        pivots.append(column)
    return rows, pivots


def _nullspace(rows: list[list[Fraction]]) -> list[list[Fraction]]:
    reduced, pivots = _reduce(rows)
    width = len(rows[0])
    found = []
    for free in (c for c in range(width) if c not in pivots):
        vector = [Fraction(0)] * width
        vector[free] = Fraction(1)
        for row, pivot in zip(reduced, pivots):
            vector[pivot] = -row[free]
        scale = math.lcm(*(v.denominator for v in vector))
        found.append([v * scale for v in vector])
    return found


def _solve(columns: list[tuple[Fraction, ...]], goal: tuple[Fraction, ...]) -> list | None:
    rows = [[c[i] for c in columns] + [goal[i]] for i in range(len(goal))]
    reduced, pivots = _reduce(rows)
    if len(columns) in pivots:
        return None
    answer = [Fraction(0)] * len(columns)
    for row, pivot in zip(reduced, pivots):
        answer[pivot] = row[-1]
    return answer
