"""Does knowing the units help when measurements are few and noisy?

Four known laws. Each is fitted from a handful of noisy measurements, once with units and once as a
plain log-log regression, then asked about inputs up to ten times larger than any it saw.
"""

import json
import math

import numpy as np

from unitlaw import find_law

SIGMA = 2 * math.pi**5 / 15
LAWS = {
    "orbit period": ("T", {"T": "s", "a": "m", "GM": "m^3 s^-2"}, 2 * math.pi, [1.5, -0.5]),
    "heat from a black body": (
        "q",
        {"q": "W m^-2", "T": "K", "k": "J K^-1", "h": "J s", "c": "m s^-1"},
        SIGMA,
        [4, 4, -3, -2],
    ),
    "pressure drop in a pipe": (
        "dp",
        {"dp": "Pa", "mu": "Pa s", "L": "m", "v": "m s^-1", "D": "m"},
        32,
        [1, 1, 1, -2],
    ),
    "drag on a slow sphere": (
        "F",
        {"F": "N", "mu": "Pa s", "r": "m", "v": "m s^-1", "rho": "kg m^-3"},
        6 * math.pi,
        [1, 1, 1, 0],
    ),
}
SEEDS = 200


def truth(inputs, constant, powers):
    return constant * np.prod([x**p for x, p in zip(inputs, powers)], axis=0)


if __name__ == "__main__":
    table = []
    for number, (name, (target, units, constant, powers)) in enumerate(LAWS.items()):
        inputs = [n for n in units if n != target]
        for points in (6, 30):
            aware, plain = [], []
            for seed in range(SEEDS):
                rng = np.random.default_rng([number, points, seed])
                seen = [np.exp(rng.uniform(0, math.log(3), points)) for _ in inputs]
                measured = truth(seen, constant, powers) * np.exp(rng.normal(0, 0.05, points))
                law = find_law(target, units, dict(zip(inputs, seen)) | {target: measured})
                far = [np.exp(rng.uniform(math.log(3), math.log(30), 200)) for _ in inputs]
                right = truth(far, constant, powers)
                guess = law.predict(dict(zip(inputs, far)))
                aware.append(np.median(np.abs(guess / right - 1)))
                design = np.column_stack([np.ones(points), *map(np.log, seen)])
                fit = np.linalg.lstsq(design, np.log(measured), rcond=None)[0]
                guess = np.exp(np.column_stack([np.ones(200), *map(np.log, far)]) @ fit)
                plain.append(np.median(np.abs(guess / right - 1)))
            row = {
                "law": name,
                "points": points,
                "fixed_by_units": law.from_units,
                "error_with_units": round(float(np.median(aware)), 4),
                "error_without": round(float(np.median(plain)), 4),
            }
            table.append(row)
            print(row)
    with open("results.json", "w") as file:
        json.dump(table, file, indent=2)
