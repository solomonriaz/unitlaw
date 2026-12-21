# unitlaw

[![tests](https://github.com/solomonriaz/unitlaw/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/unitlaw/actions/workflows/tests.yml)

Finds physical laws from units first and data second. Given eight planets and
the units of three quantities, it finds Kepler's third law. The units alone
fix both exponents, and the data gives a constant of 6.274, where theory says
2π = 6.283.

```
$ python example.py
without units: T^2 * a^-3 * GM^1
T = 6.2742 * a^3/2 * GM^-1/2   (typical error 0.27%, theory says 2 pi = 6.2832)
```

## Inspired by xAI

xAI [started in 2023](https://techcrunch.com/2023/07/12/elon-musk-wants-to-build-ai-to-understand-the-true-nature-of-the-universe/)
with the goal of understanding the true nature of the universe. This is my very
small take on that goal, with a method from 1914 and no AI in it. I wanted to
see how much of a law you can know before looking at any data.

This is an independent project. It is not affiliated with xAI.

## How it works

Both sides of a formula need the same units. Buckingham's pi theorem turns
that into linear algebra: write the units as a matrix, and its nullspace holds
every combination that has no units at all.

1. Solve for exponents that give the target the right units. This uses exact
   fractions, so 3/2 comes out as 3/2.
2. Find the combinations without units. If there are none, the exponents are
   settled and one number is left.
3. Fit what is left to the data with least squares on logarithms.

```python
from unitlaw import find_law

law = find_law(
    "T",
    units={"T": "s", "L": "m", "g": "m s^-2"},
    data={"T": [1.42, 2.01, 2.84], "L": [0.5, 1.0, 2.0], "g": [9.81, 9.81, 9.81]},
)
print(law)  # T = 6.2917 * L^1/2 * g^-1/2
```

## Do units help?

From `results.json`, written by `python benchmark.py`. Four known laws, measured
with 5% noise. Each is fitted with units and as a plain power law without them,
then tested on inputs up to ten times larger than any it saw. Median error
over 200 runs:

| Law | Units fix the exponents | 6 points, with units | 6 points, without | 30 points, with units | 30 points, without |
|---|---|---:|---:|---:|---:|
| orbit period | yes | **1.2%** | 15.1% | **0.6%** | 5.7% |
| heat from a black body | yes | **1.4%** | 27.2% | **0.6%** | 6.5% |
| pressure drop in a pipe | all but one | **3.2%** | 26.8% | **1.2%** | 7.6% |
| drag on a slow sphere | all but one | **8.4%** | 27.1% | **3.5%** | 7.3% |

The units are worth more than data here: six points with units beat thirty
without in three of the four laws.

## Where it fails

It can only find one product of powers. A sum like `s = v t + a t^2 / 2` is out
of reach, and so is a pendulum with a wide swing, where the angle has no units
and enters through a series. It will still return the best power law it can
find, so look at `law.spread`, the typical error on your data.

It also trusts your list of quantities. Leave out one that matters and it will
either say that no combination fits or return a wrong law.

## Run it

```bash
pip install -e ".[dev]"
python example.py
python benchmark.py
pytest -q
```

## Limitations

- All values must be positive.
- The benchmark varies every input, even constants such as the speed of light,
  so that the plain fit has a fair chance.
- Its noise is the same relative size everywhere, which suits a fit on
  logarithms.

## Data

Orbits are from NASA's
[planetary fact sheets](https://nssdc.gsfc.nasa.gov/planetary/planetfact.html).

## License

MIT, for the code in this repository.
