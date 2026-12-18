# ExactLP — Exact Rational Linear Programming Solver

A zero-dependency linear programming solver that never touches floating point.
Every coefficient, pivot, objective value, shadow price and slack is a Python
`Fraction`, so an optimum of `1/3` is reported as `1/3`, a binding constraint
has slack exactly `0`, and infeasibility is a proof, not a tolerance judgement.

```console
$ python -m exactlp demo
production (demo)
status: optimal  (3 simplex iterations)
objective: 36
variables:
  chairs = 2
  tables = 6
constraints (shadow price = d(objective)/d(rhs)):
  timber: shadow price 0, slack 2 (slack)
  finishing: shadow price 3/2 (~1.5), slack 0 (binding)
  labour: shadow price 1, slack 0 (binding)
```

## Why exact arithmetic?

Floating-point LP solvers are fast, but their answers come with epsilons:
is that slack really zero, or 1e-12? Is the model infeasible, or just badly
scaled? For small and medium models — production planning, diet and blending
problems, scheduling bounds, teaching, or auditing a floating-point solver's
answer — exact rational arithmetic removes those questions entirely. The
trade-off is speed, so ExactLP caps problems at 120 variables and 120
constraints and is honest about being a dense, exact solver rather than an
industrial one.

## Features

- **Two-phase revised simplex** over `Fraction`s: phase 1 drives artificial
  variables to zero (proving infeasibility when it cannot), phase 2 optimises
  the real objective.
- **Bland's rule** for entering and leaving variables, so degenerate problems
  that cycle forever under the largest-coefficient rule (Beale's 1955 example
  is in the test suite) always terminate.
- Maximisation and minimisation; `<=`, `>=` and `=` constraints; negative
  right-hand sides; redundant equality rows detected and dropped.
- **Free variables** (any real value, via the `x = x+ - x-` split) alongside
  the default non-negative variables.
- **Shadow prices** for every constraint — the exact rate at which the optimal
  objective changes per unit increase of its right-hand side, reported in the
  original formulation even when a row was flipped internally — plus exact
  slacks and binding/non-binding status.
- **Unboundedness certificates**: an unbounded result includes an improving
  ray that stays feasible for any positive step.
- Exact input handling: JSON numbers are parsed with `parse_float=Fraction`
  (`0.1` is exactly `1/10`), and coefficients may be written as ratio strings
  such as `"3/2"`.
- A pivot **trace** (`--trace`) naming entering/leaving variables, for
  teaching and debugging.

## Usage

### CLI

Problems are JSON documents. Coefficients may be objects keyed by variable
name, or lists aligned with a top-level `variables` list:

```json
{
  "name": "production planning",
  "sense": "max",
  "objective": {"chairs": 3, "tables": 5},
  "constraints": [
    {"name": "timber",    "coefficients": {"chairs": 1},              "sense": "<=", "rhs": 4},
    {"name": "finishing", "coefficients": {"tables": 2},              "sense": "<=", "rhs": 12},
    {"name": "labour",    "coefficients": {"chairs": 3, "tables": 2}, "sense": "<=", "rhs": 18}
  ]
}
```

```console
$ python -m exactlp solve examples/production.json
$ python -m exactlp solve examples/diet.json --json
$ cat problem.json | python -m exactlp solve - --trace
$ python -m exactlp demo
```

Exit codes are CI-friendly: `0` optimal, `1` input error, `2` infeasible,
`3` unbounded. With `--json`, exact values are emitted as strings (`"1/3"`)
alongside a decimal approximation of the objective, so nothing is lost to
binary floating point in the output either.

### Library

```python
from exactlp import Constraint, Problem, solve

solution = solve(Problem(
    objective=[3, 5],
    variable_names=["chairs", "tables"],
    constraints=[
        Constraint([1, 0], "<=", 4, "timber"),
        Constraint([0, 2], "<=", 12, "finishing"),
        Constraint([3, 2], "<=", 18, "labour"),
    ],
))
assert solution.status == "optimal"
assert solution.objective == 36
assert solution.values == (2, 6)        # exact Fractions
assert solution.duals == (0, Fraction(3, 2), 1)
```

Coefficients accept `int`, `float` (converted through its decimal string, so
`0.1` means `1/10`), `Decimal`, `Fraction`, or strings like `"1.25"` / `"3/2"`.

## Design decisions

- **Revised simplex with a recomputed basis inverse.** Product-form updates
  would be faster, but recomputing the exact inverse each iteration is simple,
  obviously correct, and fast enough at the stated size caps.
- **Bland's rule over steepest-edge.** Slightly more iterations, but a
  termination guarantee on degenerate problems — the right trade for a solver
  whose selling point is trustworthiness.
- **Shadow prices in the original formulation.** Internally, minimisation is
  negated and rows with negative right-hand sides are flipped; both
  transformations are undone when reporting duals, so a shadow price always
  means `d(objective)/d(rhs)` for the problem as written. The test suite
  verifies this by re-solving with a relaxed right-hand side.
- **No third-party dependencies.** `fractions`, `json` and `argparse` from
  the standard library are the whole stack.

## Running the tests

```console
$ PYTHONPATH=src python -m unittest discover -s tests
```

36 tests cover the classic production/diet problems, exact fractional optima,
Beale's cycling example, redundant rows, free variables, infeasible and
unbounded certificates, shadow-price sign conventions, CLI exit codes, and
40 seeded random problems cross-checked against brute-force vertex
enumeration in exact arithmetic.

## Project layout

```
src/exactlp/solver.py   two-phase revised simplex over Fractions
src/exactlp/cli.py      JSON problem format, human/JSON output, exit codes
examples/               production, diet and blending problems
tests/test_exactlp.py   unittest suite
```

## Tech stack

Python 3.10+, standard library only. MIT licensed.
