"""Command-line interface for ExactLP.

Problems are JSON documents, for example::

    {
      "name": "production",
      "sense": "max",
      "objective": {"chairs": 3, "tables": 5},
      "constraints": [
        {"name": "timber", "coefficients": {"chairs": 1}, "sense": "<=", "rhs": 4},
        {"name": "labour", "coefficients": {"chairs": 3, "tables": 2},
         "sense": "<=", "rhs": 18}
      ]
    }

Coefficients may also be lists aligned with a top-level ``"variables"`` list.
Numbers are parsed exactly (``0.1`` is 1/10, never a binary float), and
coefficients may be written as strings such as ``"3/2"``.

Exit codes: 0 optimal, 1 input/usage error, 2 infeasible, 3 unbounded --
so the CLI can gate a CI pipeline on a model staying feasible and bounded.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from .solver import Constraint, Problem, ProblemError, Solution, solve

EXIT_OPTIMAL = 0
EXIT_ERROR = 1
EXIT_INFEASIBLE = 2
EXIT_UNBOUNDED = 3

_DEMO = {
    "name": "production (demo)",
    "sense": "max",
    "objective": {"chairs": 3, "tables": 5},
    "constraints": [
        {"name": "timber", "coefficients": {"chairs": 1}, "sense": "<=", "rhs": 4},
        {"name": "finishing", "coefficients": {"tables": 2}, "sense": "<=", "rhs": 12},
        {
            "name": "labour",
            "coefficients": {"chairs": 3, "tables": 2},
            "sense": "<=",
            "rhs": 18,
        },
    ],
}


def _coefficient_vector(
    raw: Any, variables: list[str], where: str
) -> list[Any]:
    if isinstance(raw, dict):
        unknown = set(raw) - set(variables)
        if unknown:
            raise ProblemError(f"{where}: unknown variable(s) {sorted(unknown)}")
        return [raw.get(name, 0) for name in variables]
    if isinstance(raw, list):
        if len(raw) != len(variables):
            raise ProblemError(
                f"{where}: {len(raw)} coefficients for {len(variables)} variables"
            )
        return list(raw)
    raise ProblemError(f"{where}: coefficients must be an object or a list")


def problem_from_json(data: Any) -> tuple[Problem, str | None]:
    """Build a :class:`Problem` from a decoded JSON document."""
    if not isinstance(data, dict):
        raise ProblemError("problem document must be a JSON object")

    sense = data.get("sense", "max")
    if sense not in ("max", "min"):
        raise ProblemError(f"sense must be 'max' or 'min', got {sense!r}")

    objective_raw = data.get("objective")
    if objective_raw is None:
        raise ProblemError("problem document needs an 'objective'")
    if isinstance(objective_raw, dict):
        variables = list(objective_raw)
    elif isinstance(objective_raw, list):
        variables = data.get("variables")
        if not isinstance(variables, list) or not variables:
            raise ProblemError(
                "a list objective needs a non-empty 'variables' list"
            )
    else:
        raise ProblemError("objective must be an object or a list")
    # Extra variables may appear only in constraints / free_variables.
    for name in data.get("variables", []) if isinstance(objective_raw, dict) else []:
        if name not in variables:
            variables.append(name)
    objective = _coefficient_vector(objective_raw, variables, "objective")

    constraints: list[Constraint] = []
    for i, raw in enumerate(data.get("constraints", [])):
        if not isinstance(raw, dict):
            raise ProblemError(f"constraint {i + 1} must be an object")
        for key in ("coefficients", "sense", "rhs"):
            if key not in raw:
                raise ProblemError(f"constraint {i + 1} is missing {key!r}")
        constraints.append(
            Constraint(
                coefficients=_coefficient_vector(
                    raw["coefficients"], variables, f"constraint {i + 1}"
                ),
                sense=raw["sense"],
                rhs=raw["rhs"],
                name=raw.get("name"),
            )
        )

    free = data.get("free_variables", [])
    if not isinstance(free, list):
        raise ProblemError("free_variables must be a list of variable names")

    problem = Problem(
        objective=objective,
        constraints=constraints,
        maximize=(sense == "max"),
        variable_names=variables,
        free_variables=free,
    )
    name = data.get("name")
    return problem, name if isinstance(name, str) else None


def _fmt(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator} (~{float(value):.6g})"


def _solution_payload(
    problem: Problem, solution: Solution, name: str | None
) -> dict[str, Any]:
    variables = list(problem.variable_names or [])
    payload: dict[str, Any] = {
        "name": name,
        "status": solution.status,
        "iterations": solution.iterations,
    }
    if solution.status == "optimal":
        assert solution.objective is not None
        payload["objective"] = str(solution.objective)
        payload["objective_decimal"] = float(solution.objective)
        payload["values"] = {
            var: str(solution.values[i]) for i, var in enumerate(variables)
        }
        payload["constraints"] = [
            {
                "name": constraint.name or f"constraint {i + 1}",
                "sense": constraint.sense,
                "shadow_price": str(solution.duals[i]),
                "slack": str(solution.slacks[i]),
                "binding": solution.slacks[i] == 0,
            }
            for i, constraint in enumerate(problem.constraints)
        ]
    elif solution.status == "unbounded":
        payload["ray"] = {
            var: str(solution.ray[i]) for i, var in enumerate(variables)
        }
    return payload


def _print_human(
    problem: Problem, solution: Solution, name: str | None, trace: bool
) -> None:
    variables = list(problem.variable_names or [])
    if name:
        print(name)
    print(f"status: {solution.status}  ({solution.iterations} simplex iterations)")
    if solution.status == "optimal":
        assert solution.objective is not None
        print(f"objective: {_fmt(solution.objective)}")
        print("variables:")
        for i, var in enumerate(variables):
            print(f"  {var} = {_fmt(solution.values[i])}")
        if problem.constraints:
            print("constraints (shadow price = d(objective)/d(rhs)):")
            for i, constraint in enumerate(problem.constraints):
                label = constraint.name or f"constraint {i + 1}"
                binding = "binding" if solution.slacks[i] == 0 else "slack"
                print(
                    f"  {label}: shadow price {_fmt(solution.duals[i])}, "
                    f"slack {_fmt(solution.slacks[i])} ({binding})"
                )
    elif solution.status == "unbounded":
        print("improving ray (feasible for any positive step):")
        for i, var in enumerate(variables):
            if solution.ray[i] != 0:
                print(f"  {var} += {_fmt(solution.ray[i])} * t")
    elif solution.status == "infeasible":
        print("no feasible solution exists (phase 1 could not reach zero)")
    if trace:
        print("trace:")
        for line in solution.trace:
            print(f"  {line}")


def _run(problem: Problem, name: str | None, as_json: bool, trace: bool) -> int:
    solution = solve(problem)
    if as_json:
        payload = _solution_payload(problem, solution, name)
        if trace:
            payload["trace"] = list(solution.trace)
        print(json.dumps(payload, indent=2))
    else:
        _print_human(problem, solution, name, trace)
    return {
        "optimal": EXIT_OPTIMAL,
        "infeasible": EXIT_INFEASIBLE,
        "unbounded": EXIT_UNBOUNDED,
    }[solution.status]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="exactlp",
        description="Solve linear programs exactly (rational arithmetic, "
        "two-phase simplex, Bland's rule).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    solve_parser = sub.add_parser("solve", help="solve a JSON problem file")
    solve_parser.add_argument(
        "file", nargs="?", default="-", help="problem JSON file, or - for stdin"
    )
    solve_parser.add_argument("--json", action="store_true", help="emit JSON")
    solve_parser.add_argument(
        "--trace", action="store_true", help="show entering/leaving variables"
    )

    demo_parser = sub.add_parser("demo", help="solve the built-in production demo")
    demo_parser.add_argument("--json", action="store_true", help="emit JSON")
    demo_parser.add_argument(
        "--trace", action="store_true", help="show entering/leaving variables"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            problem, name = problem_from_json(_DEMO)
        else:
            text = (
                sys.stdin.read()
                if args.file == "-"
                else Path(args.file).read_text(encoding="utf-8")
            )
            # parse_float=Fraction keeps decimals exact end to end.
            data = json.loads(text, parse_float=Fraction)
            problem, name = problem_from_json(data)
        return _run(problem, name, args.json, args.trace)
    except (ProblemError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
