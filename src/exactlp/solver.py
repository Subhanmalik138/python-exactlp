"""Exact rational linear programming via the two-phase revised simplex method.

Every coefficient, pivot, objective value, dual value and slack is a
``fractions.Fraction``.  There is no floating-point tolerance anywhere in the
solver: a constraint is binding when its slack is exactly zero, a problem is
infeasible when phase 1 ends strictly below zero, and an optimum such as
``1/3`` is reported as ``1/3`` rather than ``0.333333333333``.

The trade-off is speed.  Exact arithmetic on dense tableaus is the right tool
for small and medium models that must be audited (production planning, diet
and blending problems, teaching, checking a floating-point solver's answer),
not for million-variable industrial models.  Size caps below keep a pathological
input from turning into an unbounded exact-arithmetic computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Iterable, Mapping, Sequence, Union

Number = Union[int, float, str, Decimal, Fraction]

MAX_VARIABLES = 120
MAX_CONSTRAINTS = 120
MAX_ITERATIONS = 10_000

_SENSES = ("<=", ">=", "=")
_FLIPPED = {"<=": ">=", ">=": "<=", "=": "="}


class ProblemError(ValueError):
    """Raised when a problem definition is malformed."""


def to_fraction(value: Number, where: str) -> Fraction:
    """Convert an accepted numeric input to an exact ``Fraction``.

    Floats are converted through their decimal string form, so ``0.1`` means
    exactly ``1/10`` (what the user typed) rather than the binary expansion
    of the float.  Strings may be decimals (``"1.25"``), scientific notation
    (``"1e-3"``) or ratios (``"3/2"``).
    """
    if isinstance(value, bool):
        raise ProblemError(f"{where}: booleans are not numbers here")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ProblemError(f"{where}: value must be finite")
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProblemError(f"{where}: value must be finite")
        return Fraction(str(value))
    if isinstance(value, str):
        try:
            return Fraction(value.strip())
        except (ValueError, ZeroDivisionError):
            raise ProblemError(f"{where}: {value!r} is not a valid number") from None
    raise ProblemError(f"{where}: unsupported numeric type {type(value).__name__}")


@dataclass(frozen=True)
class Constraint:
    """One linear constraint: ``coefficients . x  sense  rhs``."""

    coefficients: Sequence[Number]
    sense: str
    rhs: Number
    name: str | None = None


@dataclass(frozen=True)
class Problem:
    """A linear program.

    Variables are non-negative unless listed in ``free_variables`` (by name or
    by index), in which case they may take any real value.
    """

    objective: Sequence[Number]
    constraints: Sequence[Constraint] = ()
    maximize: bool = True
    variable_names: Sequence[str] | None = None
    free_variables: Iterable[str | int] = ()


@dataclass(frozen=True)
class Solution:
    """Result of :func:`solve`.

    ``values``, ``duals`` and ``slacks`` are populated for ``optimal``
    solutions.  ``ray`` is populated for ``unbounded`` solutions: moving from
    any feasible point along ``ray`` (scaled by any positive amount) stays
    feasible and keeps improving the objective.  ``duals[i]`` is the shadow
    price of constraint ``i``: the exact rate at which the optimal objective
    changes per unit increase of that constraint's right-hand side, in the
    original (unflipped, original-sense) formulation.
    """

    status: str  # "optimal" | "infeasible" | "unbounded"
    objective: Fraction | None = None
    values: tuple[Fraction, ...] = ()
    duals: tuple[Fraction, ...] = ()
    slacks: tuple[Fraction, ...] = ()
    ray: tuple[Fraction, ...] = ()
    iterations: int = 0
    trace: tuple[str, ...] = field(default=())

    def value_of(self, problem: Problem, name: str) -> Fraction:
        names = _variable_names(problem)
        return self.values[names.index(name)]


def _variable_names(problem: Problem) -> list[str]:
    if problem.variable_names is not None:
        return list(problem.variable_names)
    return [f"x{i + 1}" for i in range(len(problem.objective))]


def _validate(problem: Problem) -> tuple[list[str], set[int]]:
    n = len(problem.objective)
    if n == 0:
        raise ProblemError("objective must contain at least one variable")
    if n > MAX_VARIABLES:
        raise ProblemError(f"at most {MAX_VARIABLES} variables are supported, got {n}")
    if len(problem.constraints) > MAX_CONSTRAINTS:
        raise ProblemError(
            f"at most {MAX_CONSTRAINTS} constraints are supported, "
            f"got {len(problem.constraints)}"
        )
    names = _variable_names(problem)
    if len(names) != n:
        raise ProblemError(
            f"variable_names has {len(names)} entries for {n} variables"
        )
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ProblemError("variable names must be non-empty strings")
    if len(set(names)) != n:
        raise ProblemError("variable names must be unique")

    free: set[int] = set()
    for item in problem.free_variables:
        if isinstance(item, bool):
            raise ProblemError(f"free_variables: {item!r} is not a name or index")
        if isinstance(item, int):
            if not 0 <= item < n:
                raise ProblemError(f"free_variables: index {item} out of range")
            free.add(item)
        elif isinstance(item, str):
            if item not in names:
                raise ProblemError(f"free_variables: unknown variable {item!r}")
            free.add(names.index(item))
        else:
            raise ProblemError(f"free_variables: {item!r} is not a name or index")

    for i, constraint in enumerate(problem.constraints):
        label = constraint.name or f"constraint {i + 1}"
        if constraint.sense not in _SENSES:
            raise ProblemError(
                f"{label}: sense must be one of {_SENSES}, got {constraint.sense!r}"
            )
        if len(constraint.coefficients) != n:
            raise ProblemError(
                f"{label}: {len(constraint.coefficients)} coefficients for {n} variables"
            )
    return names, free


def _invert(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact inverse of a square matrix by Gauss-Jordan elimination."""
    m = len(matrix)
    aug = [
        list(matrix[i]) + [Fraction(1) if i == j else Fraction(0) for j in range(m)]
        for i in range(m)
    ]
    for col in range(m):
        pivot = next((r for r in range(col, m) if aug[r][col] != 0), None)
        if pivot is None:  # pragma: no cover - basis matrices are invertible
            raise ArithmeticError("singular basis matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(m):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v - factor * p for v, p in zip(aug[r], aug[col])]
    return [row[m:] for row in aug]


class _Simplex:
    """Revised simplex over exact fractions, Bland's rule throughout.

    Bland's rule (smallest-index entering variable, smallest-index leaving
    variable among ratio ties) guarantees termination on degenerate problems
    where the classic largest-coefficient rule cycles forever (Beale's
    example).  The basis inverse is recomputed from scratch each iteration:
    slower than product-form updates, but simple, exact, and more than fast
    enough at this solver's size caps.
    """

    def __init__(
        self,
        a: list[list[Fraction]],
        b: list[Fraction],
        basis: list[int],
        column_names: list[str],
    ) -> None:
        self.a = a
        self.b = b
        self.basis = basis
        self.column_names = column_names
        self.iterations = 0
        self.trace: list[str] = []

    @property
    def m(self) -> int:
        return len(self.a)

    @property
    def n_cols(self) -> int:
        return len(self.column_names)

    def basis_inverse(self) -> list[list[Fraction]]:
        if self.m == 0:
            return []
        columns = [[self.a[i][j] for j in self.basis] for i in range(self.m)]
        return _invert(columns)

    def basic_values(self, b_inv: list[list[Fraction]]) -> list[Fraction]:
        return [
            sum(b_inv[i][k] * self.b[k] for k in range(self.m))
            for i in range(self.m)
        ]

    def duals(self, costs: list[Fraction], b_inv: list[list[Fraction]]) -> list[Fraction]:
        c_b = [costs[j] for j in self.basis]
        return [
            sum(c_b[i] * b_inv[i][k] for i in range(self.m)) for k in range(self.m)
        ]

    def run(
        self, costs: list[Fraction], phase: int, banned: frozenset[int] = frozenset()
    ) -> tuple[str, int | None, list[Fraction] | None]:
        """Maximise ``costs . x``.  Returns (status, entering, direction)."""
        while True:
            if self.iterations >= MAX_ITERATIONS:  # pragma: no cover - Bland terminates
                raise ArithmeticError("simplex iteration limit exceeded")
            b_inv = self.basis_inverse()
            x_b = self.basic_values(b_inv)
            y = self.duals(costs, b_inv)
            in_basis = set(self.basis)

            entering: int | None = None
            for j in range(self.n_cols):
                if j in in_basis or j in banned:
                    continue
                reduced = costs[j] - sum(y[i] * self.a[i][j] for i in range(self.m))
                if reduced > 0:
                    entering = j  # Bland: first improving column wins.
                    break
            if entering is None:
                return "optimal", None, None

            direction = [
                sum(b_inv[i][k] * self.a[k][entering] for k in range(self.m))
                for i in range(self.m)
            ]
            leaving_row: int | None = None
            best_ratio: Fraction | None = None
            for i in range(self.m):
                if direction[i] <= 0:
                    continue
                ratio = x_b[i] / direction[i]
                if (
                    best_ratio is None
                    or ratio < best_ratio
                    or (ratio == best_ratio and self.basis[i] < self.basis[leaving_row])  # type: ignore[index]
                ):
                    best_ratio = ratio
                    leaving_row = i
            if leaving_row is None:
                return "unbounded", entering, direction

            self.trace.append(
                f"phase {phase}: {self.column_names[entering]} enters, "
                f"{self.column_names[self.basis[leaving_row]]} leaves"
            )
            self.basis[leaving_row] = entering
            self.iterations += 1


def solve(problem: Problem) -> Solution:
    """Solve a linear program exactly.  See :class:`Solution` for the result."""
    names, free = _validate(problem)
    n = len(problem.objective)
    objective = [
        to_fraction(c, f"objective coefficient for {names[i]}")
        for i, c in enumerate(problem.objective)
    ]
    sign = Fraction(1) if problem.maximize else Fraction(-1)

    # Expand free variables x = x+ - x- so every structural variable is >= 0.
    expanded: list[tuple[int, Fraction]] = []  # (original index, sign)
    column_names: list[str] = []
    for i, name in enumerate(names):
        if i in free:
            expanded.append((i, Fraction(1)))
            column_names.append(f"{name}+")
            expanded.append((i, Fraction(-1)))
            column_names.append(f"{name}-")
        else:
            expanded.append((i, Fraction(1)))
            column_names.append(name)
    n_structural = len(expanded)
    costs = [sign * objective[i] * s for i, s in expanded]

    # Build equality rows, flipping any row with a negative right-hand side
    # so the initial basic solution is feasible.
    rows: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    senses: list[str] = []
    flip: list[Fraction] = []
    for ci, constraint in enumerate(problem.constraints):
        label = constraint.name or f"constraint {ci + 1}"
        coeffs = [
            to_fraction(c, f"{label} coefficient for {names[i]}")
            for i, c in enumerate(constraint.coefficients)
        ]
        row = [coeffs[i] * s for i, s in expanded]
        b = to_fraction(constraint.rhs, f"{label} right-hand side")
        sense = constraint.sense
        factor = Fraction(1)
        if b < 0:
            row = [-v for v in row]
            b = -b
            sense = _FLIPPED[sense]
            factor = Fraction(-1)
        rows.append(row)
        rhs.append(b)
        senses.append(sense)
        flip.append(factor)

    # Slack / surplus / artificial columns and the initial basis.
    basis: list[int] = []
    artificial: set[int] = set()
    extra_columns: list[list[Fraction]] = []  # per constraint row, appended later

    def add_column(name: str, entries: Mapping[int, Fraction], is_artificial: bool) -> int:
        index = n_structural + len(extra_columns)
        column = [entries.get(i, Fraction(0)) for i in range(len(rows))]
        extra_columns.append(column)
        column_names.append(name)
        if is_artificial:
            artificial.add(index)
        return index

    for i, sense in enumerate(senses):
        label = problem.constraints[i].name or f"c{i + 1}"
        if sense == "<=":
            basis.append(add_column(f"slack[{label}]", {i: Fraction(1)}, False))
        elif sense == ">=":
            add_column(f"surplus[{label}]", {i: Fraction(-1)}, False)
            basis.append(add_column(f"artificial[{label}]", {i: Fraction(1)}, True))
        else:
            basis.append(add_column(f"artificial[{label}]", {i: Fraction(1)}, True))

    a = [
        rows[i] + [column[i] for column in extra_columns] for i in range(len(rows))
    ]
    costs = costs + [Fraction(0)] * len(extra_columns)
    simplex = _Simplex(a, rhs, basis, column_names)
    row_origin = list(range(len(rows)))  # current row -> original constraint

    # Phase 1: drive the artificial variables to zero.
    if artificial:
        phase1_costs = [
            Fraction(-1) if j in artificial else Fraction(0)
            for j in range(simplex.n_cols)
        ]
        status, _, _ = simplex.run(phase1_costs, phase=1)
        assert status == "optimal"  # phase 1 is bounded above by zero
        b_inv = simplex.basis_inverse()
        x_b = simplex.basic_values(b_inv)
        residual = sum(
            x_b[i] for i in range(simplex.m) if simplex.basis[i] in artificial
        )
        if residual > 0:
            return Solution(
                status="infeasible",
                iterations=simplex.iterations,
                trace=tuple(simplex.trace),
            )
        # Pivot any artificial variable still in the basis (at value zero)
        # out; a row where that is impossible is redundant and is dropped.
        redundant: list[int] = []
        for i in range(simplex.m):
            if simplex.basis[i] not in artificial:
                continue
            b_inv = simplex.basis_inverse()
            in_basis = set(simplex.basis)
            replacement = None
            for j in range(simplex.n_cols):
                if j in artificial or j in in_basis:
                    continue
                entry = sum(b_inv[i][k] * simplex.a[k][j] for k in range(simplex.m))
                if entry != 0:
                    replacement = j
                    break
            if replacement is None:
                redundant.append(i)
            else:
                simplex.trace.append(
                    f"phase 1: {column_names[replacement]} replaces artificial "
                    f"{column_names[simplex.basis[i]]} in the basis"
                )
                simplex.basis[i] = replacement
        if redundant:
            keep = [i for i in range(simplex.m) if i not in redundant]
            simplex.a = [simplex.a[i] for i in keep]
            simplex.b = [simplex.b[i] for i in keep]
            simplex.basis = [simplex.basis[i] for i in keep]
            row_origin = [row_origin[i] for i in keep]
            flip = [flip[i] for i in keep]
            simplex.trace.append(
                f"phase 1: dropped {len(redundant)} redundant constraint row(s)"
            )

    # Phase 2: optimise the real objective; artificials may never re-enter.
    status, entering, direction = simplex.run(
        costs, phase=2, banned=frozenset(artificial)
    )

    if status == "unbounded":
        assert entering is not None and direction is not None
        ray_expanded = [Fraction(0)] * simplex.n_cols
        ray_expanded[entering] = Fraction(1)
        for i, basic in enumerate(simplex.basis):
            ray_expanded[basic] = -direction[i]
        ray = [Fraction(0)] * n
        for j, (orig, s) in enumerate(expanded):
            ray[orig] += s * ray_expanded[j]
        return Solution(
            status="unbounded",
            ray=tuple(ray),
            iterations=simplex.iterations,
            trace=tuple(simplex.trace),
        )

    b_inv = simplex.basis_inverse()
    x_b = simplex.basic_values(b_inv)
    expanded_values = [Fraction(0)] * simplex.n_cols
    for i, basic in enumerate(simplex.basis):
        expanded_values[basic] = x_b[i]
    values = [Fraction(0)] * n
    for j, (orig, s) in enumerate(expanded):
        values[orig] += s * expanded_values[j]

    # Shadow prices in the original formulation: undo the min/max sign and
    # any row flip applied to make the right-hand side non-negative.
    y = simplex.duals(costs, b_inv)
    duals = [Fraction(0)] * len(problem.constraints)
    for row_pos, orig in enumerate(row_origin):
        duals[orig] = sign * flip[row_pos] * y[row_pos]

    slacks: list[Fraction] = []
    for constraint in problem.constraints:
        lhs = sum(
            to_fraction(c, "coefficient") * values[i]
            for i, c in enumerate(constraint.coefficients)
        )
        b = to_fraction(constraint.rhs, "right-hand side")
        if constraint.sense == "<=":
            slacks.append(b - lhs)
        elif constraint.sense == ">=":
            slacks.append(lhs - b)
        else:
            slacks.append(lhs - b)

    return Solution(
        status="optimal",
        objective=sum(objective[i] * values[i] for i in range(n)),
        values=tuple(values),
        duals=tuple(duals),
        slacks=tuple(slacks),
        iterations=simplex.iterations,
        trace=tuple(simplex.trace),
    )
