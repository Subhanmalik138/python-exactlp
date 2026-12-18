import io
import itertools
import json
import random
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from exactlp import Constraint, Problem, ProblemError, solve  # noqa: E402
from exactlp.cli import main, problem_from_json  # noqa: E402

F = Fraction


def production() -> Problem:
    return Problem(
        objective=[3, 5],
        variable_names=["chairs", "tables"],
        constraints=[
            Constraint([1, 0], "<=", 4, "timber"),
            Constraint([0, 2], "<=", 12, "finishing"),
            Constraint([3, 2], "<=", 18, "labour"),
        ],
    )


class TestOptimalSolutions(unittest.TestCase):
    def test_production_planning(self):
        sol = solve(production())
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.objective, F(36))
        self.assertEqual(sol.values, (F(2), F(6)))
        self.assertEqual(sol.duals, (F(0), F(3, 2), F(1)))
        self.assertEqual(sol.slacks, (F(2), F(0), F(0)))

    def test_diet_minimisation_with_surplus_constraints(self):
        sol = solve(
            Problem(
                objective=[2, 3],
                maximize=False,
                constraints=[
                    Constraint([1, 1], ">=", 4),
                    Constraint([1, 3], ">=", 6),
                ],
            )
        )
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.objective, F(9))
        self.assertEqual(sol.values, (F(3), F(1)))
        self.assertEqual(sol.duals, (F(3, 2), F(1, 2)))

    def test_exact_fractional_optimum(self):
        sol = solve(Problem([1], [Constraint([3], "=", 1)]))
        self.assertEqual(sol.objective, F(1, 3))
        self.assertEqual(sol.values, (F(1, 3),))
        self.assertEqual(sol.duals, (F(1, 3),))

    def test_decimal_inputs_are_exact(self):
        # 0.1 must mean 1/10, so x <= 0.3 / 0.1 is exactly 3, not 2.999...
        sol = solve(Problem([1], [Constraint([0.1], "<=", 0.3)]))
        self.assertEqual(sol.objective, F(3))

    def test_string_ratio_coefficients(self):
        sol = solve(Problem(["3/2"], [Constraint(["1/2"], "<=", "5/2")]))
        self.assertEqual(sol.values, (F(5),))
        self.assertEqual(sol.objective, F(15, 2))

    def test_equality_and_inequality_mix(self):
        sol = solve(
            Problem(
                [1, 2],
                [Constraint([1, 1], "=", 10), Constraint([1, 0], "<=", 3)],
            )
        )
        self.assertEqual(sol.values, (F(0), F(10)))
        self.assertEqual(sol.objective, F(20))

    def test_redundant_equality_rows_are_dropped(self):
        sol = solve(
            Problem(
                [1, 0],
                [Constraint([1, 1], "=", 4), Constraint([2, 2], "=", 8)],
            )
        )
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.values, (F(4), F(0)))
        self.assertEqual(sol.objective, F(4))

    def test_negative_rhs_row_flip_and_shadow_price_sign(self):
        # -x >= -4 means x <= 4.  Raising the rhs (-4 -> -3) tightens the
        # bound to x <= 3, so the shadow price must be exactly -1.
        sol = solve(Problem([1], [Constraint([-1], ">=", -4)]))
        self.assertEqual(sol.values, (F(4),))
        self.assertEqual(sol.duals, (F(-1),))
        self.assertEqual(sol.slacks, (F(0),))

    def test_free_variable_can_go_negative(self):
        sol = solve(
            Problem(
                [1],
                [Constraint([1], "<=", -2)],
                variable_names=["x"],
                free_variables=["x"],
            )
        )
        self.assertEqual(sol.values, (F(-2),))
        self.assertEqual(sol.objective, F(-2))

    def test_free_variable_minimisation(self):
        sol = solve(
            Problem(
                [1, 1],
                [Constraint([1, -1], "=", 3)],
                maximize=False,
                variable_names=["x", "y"],
                free_variables=[0, 1],
            )
        )
        # x - y = 3 with both free: x + y is unbounded below... unless the
        # solver says so.  (This guards the free-variable expansion.)
        self.assertEqual(sol.status, "unbounded")

    def test_no_constraints_negative_objective(self):
        sol = solve(Problem([-2, -1]))
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.objective, F(0))
        self.assertEqual(sol.values, (F(0), F(0)))

    def test_zero_objective(self):
        sol = solve(Problem([0, 0], [Constraint([1, 1], "<=", 5)]))
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.objective, F(0))

    def test_beale_degenerate_example_does_not_cycle(self):
        # Beale's 1955 example cycles forever under the largest-coefficient
        # pivot rule; Bland's rule must terminate at the known optimum 1/20.
        sol = solve(
            Problem(
                ["3/4", -150, "1/50", -6],
                [
                    Constraint(["1/4", -60, "-1/25", 9], "<=", 0),
                    Constraint(["1/2", -90, "-1/50", 3], "<=", 0),
                    Constraint([0, 0, 1, 0], "<=", 1),
                ],
            )
        )
        self.assertEqual(sol.status, "optimal")
        self.assertEqual(sol.objective, F(1, 20))
        self.assertEqual(sol.values, (F(1, 25), F(0), F(1), F(0)))

    def test_strong_duality_and_complementary_slackness(self):
        for problem in (production(),):
            sol = solve(problem)
            dual_objective = sum(
                F(c.rhs) * sol.duals[i]
                for i, c in enumerate(problem.constraints)
            )
            self.assertEqual(dual_objective, sol.objective)
            for slack, dual in zip(sol.slacks, sol.duals):
                self.assertEqual(slack * dual, F(0))

    def test_shadow_price_predicts_objective_change(self):
        # Labour shadow price is 1: one more labour hour (18 -> 19) must
        # raise the optimum by exactly 1 while the basis stays optimal.
        problem = production()
        relaxed = Problem(
            objective=problem.objective,
            variable_names=problem.variable_names,
            constraints=[
                problem.constraints[0],
                problem.constraints[1],
                Constraint([3, 2], "<=", 19, "labour"),
            ],
        )
        self.assertEqual(solve(relaxed).objective, F(37))

    def test_trace_records_pivots(self):
        sol = solve(production())
        self.assertTrue(sol.trace)
        self.assertEqual(sol.iterations, 3)


class TestInfeasibleAndUnbounded(unittest.TestCase):
    def test_infeasible(self):
        sol = solve(
            Problem([1], [Constraint([1], "<=", 1), Constraint([1], ">=", 3)])
        )
        self.assertEqual(sol.status, "infeasible")
        self.assertIsNone(sol.objective)

    def test_infeasible_equalities(self):
        sol = solve(
            Problem(
                [1, 1],
                [Constraint([1, 1], "=", 2), Constraint([1, 1], "=", 5)],
            )
        )
        self.assertEqual(sol.status, "infeasible")

    def test_unbounded_with_verifiable_ray(self):
        problem = Problem(
            [1, 1],
            [Constraint([1, -1], "<=", 5)],
            variable_names=["x", "y"],
        )
        sol = solve(problem)
        self.assertEqual(sol.status, "unbounded")
        self.assertTrue(sol.ray)
        # The ray must be feasible (A.ray <= 0 for a <= row, ray >= 0)
        # and strictly improving.
        self.assertGreater(sum(sol.ray), 0)
        self.assertTrue(all(v >= 0 for v in sol.ray))
        self.assertLessEqual(sol.ray[0] - sol.ray[1], 0)

    def test_unbounded_no_constraints(self):
        sol = solve(Problem([1, -1]))
        self.assertEqual(sol.status, "unbounded")
        self.assertEqual(sol.ray, (F(1), F(0)))


def _solve_square(matrix, vector):
    """Exact Gaussian elimination; returns None for a singular system."""
    m = len(vector)
    aug = [list(matrix[i]) + [vector[i]] for i in range(m)]
    for col in range(m):
        pivot = next((r for r in range(col, m) if aug[r][col] != 0), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(m):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v - factor * p for v, p in zip(aug[r], aug[col])]
    return [aug[i][m] for i in range(m)]


def _brute_force_optimum(objective, constraints):
    """Best objective over all vertices of {x >= 0, A x <= b} (bounded)."""
    n = len(objective)
    planes = [([F(a) for a in c.coefficients], F(c.rhs)) for c in constraints]
    for i in range(n):  # x_i = 0 planes
        row = [F(0)] * n
        row[i] = F(1)
        planes.append((row, F(0)))
    best = None
    for combo in itertools.combinations(range(len(planes)), n):
        point = _solve_square(
            [planes[i][0] for i in combo], [planes[i][1] for i in combo]
        )
        if point is None or any(v < 0 for v in point):
            continue
        if any(
            sum(F(a) * point[j] for j, a in enumerate(c.coefficients)) > F(c.rhs)
            for c in constraints
        ):
            continue
        value = sum(F(objective[j]) * point[j] for j in range(n))
        if best is None or value > best:
            best = value
    return best


class TestAgainstBruteForce(unittest.TestCase):
    def test_random_bounded_problems_match_vertex_enumeration(self):
        rng = random.Random(20261218)
        for trial in range(40):
            n, m = 3, 5
            objective = [rng.randint(-3, 6) for _ in range(n)]
            constraints = [
                Constraint(
                    [rng.randint(-2, 5) for _ in range(n)],
                    "<=",
                    rng.randint(1, 20),
                )
                for _ in range(m)
            ]
            # Box bounds keep every instance bounded; origin keeps it feasible.
            for i in range(n):
                row = [0] * n
                row[i] = 1
                constraints.append(Constraint(row, "<=", 10))
            problem = Problem(objective, constraints)
            sol = solve(problem)
            self.assertEqual(sol.status, "optimal", f"trial {trial}")
            self.assertEqual(
                sol.objective,
                _brute_force_optimum(objective, constraints),
                f"trial {trial}",
            )
            # The returned point itself must be feasible and attain it.
            self.assertTrue(all(v >= 0 for v in sol.values))
            for c in constraints:
                lhs = sum(F(a) * sol.values[j] for j, a in enumerate(c.coefficients))
                self.assertLessEqual(lhs, F(c.rhs))


class TestValidation(unittest.TestCase):
    def test_empty_objective(self):
        with self.assertRaises(ProblemError):
            solve(Problem([]))

    def test_coefficient_count_mismatch(self):
        with self.assertRaises(ProblemError):
            solve(Problem([1, 2], [Constraint([1], "<=", 1)]))

    def test_bad_sense(self):
        with self.assertRaises(ProblemError):
            solve(Problem([1], [Constraint([1], "<", 1)]))

    def test_duplicate_variable_names(self):
        with self.assertRaises(ProblemError):
            solve(Problem([1, 2], variable_names=["x", "x"]))

    def test_unknown_free_variable(self):
        with self.assertRaises(ProblemError):
            solve(Problem([1], variable_names=["x"], free_variables=["y"]))

    def test_boolean_and_non_finite_rejected(self):
        with self.assertRaises(ProblemError):
            solve(Problem([True]))
        with self.assertRaises(ProblemError):
            solve(Problem([float("nan")]))
        with self.assertRaises(ProblemError):
            solve(Problem([float("inf")]))

    def test_size_caps(self):
        with self.assertRaises(ProblemError):
            solve(Problem([1] * 121))


class TestCli(unittest.TestCase):
    def run_cli(self, argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        old_stdin = sys.stdin
        sys.stdin = io.StringIO(stdin)
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        finally:
            sys.stdin = old_stdin
        return code, out.getvalue(), err.getvalue()

    def test_demo(self):
        code, out, _ = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("objective: 36", out)
        self.assertIn("chairs = 2", out)

    def test_solve_stdin_json_output(self):
        doc = json.dumps(
            {
                "sense": "max",
                "objective": {"x": 1},
                "constraints": [
                    {"coefficients": {"x": 3}, "sense": "=", "rhs": 1}
                ],
            }
        )
        code, out, _ = self.run_cli(["solve", "-", "--json"], stdin=doc)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["objective"], "1/3")
        self.assertEqual(payload["values"], {"x": "1/3"})
        self.assertTrue(payload["constraints"][0]["binding"])

    def test_list_form_problem(self):
        problem, _ = problem_from_json(
            {
                "variables": ["x", "y"],
                "objective": [1, 1],
                "constraints": [
                    {"coefficients": [1, 2], "sense": "<=", "rhs": 4}
                ],
            }
        )
        self.assertEqual(solve(problem).objective, F(4))

    def test_infeasible_exit_code(self):
        doc = json.dumps(
            {
                "objective": {"x": 1},
                "constraints": [
                    {"coefficients": {"x": 1}, "sense": "<=", "rhs": 1},
                    {"coefficients": {"x": 1}, "sense": ">=", "rhs": 3},
                ],
            }
        )
        code, out, _ = self.run_cli(["solve", "-"], stdin=doc)
        self.assertEqual(code, 2)
        self.assertIn("infeasible", out)

    def test_unbounded_exit_code(self):
        doc = json.dumps({"objective": {"x": 1}, "constraints": []})
        code, out, _ = self.run_cli(["solve", "-"], stdin=doc)
        self.assertEqual(code, 3)
        self.assertIn("unbounded", out)

    def test_bad_input_exit_code(self):
        code, _, err = self.run_cli(["solve", "-"], stdin="{not json")
        self.assertEqual(code, 1)
        self.assertIn("error:", err)

    def test_unknown_variable_in_constraint(self):
        doc = json.dumps(
            {
                "objective": {"x": 1},
                "constraints": [
                    {"coefficients": {"z": 1}, "sense": "<=", "rhs": 1}
                ],
            }
        )
        code, _, err = self.run_cli(["solve", "-"], stdin=doc)
        self.assertEqual(code, 1)
        self.assertIn("unknown variable", err)

    def test_example_files(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        for name, expected in (
            ("production.json", "36"),
            ("diet.json", "9"),
            ("blending.json", "1/3"),
        ):
            code, out, _ = self.run_cli(
                ["solve", str(examples / name), "--json"]
            )
            self.assertEqual(code, 0, name)
            self.assertEqual(json.loads(out)["objective"], expected, name)


if __name__ == "__main__":
    unittest.main()
