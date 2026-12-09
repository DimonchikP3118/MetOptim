import copy
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest

from app.src.main import main
from app.src.methods import broken_lines, optimize
from app.src.model import parse_problem


DATA = Path(__file__).resolve().parents[1] / "data"


def independent_reference(data, criterion):
    """Перебор префиксов и тернарный поиск на каждом выпуклом отрезке."""
    capacities = [v / 60 for v in data["daily_minutes"]]
    subjects = data["subjects"]
    k = subjects[0]["deadline_day"] - 1
    step = data["step_minutes"]
    total = sum(capacities)
    prefixes = [range(int(minutes) // step + 1) for minutes in data["daily_minutes"][:k]]
    best = math.inf
    for prefix in itertools.product(*prefixes):
        x = [v * step / 60 for v in prefix]
        a = sum(x)
        lo = max(0, subjects[0]["min_minutes"] / 60 - a)
        hi = min(capacities[k], total - a - subjects[1]["min_minutes"] / 60)
        if lo > hi:
            continue

        def loss(u):
            hours = (a + u, total - a - u)
            rows = [
                sum(w * math.exp(-h / s["tau_hours"]) for h, s, w in
                    zip(hours, subjects, row["weights"]))
                for row in data["scenarios"]
            ]
            risk = (sum(row["probability"] * f for row, f in zip(data["scenarios"], rows))
                    if criterion == "expected" else max(rows))
            penalty = sum((2 * h - c) ** 2 for h, c in zip(x + [u], capacities))
            return risk + data["balance_penalty"] * penalty

        original_lo, original_hi = lo, hi
        for _ in range(75):
            first = (2 * lo + hi) / 3
            second = (lo + 2 * hi) / 3
            if loss(first) <= loss(second):
                hi = second
            else:
                lo = first
        best = min(best, loss((lo + hi) / 2), loss(original_lo), loss(original_hi))
    return best


class ExamPlanTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((DATA / "example.json").read_text(encoding="utf-8"))

    def test_symmetric_hand_calculation(self):
        problem = parse_problem(json.loads((DATA / "symmetric.json").read_text(encoding="utf-8")))
        out = optimize(problem, "expected")
        self.assertAlmostEqual(out["objective"], 20 / math.e, places=5)
        self.assertEqual(out["schedule"][0]["hours"], (1, 1))
        self.assertAlmostEqual(out["schedule"][1]["hours"][0], 1, delta=0.01)

    def test_independent_comparison_and_feasibility(self):
        problem = parse_problem(self.data)
        for criterion in ("expected", "worst"):
            with self.subTest(criterion=criterion):
                out = optimize(problem, criterion)
                self.assertTrue(all(out["checks"].values()))
                self.assertAlmostEqual(sum(out["total_hours"]), problem.total_hours)
                self.assertEqual(out["schedule"][-1]["hours"], (0, 3))
                ref = independent_reference(self.data, criterion)
                bounds = out["certificate"]
                self.assertLessEqual(bounds["lower"], ref + 1e-10)
                self.assertLessEqual(ref, bounds["upper"] + 1e-10)
                self.assertTrue(bounds["tolerance_met"])

    def test_lower_envelope_for_nonsmooth_minimum(self):
        result = broken_lines(lambda u: abs(u - 0.37), -1, 2, 1, 1e-6, 40)
        self.assertAlmostEqual(result.x, 0.37, delta=1e-6)
        self.assertLessEqual(result.lower, 0)
        self.assertLessEqual(result.value - result.lower, 1e-6)

    def test_budget_reports_remaining_gap(self):
        self.data["max_evaluations_per_state"] = 2
        out = optimize(parse_problem(self.data), "expected")
        self.assertTrue(all(out["checks"].values()))
        self.assertFalse(out["certificate"]["tolerance_met"])
        self.assertTrue(all(row["evaluations"] <= 2 for row in out["log"]["terminal_details"]))

    def test_infeasible_minimum(self):
        self.data["subjects"][0]["min_minutes"] = 800
        with self.assertRaisesRegex(ValueError, "Допустимого расписания нет"):
            optimize(parse_problem(self.data), "worst")

    def test_invalid_input(self):
        bad_probs = copy.deepcopy(self.data)
        bad_probs["scenarios"][0]["probability"] = 0.9
        bad_step = copy.deepcopy(self.data)
        bad_step["daily_minutes"][0] += 1
        for data, message in ((bad_probs, "Сумма вероятностей"), (bad_step, "кратен шагу")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    parse_problem(data)

    def test_cli_writes_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "result.json"
            self.assertEqual(main([str(DATA / "symmetric.json"), "--output", str(output)]), 0)
            results = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(set(results["plans"]), {"expected", "worst"})
            for result in results["plans"].values():
                self.assertGreater(result["log"]["broken_lines_evaluations"], 0)
                self.assertTrue(all(result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
