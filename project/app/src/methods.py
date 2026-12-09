from dataclasses import dataclass
import heapq
import math
import time


@dataclass(frozen=True)
class IntervalResult:
    x: float
    value: float
    lower: float
    evaluations: int
    trace: list


def broken_lines(f, lo, hi, lipschitz, tolerance, budget):
    if not lo <= hi or not lipschitz >= 0 or budget < 2 or tolerance <= 0:
        raise ValueError("Неверные параметры метода ломаных.")
    fa = f(lo)
    if lo == hi:
        return IntervalResult(lo, fa, fa, 1, [(1, fa, fa)])
    fb = f(hi)
    best_f, best_x = min((fa, lo), (fb, hi))
    count = 2
    if lipschitz == 0:
        if fa != fb:
            raise ValueError("Нулевая константа Липшица противоречит значениям.")
        return IntervalResult(best_x, best_f, best_f, count, [(count, best_f, best_f)])

    queue = []
    lipschitz *= 1 + 1e-14

    def add(a, va, b, vb, parent_lower=-math.inf):
        length = b - a
        delta = vb - va
        distance = min(length, max(0.0, (length - delta / lipschitz) / 2))
        estimated = va - lipschitz * distance
        slack = 32 * math.ulp(max(abs(va), abs(vb), lipschitz * length, 1.0))
        lower = min(va, vb, max(parent_lower, estimated - slack))
        heapq.heappush(queue, (lower, a, va, b, vb, a + distance))

    add(lo, fa, hi, fb)
    trace = [(count, best_f, min(best_f, queue[0][0]))]
    while count < budget and best_f - queue[0][0] > tolerance:
        lower, a, va, b, vb, x = heapq.heappop(queue)
        if not a < x < b:
            x = a + (b - a) / 2
        if not a < x < b:
            heapq.heappush(queue, (lower, a, va, b, vb, x))
            break
        fx = f(x)
        count += 1
        best_f, best_x = min((best_f, best_x), (fx, x))
        add(a, va, x, fx, lower)
        add(x, fx, b, vb, lower)
        trace.append((count, best_f, min(best_f, queue[0][0])))
    return IntervalResult(best_x, best_f, min(best_f, queue[0][0]), count, trace)


def bellman_prefix(problem):
    table = {0: 0.0}
    parents = []
    counts = [1]
    transitions = 0
    step = problem.step_minutes
    for minutes in problem.daily_minutes[:problem.common_day - 1]:
        next_table = {}
        choices = {}
        for state, prefix_cost in table.items():
            for u in range(minutes // step + 1):
                next_state = state + u
                score = prefix_cost + problem.daily_penalty(u * step / 60, minutes / 60)
                transitions += 1
                if score < next_table.get(next_state, math.inf):
                    next_table[next_state] = score
                    choices[next_state] = (state, u)
        table = next_table
        parents.append(choices)
        counts.append(len(table))
    return table, parents, counts, transitions


def optimize(problem, criterion):
    if criterion not in ("expected", "worst"):
        raise ValueError("Критерий должен быть expected или worst.")
    started = time.perf_counter()
    table, parents, counts, transitions = bellman_prefix(problem)
    q = problem.step_minutes
    terminal_rows = []
    best = None
    total_evals = 0
    for state, penalty in sorted(table.items()):
        previous_first = state * q / 60
        lo, hi = problem.split_bounds(previous_first)
        if lo > hi:
            continue
        objective, lipschitz = problem.split_problem(previous_first, criterion, lo, hi)
        result = broken_lines(objective, lo, hi, lipschitz, problem.tolerance,
                              problem.max_evaluations_per_state)
        score = penalty + result.value
        total_evals += result.evaluations
        terminal_rows.append({"prefix_first_hours": previous_first, "prefix_penalty": penalty,
                              "range_hours": [lo, hi], "split_first_hours": result.x,
                              "upper_bound": score, "lower_bound": penalty + result.lower,
                              "evaluations": result.evaluations, "lipschitz": lipschitz})
        if best is None or score < best[0]:
            best = (score, state, result)
    if best is None:
        raise ValueError("Допустимого расписания нет: проверьте часы, минимумы и сроки.")

    score, state, result = best
    best_state = state
    common = problem.common_day
    c = problem.daily_minutes[common - 1] / 60
    days = [(result.x, c - result.x)]
    for minutes, choices in reversed(list(zip(problem.daily_minutes[:common - 1], parents))):
        state, u = choices[state]
        days.append((u * q / 60, (minutes - u * q) / 60))
    days.reverse()
    days.extend((0.0, minutes / 60) for minutes in problem.daily_minutes[common:])
    checks = problem.check_schedule(days)
    if not all(checks.values()):
        raise ArithmeticError("Восстановленное расписание не прошло проверку ограничений.")
    totals = [math.fsum(hours) for hours in zip(*days)]
    penalty = math.fsum(problem.daily_penalty(a, c / 60)
                        for (a, _), c in zip(days[:common], problem.daily_minutes[:common]))
    loss = problem.scenario_losses(*totals)
    expected_loss, worst_loss = problem.losses(*totals)
    objectives = {"expected": expected_loss + penalty, "worst": worst_loss + penalty}
    if not math.isclose(score, objectives[criterion], rel_tol=1e-12, abs_tol=1e-10):
        raise ArithmeticError("Критерий восстановленного расписания не совпал с расчётом.")
    lower = min(score, *(row["lower_bound"] for row in terminal_rows))
    gap = max(0.0, score - lower)
    return {
        "criterion": criterion,
        "schedule": [{"day": i, "hours": pair} for i, pair in enumerate(days, 1)],
        "total_hours": totals,
        "scenario_losses": [{"name": s.name, "probability": s.probability, "exam_loss": v,
                             "total_loss": v + penalty} for s, v in zip(problem.scenarios, loss)],
        "balance_penalty": penalty, "objective": objectives[criterion], "scores": objectives,
        "checks": checks,
        "certificate": {"lower": lower, "upper": score, "gap": gap,
                        "tolerance": problem.tolerance, "tolerance_met": gap <= problem.tolerance},
        "log": {
            "elapsed_seconds": time.perf_counter() - started,
            "bellman_states_by_level": counts, "bellman_transitions": transitions,
            "terminal_states": len(terminal_rows), "skipped_terminal_states": len(table) - len(terminal_rows),
            "broken_lines_evaluations": total_evals, "broken_lines_iterations": total_evals - sum(
                1 if row["range_hours"][0] == row["range_hours"][1] else 2 for row in terminal_rows),
            "chosen_prefix_first_hours": best_state * q / 60,
            "terminal_details": terminal_rows, "selected_trajectory": result.trace,
        },
    }
