from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Subject:
    name: str
    deadline_day: int
    min_minutes: int
    tau_hours: float


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float
    weights: tuple[float, float]


@dataclass(frozen=True)
class Problem:
    subjects: tuple[Subject, Subject]
    daily_minutes: tuple[int, ...]
    step_minutes: int
    balance_penalty: float
    scenarios: tuple[Scenario, ...]
    tolerance: float
    max_evaluations_per_state: int

    @property
    def common_day(self):
        return self.subjects[0].deadline_day

    @property
    def total_hours(self):
        return sum(self.daily_minutes) / 60

    def daily_penalty(self, first, available):
        return self.balance_penalty * (2 * first - available) ** 2

    def scenario_losses(self, first, second):
        decay = tuple(math.exp(-h / s.tau_hours) for h, s in zip((first, second), self.subjects))
        return tuple(w1 * decay[0] + w2 * decay[1] for w1, w2 in (s.weights for s in self.scenarios))

    def losses(self, first, second):
        values = self.scenario_losses(first, second)
        expected = math.fsum(s.probability * v for s, v in zip(self.scenarios, values))
        return expected, max(values)

    def split_bounds(self, previous_first):
        minutes = round(previous_first * 60)
        capacity = self.daily_minutes[self.common_day - 1]
        first_min, second_min = (s.min_minutes for s in self.subjects)
        lo = max(0, first_min - minutes)
        hi = min(capacity, sum(self.daily_minutes) - minutes - second_min)
        return lo / 60, hi / 60

    def split_problem(self, previous_first, criterion, lo, hi):
        capacity = self.daily_minutes[self.common_day - 1] / 60
        total = self.total_hours
        tau1, tau2 = (s.tau_hours for s in self.subjects)

        def objective(u):
            first = previous_first + u
            expected, worst = self.losses(first, total - first)
            return self.daily_penalty(u, capacity) + (expected if criterion == "expected" else worst)

        def slope_bound(scenario):
            w1, w2 = scenario.weights

            def slope(u):
                first = previous_first + u
                return (4 * self.balance_penalty * (2 * u - capacity)
                        - w1 / tau1 * math.exp(-first / tau1)
                        + w2 / tau2 * math.exp(-(total - first) / tau2))

            return max(abs(slope(lo)), abs(slope(hi)))

        bounds = [slope_bound(s) for s in self.scenarios]
        if criterion == "expected":
            lipschitz = math.fsum(s.probability * bound for s, bound in zip(self.scenarios, bounds))
        else:
            lipschitz = max(bounds)
        return objective, lipschitz

    def check_schedule(self, days):
        eps = 1e-8
        nonnegative = len(days) == len(self.daily_minutes) and all(
            math.isfinite(h) and h >= -eps for pair in days for h in pair
        )
        capacity = len(days) == len(self.daily_minutes) and all(
            abs(a + b - m / 60) <= eps for (a, b), m in zip(days, self.daily_minutes)
        )
        deadlines = all(
            abs(h) <= eps for day, pair in enumerate(days, 1)
            for h, subject in zip(pair, self.subjects) if day > subject.deadline_day
        )
        grid = all(
            abs(h - round(h * 60 / self.step_minutes) * self.step_minutes / 60) <= eps
            for pair in days[:self.common_day - 1] for h in pair
        )
        minimums = all(
            math.fsum(pair[i] for pair in days[:s.deadline_day]) >= s.min_minutes / 60 - eps
            for i, s in enumerate(self.subjects)
        )
        return {"A1_nonnegative": nonnegative, "A2_daily_capacity": capacity,
                "A3_deadlines": deadlines, "A4_grid": grid, "A5_minimums": minimums}


def object_fields(data, keys, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label}: нужен объект JSON.")
    if set(data) != set(keys):
        raise ValueError(f"{label}: поля должны быть {'; '.join(keys)}.")


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label}: нужно целое число от {low} до {high}.")
    return value


def number(value, low, high, label):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{label}: нужно конечное число от {low} до {high}.")
    return float(value)


def name(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: нужно непустое название.")
    return value.strip()


def parse_problem(data):
    object_fields(data, ("subjects", "daily_minutes", "step_minutes", "balance_penalty",
                         "scenarios", "tolerance", "max_evaluations_per_state"), "Входные данные")
    minute_rows = data["daily_minutes"]
    if not isinstance(minute_rows, list) or not 2 <= len(minute_rows) <= 31:
        raise ValueError("daily_minutes: нужен список из 2–31 дневного запаса.")
    daily = tuple(integer(value, 0, 1440, f"День {d}")
                  for d, value in enumerate(minute_rows, 1))
    step = integer(data["step_minutes"], 5, 1440, "Шаг расписания")
    subject_rows = data["subjects"]
    if not isinstance(subject_rows, list) or len(subject_rows) != 2:
        raise ValueError("subjects: нужно ровно два предмета.")
    subjects = []
    for row in subject_rows:
        object_fields(row, ("name", "deadline_day", "min_minutes", "tau_hours"), "Предмет")
        subjects.append(Subject(name(row["name"], "Предмет"),
                                integer(row["deadline_day"], 1, len(daily), "Срок экзамена"),
                                integer(row["min_minutes"], 0, 44640, "Минимум подготовки"),
                                number(row["tau_hours"], 0.01, 1000, "Масштаб насыщения")))
    first, second = subjects
    if first.name == second.name:
        raise ValueError("Названия предметов должны различаться.")
    if not first.deadline_day < second.deadline_day == len(daily):
        raise ValueError("Предметы задаются по срокам. Второй экзамен завершает горизонт.")
    if any(m % step for m in daily[:first.deadline_day - 1]):
        raise ValueError("До последнего общего дня дневной запас должен быть кратен шагу.")

    scenario_rows = data["scenarios"]
    if not isinstance(scenario_rows, list) or not scenario_rows:
        raise ValueError("scenarios: нужен хотя бы один сценарий.")
    scenarios = []
    for row in scenario_rows:
        object_fields(row, ("name", "probability", "weights"), "Сценарий")
        if not isinstance(row["weights"], list) or len(row["weights"]) != 2:
            raise ValueError("Для сценария нужны два веса потерь.")
        scenarios.append(Scenario(name(row["name"], "Сценарий"),
                                  number(row["probability"], 1e-12, 1, "Вероятность"),
                                  tuple(number(w, 1e-8, 1e6, "Вес потерь") for w in row["weights"])))
    if len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("Названия сценариев должны различаться.")
    total_p = math.fsum(s.probability for s in scenarios)
    if abs(total_p - 1) > 1e-10:
        raise ValueError("Сумма вероятностей сценариев должна равняться 1.")
    scenarios = tuple(Scenario(s.name, s.probability / total_p, s.weights) for s in scenarios)
    return Problem(tuple(subjects), daily, step,
                   number(data["balance_penalty"], 0, 10000, "Штраф за дисбаланс"),
                   scenarios, number(data["tolerance"], 1e-9, 1, "Точность"),
                   integer(data["max_evaluations_per_state"], 2, 100000, "Лимит оценок на состояние"))
