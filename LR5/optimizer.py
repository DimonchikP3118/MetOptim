"""Вариант 15. Рой частиц с гауссовой мутацией застрявших частиц."""
from operator import index

import numpy as np


DEFAULTS = {
    "mode": "hybrid",
    "pop_size": 48,
    "w_start": 0.9,
    "w_end": 0.4,
    "c1": 1.6,
    "c2": 1.6,
    "speed_limit": 0.2,
    "slow_speed": 0.002,
    "stale_steps": 8,
    "mutation_share": 0.25,
    "restart_prob": 0.25,
    "sigma_start": 0.08,
    "sigma_end": 0.00005,
}


class Budget:
    """Считает вызовы функции и хранит лучшее решение, как в шаблоне."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        bounds = np.asarray(bounds, dtype=float)
        if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1])):
            raise ValueError("Нужны две пары конечных возрастающих границ.")
        self.lo, self.hi = bounds.T
        self.width = self.hi - self.lo
        if not np.isfinite(self.width).all():
            raise ValueError("Ширина области должна быть конечной.")
        self.max_nfe = index(max_nfe)
        if self.max_nfe < 1:
            raise ValueError("Бюджет должен быть положительным.")
        self.f = f
        self.constraints = tuple(constraints) if constraints is not None else ()
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots, self.trajectory = [], [], [], []

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def eval(self, x):
        if not self.left:
            raise RuntimeError("Бюджет исчерпан.")
        x = self.clip(x)
        self.nfe += 1
        fx = float(self.f(x))
        constraints = [float(g(x)) for g in self.constraints]
        if not np.isfinite(fx) or not all(np.isfinite(g) for g in constraints):
            self.history.append(self.best_f)
            return np.inf
        violation = sum(max(0.0, g) for g in constraints)
        if violation == 0 and fx < self.best_f:
            self.best_x, self.best_f = x.copy(), fx
            self.trajectory.append(x.copy())
        self.history.append(self.best_f)
        return fx + self.penalty * violation

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, population):
        self.snapshots.append((self.nfe, name, population.copy()))

    def result(self):
        if self.best_x is None:
            raise ValueError("За отведённый бюджет не найдена допустимая точка с конечным f.")
        return {"x": self.best_x, "f": self.best_f, "nfe": self.nfe,
                "history": self.history, "switches": self.switches,
                "snapshots": self.snapshots, "trajectory": self.trajectory}


def mutate(B, rng, parent, p):
    if rng.random() < p["restart_prob"]:
        return rng.uniform(B.lo, B.hi)
    progress = B.nfe / B.max_nfe
    sigma = p["sigma_start"] * (p["sigma_end"] / p["sigma_start"]) ** progress
    return B.clip(parent + rng.normal(size=2) * sigma * B.width)


def mutation_search(B, rng, points, scores, p):
    """Популяционный поиск с мутацией и отбором родитель–потомок."""
    B.stage("мутация")
    init_nfe = B.nfe
    while B.left:
        i = (B.nfe - init_nfe) % len(points)
        parent = points[np.argmin(scores)] if rng.random() < 0.5 else points[i]
        trial = mutate(B, rng, parent, p)
        value = B.eval(trial)
        if value <= scores[i]:
            points[i], scores[i] = trial, value
        if len(B.snapshots) == 1 and B.nfe >= B.max_nfe // 2:
            B.snap("середина", points)


def swarm_search(B, rng, points, scores, p):
    """PSO с короткими блоками мутации для медленных или застрявших частиц."""
    B.stage("PSO")
    speed_cap = p["speed_limit"] * B.width
    velocity = rng.uniform(-speed_cap, speed_cap, size=points.shape)
    personal = points.copy()
    stale = np.zeros(len(points), dtype=int)
    mutation_cap = int(B.max_nfe * p["mutation_share"]) if p["mode"] == "hybrid" else 0
    mutation_nfe = 0
    while B.left:
        progress = B.nfe / B.max_nfe
        inertia = (1 - progress) * p["w_start"] + progress * p["w_end"]
        leader = personal[np.argmin(scores)].copy()
        r1, r2 = rng.random(points.shape), rng.random(points.shape)
        velocity = np.clip(inertia * velocity + p["c1"] * r1 * (personal - points)
                           + p["c2"] * r2 * (leader - points), -speed_cap, speed_cap)
        proposal = points + velocity
        clipped = B.clip(proposal)
        velocity[proposal != clipped] = 0
        for i in range(min(B.left, len(points))):
            points[i] = clipped[i]
            value = B.eval(points[i])
            if value < scores[i]:
                personal[i], scores[i] = points[i], value
                stale[i] = 0
            else:
                stale[i] += 1

        slow = np.max(np.abs(velocity) / B.width, axis=1) < p["slow_speed"]
        stuck = np.flatnonzero(slow | (stale >= p["stale_steps"]))
        count = min(B.left, mutation_cap - mutation_nfe, len(stuck), max(1, len(points) // 3))
        if count:
            if mutation_nfe == 0:
                B.snap("перед первой мутацией", points)
            B.stage("мутация")
            for i in rng.choice(stuck, count, replace=False):
                parent = leader if rng.random() < 0.5 else personal[i]
                points[i] = mutate(B, rng, parent, p)
                velocity[i] = 0
                value = B.eval(points[i])
                if value < scores[i]:
                    personal[i], scores[i] = points[i], value
                stale[i] = 0
            mutation_nfe += count
            if B.left:
                B.stage("PSO")
        if B.nfe >= B.max_nfe // 2 and not any(s[1] == "середина" for s in B.snapshots):
            B.snap("середина", points)
    return mutation_nfe


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    if p["mode"] not in ("hybrid", "pso", "mutation"):
        raise ValueError("Допустимые режимы: hybrid, pso, mutation.")
    if any(not 0 <= p[key] <= 1 for key in ("mutation_share", "restart_prob")):
        raise ValueError("Доли и вероятности должны лежать в [0, 1].")
    if any(not np.isfinite(p[key]) or p[key] <= 0
           for key in ("sigma_start", "sigma_end", "speed_limit", "slow_speed",
                       "w_start", "w_end", "c1", "c2")):
        raise ValueError("Масштабы, пороги и коэффициенты должны быть конечными и положительными.")
    pop_size = index(p["pop_size"])
    if pop_size < 1 or index(p["stale_steps"]) < 1:
        raise ValueError("Размер популяции и порог застоя должны быть положительными.")
    B = Budget(f, bounds, max_nfe, constraints)
    rng = np.random.default_rng(seed)
    points = rng.uniform(B.lo, B.hi, size=(min(pop_size, B.left), 2))
    scores = np.array([B.eval(x) for x in points])
    B.snap("старт", points)
    if p["mode"] == "mutation":
        initial = B.nfe
        mutation_search(B, rng, points, scores, p)
        mutation_nfe = B.nfe - initial
    else:
        mutation_nfe = swarm_search(B, rng, points, scores, p)
    B.snap("конец", points)
    return {**B.result(), "mutation_nfe": mutation_nfe}
