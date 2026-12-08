"""
Запуск метода на тестовой функции с выводом аргументов, значения функции,
числа вычислений и затраченного времени.

    python run.py --func rastrigin --seed 1
    python run.py --func rastrigin --runs 30          # серия запусков со статистикой
"""
import argparse
import json
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from functions import get_function
from optimizer import optimize


class BudgetExceeded(BaseException):
    pass


class CountedF:
    """Внешний счётчик вычислений (так же устроен счётчик на битве)."""

    def __init__(self, tf, max_nfe):
        self.tf, self.max_nfe, self.nfe = tf, max_nfe, 0

    def __call__(self, x):
        if self.nfe >= self.max_nfe:
            raise BudgetExceeded("Превышен бюджет вычислений")
        if not np.all((x >= self.tf.lower) & (x <= self.tf.upper)):
            raise ValueError("Попытка вычисления за границей области")
        self.nfe += 1
        return self.tf(x)


def run_once(tf, seed, nfe, mode="hybrid"):
    cf = CountedF(tf, nfe)
    kw = {"constraints": list(tf.constraints)} if tf.constraints else {}
    t0 = time.perf_counter()
    res = optimize(cf, list(tf.bounds), max_nfe=nfe, seed=seed, mode=mode, **kw)
    elapsed = time.perf_counter() - t0
    x = np.asarray(res["x"], dtype=float)
    if x.shape != (2,) or not np.all((x >= tf.lower) & (x <= tf.upper)):
        raise ValueError("Оптимизатор вернул точку вне области")
    fx = tf(x)
    if res["nfe"] != cf.nfe or not np.isclose(res["f"], fx, rtol=1e-12, atol=1e-15):
        raise ArithmeticError("Результат не совпал с внешней проверкой")
    return {"func": tf.name, "seed": seed, "x1": float(x[0]), "x2": float(x[1]), "f": fx,
            "e": tf.error(fx), "success": bool(tf.error(fx) <= tf.eps and tf.is_feasible(x)),
            "nfe": cf.nfe, "time_s": elapsed, "mutation_nfe": res["mutation_nfe"]}, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="easom")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=10_000)
    ap.add_argument("--runs", type=int, default=1, help="число запусков с зёрнами seed..seed+runs-1")
    a = ap.parse_args()
    if a.runs < 1 or a.nfe < 1:
        ap.error("--runs и --nfe должны быть положительными")
    tf = get_function(a.func)

    run_once(tf, a.seed, a.nfe)
    rows = []
    for s in range(a.seed, a.seed + a.runs):
        out, _ = run_once(tf, s, a.nfe)
        rows.append(out)
        print(f"seed={s:<3} x* = ({out['x1']:.6f}, {out['x2']:.6f})  f(x*) = {out['f']:.10g}  "
              f"NFE = {out['nfe']}  время = {out['time_s']:.4f} с  {'успех' if out['success'] else ''}")
    if a.runs == 1:
        print("JSON:", json.dumps(rows[0], ensure_ascii=False))
    else:
        f = np.array([r["f"] for r in rows])
        t = np.array([r["time_s"] for r in rows])
        print(f"\n{tf.title}: f* = {tf.f_star:.10g}")
        print(f"лучшее {f.min():.10g} | медиана {np.median(f):.10g} | худшее {f.max():.10g}")
        print(f"доля успехов {np.mean([r['success'] for r in rows]):.2f} | "
              f"время: среднее {t.mean():.4f} с, медиана {np.median(t):.4f} с")
        print("| Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
        print("|---|---|---|---|---|---|")
        print(f"| {f.min():.6g} | {np.median(f):.6g} | {f.max():.6g} | "
              f"{np.mean([r['success'] for r in rows]):.2f} | {t.mean():.4f} | "
              f"{np.mean([r['nfe'] for r in rows]):.0f} |")
