"""Рисунки и сравнение трёх режимов при одинаковом бюджете."""

import argparse
import json
from pathlib import Path
import platform

from run import run_once

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from functions import get_function


IMG = Path(__file__).resolve().with_name("img")
MODES = {"hybrid": "Гибрид", "pso": "Только PSO", "mutation": "Только мутация"}


def grid(tf, bounds, n=180):
    a, b = np.meshgrid(*(np.linspace(lo, hi, n) for lo, hi in bounds))
    z = np.array([tf(p) for p in np.column_stack((a.ravel(), b.ravel()))])
    return a, b, z.reshape(a.shape)


def save(fig, name):
    fig.savefig(IMG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_surface(tf):
    center = np.asarray(tf.x_star[0])
    radius = 0.035 * (tf.upper - tf.lower)
    local = list(zip(np.maximum(tf.lower, center - radius),
                     np.minimum(tf.upper, center + radius)))
    fig = plt.figure(figsize=(10.5, 4.8), layout="constrained")
    for i, (bounds, title) in enumerate(((tf.bounds, "Вся область"), (local, "Окрестность минимума")), 1):
        x, y, z = grid(tf, bounds, 181 if i == 1 else 100)
        ax = fig.add_subplot(1, 2, i, projection="3d")
        ax.plot_surface(x, y, z, cmap="viridis", rcount=z.shape[0], ccount=z.shape[1], linewidth=0)
        ax.scatter(*center, tf.f_star, color="#e0732b", s=32)
        ax.set(xlabel="x₁", ylabel="x₂", zlabel="f", title=title)
        ax.zaxis.set_major_locator(MaxNLocator(5))
    fig.suptitle(f"Поверхность функции {tf.title}")
    save(fig, "surface.png")


def plot_contour(tf, result):
    x, y, z = grid(tf, tf.bounds, 300)
    trajectory = np.asarray(result["trajectory"])
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.3), sharex=True, sharey=True,
                             layout="constrained")
    error = np.maximum((z - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    for ax, (nfe, name, population) in zip(axes.flat, result["snapshots"]):
        contour = ax.contourf(x, y, np.log10(error), levels=30, cmap="viridis")
        ax.scatter(*population.T, c="#f5a657", edgecolor="black", linewidth=0.25, s=22, alpha=0.87)
        ax.plot(*trajectory.T, color="white", marker="o", markersize=2, linewidth=1)
        ax.plot(*result["x"], marker="x", color="#ec6254", markersize=9, markeredgewidth=2)
        ax.set_title(f"{name.capitalize()} · NFE {nfe}", fontsize=11)
    for ax in list(axes.flat)[len(result["snapshots"]):]:
        ax.set_visible(False)
    fig.colorbar(contour, ax=axes, label="lg нормированной ошибки", shrink=0.87)
    fig.supxlabel("x₁")
    fig.supylabel("x₂")
    fig.suptitle("Оранжевый — рой · белый — путь лучшего решения · × — результат")
    save(fig, "contour.png")


def plot_convergence(tf, result):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    error = np.maximum((np.array(result["history"]) - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    ax.semilogy(np.arange(1, len(error) + 1), error, color="#173c77", lw=1.6, label="Лучшая ошибка")
    seen = set()
    for nfe, name in result["switches"][1:]:
        ax.axvline(nfe, color="#e0732b" if name == "мутация" else "#8190a3",
                   alpha=0.27, lw=0.65, label=f"Переход: {name}" if name not in seen else None)
        seen.add(name)
    ax.axhline(tf.eps, color="#a22931", ls=":", label="Порог успеха")
    ax.set(xlabel="Вычисления целевой функции (NFE)", ylabel="Нормированная ошибка",
           title="Сходимость гибрида")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "convergence.png")


def log_errors(rows):
    return np.log10(np.maximum([row["e"] for row in rows], 1e-12))


def summarize(rows):
    values = np.array([row["f"] for row in rows])
    errors = log_errors(rows)
    times = [row["time_s"] for row in rows]
    return {"best": float(values.min()), "median": float(np.median(values)),
            "worst": float(values.max()), "mean_s": float(np.mean(times)),
            "median_s": float(np.median(times)), "max_s": max(times),
            "successes": sum(row["success"] for row in rows),
            "sr": float(np.mean([row["success"] for row in rows])),
            "log_error_median": float(np.median(errors)),
            "log_error_iqr": float(np.diff(np.percentile(errors, [25, 75]))[0]),
            "mean_nfe": float(np.mean([row["nfe"] for row in rows])),
            "mean_mutation_nfe": float(np.mean([row["mutation_nfe"] for row in rows]))}


def plot_comparison(tf, data, runs):
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    ax.boxplot([log_errors(data[key]) for key in MODES], patch_artist=True,
               boxprops={"facecolor": "#dae6f3"}, medianprops={"color": "#173c77", "linewidth": 2})
    ax.set_xticks(range(1, len(MODES) + 1), MODES.values())
    ax.axhline(np.log10(tf.eps), color="#a22931", ls=":", label="Порог успеха")
    ax.set(ylabel="lg нормированной ошибки", title=f"Сравнение методов · {runs} запусков на метод")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    save(fig, "boxplot.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", default="easom")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--nfe", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", type=Path, help="Сохранить данные эксперимента в JSON")
    args = parser.parse_args()
    if args.runs < 1 or args.nfe < 1:
        parser.error("--runs и --nfe должны быть положительными")
    tf = get_function(args.func)
    data = {}
    for mode in MODES:
        run_once(tf, args.seed, args.nfe, mode)
        data[mode] = []
        for seed in range(args.seed, args.seed + args.runs):
            row, result = run_once(tf, seed, args.nfe, mode)
            data[mode].append(row)
            if mode == "hybrid" and seed == args.seed:
                example, first = result, row

    IMG.mkdir(exist_ok=True)
    plot_surface(tf)
    plot_contour(tf, example)
    plot_convergence(tf, example)
    plot_comparison(tf, data, args.runs)
    summaries = {key: summarize(rows) for key, rows in data.items()}
    for key, summary in summaries.items():
        print(f"{MODES[key]}: {summary['successes']}/{args.runs}, "
              f"медиана lg e = {summary['log_error_median']:.5g}, "
              f"среднее время = {summary['mean_s']:.4f} с")
    if args.json:
        args.json.write_text(json.dumps({
            "function": tf.name, "eps": tf.eps, "budget": args.nfe, "runs": args.runs,
            "environment": {"python": platform.python_version(), "os": platform.platform(),
                            "cpu": platform.processor(), "numpy": np.__version__,
                            "matplotlib": matplotlib.__version__},
            "example": first, "switches": example["switches"], "summaries": summaries, "runs_data": data,
        }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
