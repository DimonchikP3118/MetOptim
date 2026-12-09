import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


COLORS = ("#22568a", "#ce762f")
TITLES = {"expected": "Матожидание", "worst": "Гарантированный результат"}


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_schedule(subjects, plans, out):
    fig, axs = plt.subplots(1, len(plans), figsize=(10, 4), sharey=True, squeeze=False,
                            layout="constrained")
    for ax, (kind, result) in zip(axs[0], plans.items()):
        days = [row["day"] for row in result["schedule"]]
        first, second = zip(*(row["hours"] for row in result["schedule"]))
        ax.bar(days, first, label=subjects[0], color=COLORS[0])
        ax.bar(days, second, bottom=first, label=subjects[1], color=COLORS[1])
        ax.set(xticks=days, xlabel="День", title=TITLES[kind])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    axs[0, 0].set_ylabel("Часы подготовки")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    save(fig, out / "schedule.png")


def plot_convergence(plans, out):
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for color, (kind, result) in zip(COLORS, plans.items()):
        nfe, upper, lower = zip(*result["log"]["selected_trajectory"])
        ax.semilogy(nfe, [max(u - l, 1e-14) for u, l in zip(upper, lower)],
                    color=color, label=TITLES[kind])
    tolerance = next(iter(plans.values()))["certificate"]["tolerance"]
    ax.axhline(tolerance, color="#555555", linestyle="--", label="Требуемая точность")
    ax.set(xlabel="Оценки функции на выбранном отрезке", ylabel="Разрыв, баллы",
           title="Сходимость метода ломаных")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(which="major", alpha=0.25)
    ax.legend()
    save(fig, out / "convergence.png")


def main():
    parser = argparse.ArgumentParser(description="Рисунки по журналу расчёта")
    parser.add_argument("result", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("app/results/figures"))
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8-sig"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_schedule(result["subjects"], result["plans"], args.output_dir)
    plot_convergence(result["plans"], args.output_dir)


if __name__ == "__main__":
    main()
