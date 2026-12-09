import argparse
from pathlib import Path
import sys

from .methods import optimize
from .storage import load_problem, write_result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Распределение часов на подготовку к двум экзаменам")
    parser.add_argument("input", type=Path, help="входной файл JSON")
    parser.add_argument("--criterion", choices=("both", "expected", "worst"), default="both")
    parser.add_argument("--output", type=Path, default=Path("app/results/result.json"))
    args = parser.parse_args(argv)
    kinds = ("expected", "worst") if args.criterion == "both" else (args.criterion,)
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Для результата нужен путь, отличный от входного файла.")
        problem = load_problem(args.input)
        results = {kind: optimize(problem, kind) for kind in kinds}
        write_result(args.output, {"subjects": [s.name for s in problem.subjects], "plans": results})
    except (OSError, ValueError, ArithmeticError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    names = {"expected": "Матожидание", "worst": "Гарантированный результат"}
    for kind, result in results.items():
        bounds = result["certificate"]
        status = "точность достигнута" if bounds["tolerance_met"] else "точность не подтверждена"
        print(f"{names[kind]}: критерий {result['objective']:.6f}, разрыв {bounds['gap']:.6g}, {status}")
        for day in result["schedule"]:
            first, second = day["hours"]
            print(f"  День {day['day']}: {first:.4f} ч / {second:.4f} ч")
    print(f"Результат и журнал: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
