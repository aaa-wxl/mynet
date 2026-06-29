import argparse
import json
import math
from pathlib import Path


DEFAULT_METRICS = (
    "test_accuracy",
    "test_macro_f1",
    "test_balanced_accuracy",
    "test_cohen_kappa",
    "test_mae",
    "test_rmse",
    "test_pearson",
    "test_loss",
    "best_epoch",
)


def _read_last_metrics(run_dir):
    jsonl_path = run_dir / "metrics.jsonl"
    if not jsonl_path.exists():
        return None
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return None
    return rows[-1]


def _mean(values):
    return sum(values) / len(values)


def _std(values):
    if len(values) <= 1:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def summarize_runs(run_root, prefix, folds, metrics=DEFAULT_METRICS):
    run_root = Path(run_root)
    fold_rows = []
    missing = []
    for fold in folds:
        run_name = f"{prefix}{fold}"
        row = _read_last_metrics(run_root / run_name)
        if row is None:
            missing.append(run_name)
            continue
        fold_rows.append(row)

    summary = {"found": len(fold_rows), "missing": missing, "metrics": {}}
    for metric in metrics:
        values = [float(row[metric]) for row in fold_rows if metric in row and isinstance(row[metric], (int, float))]
        if values:
            summary["metrics"][metric] = {
                "mean": _mean(values),
                "std": _std(values),
                "n": len(values),
                "values": values,
            }
    return summary


def print_summary(summary):
    print(f"Found folds: {summary['found']}")
    if summary["missing"]:
        print("Missing runs:")
        for run_name in summary["missing"]:
            print(f"  {run_name}")
        print()
    print(f"{'metric':28} {'mean':>12} {'std':>12} {'n':>4}  values")
    print("-" * 80)
    for metric, stats in summary["metrics"].items():
        values = ", ".join(f"{value:.6f}" for value in stats["values"])
        print(f"{metric:28} {stats['mean']:12.6f} {stats['std']:12.6f} {stats['n']:4d}  {values}")


def main():
    parser = argparse.ArgumentParser(description="Summarize HMS-TENet reproduction folds.")
    parser.add_argument("--run-root", default="runs")
    parser.add_argument("--prefix", default="hmstenet_original_f")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    print_summary(summarize_runs(args.run_root, args.prefix, args.folds))


if __name__ == "__main__":
    main()
