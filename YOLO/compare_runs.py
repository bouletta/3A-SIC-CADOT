"""Compare the two CADOT validation exports with the Python standard library."""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read_run(directory: Path) -> dict[str, float]:
    with (directory / "per_class_metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {row["class_name"]: float(row["AP50_95"]) for row in rows}
    if not scores or len(scores) != len(rows):
        raise ValueError(f"Missing or duplicate classes in {directory}")
    with (directory / "overall_metrics.csv").open(encoding="utf-8") as stream:
        (overall,) = csv.DictReader(stream)
    if not isclose(mean(scores.values()), float(overall["mAP50_95"]), abs_tol=1e-6):
        raise ValueError(f"Class average disagrees with mAP in {directory}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=ROOT / "runs_eval/yolov8s_test_api"
    )
    parser.add_argument(
        "--augmented", type=Path, default=ROOT / "runs_eval_augmented/yolov8s_test_api"
    )
    args = parser.parse_args()
    base, aug = read_run(args.baseline), read_run(args.augmented)
    if base.keys() != aug.keys():
        raise ValueError("The two runs cover different classes.")

    print(f"{'AP50:95':<20} {'Base':>8} {'Augmented':>10} {'Change (pp)':>12}")
    for label in sorted(base, key=lambda name: aug[name] - base[name], reverse=True):
        print(
            f"{label:<20} {base[label]:8.3f} {aug[label]:10.3f} "
            f"{100 * (aug[label] - base[label]):+12.2f}"
        )
    before, after = mean(base.values()), mean(aug.values())
    print(f"{'mAP':<20} {before:8.3f} {after:10.3f} {100 * (after - before):+12.2f}")


if __name__ == "__main__":
    main()
