"""Evaluate a YOLO checkpoint on the labelled CADOT split."""

import argparse
import csv
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_metrics(metrics: Any, names: dict[int, str], output: Path) -> None:
    box = metrics.box
    if not len(box.ap_class_index):
        raise ValueError("No labelled classes found. Check the split and annotations.")

    overall = {
        "mAP50": float(box.map50),
        "mAP75": float(box.map75),
        "mAP50_95": float(box.map),
        "mean_precision": float(box.mp),
        "mean_recall": float(box.mr),
    }
    scores, thresholds = [], []
    # Ultralytics stores rows for represented classes only, in ap_class_index order.
    for row, class_id in enumerate(box.ap_class_index):
        identity = {"class_id": int(class_id), "class_name": names[int(class_id)]}
        scores.append(
            {
                **identity,
                "AP50_95": float(box.ap[row]),
                "precision": float(box.p[row]),
                "recall": float(box.r[row]),
                "F1": float(box.f1[row]),
            }
        )
        thresholds.append(
            {
                **identity,
                "AP50": float(box.all_ap[row, 0]),
                "AP75": float(box.all_ap[row, 5]),
            }
        )

    scores.sort(key=lambda item: item["AP50_95"], reverse=True)
    write_csv(output / "overall_metrics.csv", [overall])
    write_csv(output / "per_class_metrics.csv", scores)
    write_csv(output / "per_class_ap50_ap75.csv", thresholds)
    print(f"mAP50:95 = {box.map:.4f}  |  {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "cadot.yaml")
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "runs_cadot/yolov8s_800_baseline/weights/best.pt",
    )
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "local_eval/baseline")
    args = parser.parse_args()
    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose an unused --output directory. Already exists: {output}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    output.mkdir(parents=True)
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=800,
        device=args.device,
        plots=True,
        save_json=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
    )
    export_metrics(metrics, model.names, output)


if __name__ == "__main__":
    main()
