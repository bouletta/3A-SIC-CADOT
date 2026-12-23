# CADOT · Object detection in aerial imagery

**Does copy-paste augmentation help detectors find rare objects?** We compared four detector families on 4,628 aerial images with 106,691 annotations across 14 classes. YOLOv8s improved in 11 classes, but Faster R-CNN achieved the best overall result on the original training data.

[Full report (PDF)](Report.pdf) · [Class distribution](Distribution_initial.png) · [YOLO comparison script](YOLO/compare_runs.py) · [DETR predictions](DETR/predictions)

**Team** · Aatae Boulette and Omar Guenoun, IEEE ICIP CADOT Challenge project. My work (Aatae) covered YOLOv8s training and evaluation, the distributed DETR pipeline, and the Deformable DETR configuration and evaluation. This fork includes our [joint report](Report.pdf).

## Results

Mean average precision across IoU thresholds 0.50 to 0.95, from Table 3 of the report. Changes are in percentage points.

| Detector | Original | With copy-paste | Change |
|:--|--:|--:|--:|
| YOLOv8s | 0.292 | **0.311** | +1.9 |
| DETR | 0.172 | **0.193** | +2.1 |
| DETR with repeat factor sampling | **0.198** | 0.196 | −0.2 |
| Deformable DETR | **0.275** | 0.252 | −2.3 |
| Faster R-CNN | **0.319** | 0.307 | −1.2 |

The official test labels were unavailable. All scores use the **official validation images**, called `test` in our local split. The reported runs use different training setups, and we did not estimate variability across seeds. Small differences deserve caution.

## What the average hides

YOLOv8s gained **8.64 points on swimming pools** and **7.04 on ships**. It lost **5.54 on trains**. Basketball courts remained difficult, with AP rising from just 0.016 to 0.022. I would inspect the rare-class labels and repeat the runs before choosing an augmentation policy.

![Aerial image with labelled vehicles on the left and model predictions on the right. The predicted graveyard in the upper left has no matching annotation.](report_problem.png)

The detector gives the graveyard a score of 0.86. Its box has no matching annotation, so the metric counts it as a false positive. Cases like this motivated a closer look at label coverage.

## Check the YOLO results locally

With Python 3.10+ and no extra packages, compare the [original](YOLO/runs_eval/yolov8s_test_api/per_class_metrics.csv) and [augmented](YOLO/runs_eval_augmented/yolov8s_test_api/per_class_metrics.csv) exports. The script matches classes by name, checks each mean against the saved aggregate and prints all 14 changes.

```bash
python YOLO/compare_runs.py
```

```text
AP50:95                  Base  Augmented  Change (pp)
swimming pool           0.283      0.369        +8.64
...
train                   0.079      0.023        -5.54
mAP                     0.292      0.311        +1.89
```

## Run a new evaluation

The dataset is external. Start with CADOT in YOLO format, with `images/{train,valid}` and matching `labels/{train,valid}` directories. From the repository root, in a fresh Python environment, run the following after adjusting the two paths.

```bash
python -m pip install ultralytics==8.3.252
python YOLO/yolo_split.py --src /path/to/cadot --dst /path/to/new-split --seed 42
cp YOLO/cadot.yaml YOLO/cadot.local.yaml
```

Set `path` in `YOLO/cadot.local.yaml` to the absolute path of the new split. Verify the class order and use only trusted checkpoints. The split script holds out 20% of the training images for model selection and copies the official validation images to `test`. The seed makes new splits repeatable. The original training split was unseeded.

```bash
python YOLO/eval_script.py --data YOLO/cadot.local.yaml
python YOLO/eval_script.py --data YOLO/cadot.local.yaml \
  --weights YOLO/runs_cadot_augmented/yolov8s_800_baseline/weights/best.pt \
  --output YOLO/local_eval/augmented
python YOLO/compare_runs.py --baseline YOLO/local_eval/baseline \
  --augmented YOLO/local_eval/augmented
```

Evaluation defaults to CPU at image size 800. Both saved training configurations record size **500**, despite the run directory names. See the [baseline](YOLO/runs_cadot/yolov8s_800_baseline/args.yaml) and [augmented](YOLO/runs_cadot_augmented/yolov8s_800_baseline/args.yaml) configurations. Fresh exports go to new directories so the archived results stay intact.

## Implementation guide

| Question | Source |
|:--|:--|
| How are rare objects pasted into the training images? | [Augmentation](data_augment.py) |
| How does sampling change the examples DETR sees? | [Repeat factors](DETR/compute_repeat_factors.py) and [distributed training](DETR/train.py) |
| What changed for Deformable DETR? | [MMDetection configuration](Deformable_DETR/configs/cadot_deformable_detr.py) |
| How was the strongest baseline trained? | [Faster R-CNN](train_RCNN.py) and [evaluation](evaluate_model_map.py) |

The original OAR launchers and training scripts refer to university cluster paths and model-specific environments. The root `requirements.txt` covers only part of that stack.
