# Model Results — InsureClaim Vision (`B4-AIML-01`)

> Metrics are populated from the executed Kaggle GPU run (`ml/colab-train-segmentation.ipynb`) on `2026-12-31`. Local machine is CPU-only (`torch 2.15.0+cpu`), so segmentation weights were trained on Kaggle GPU (`NVIDIA Tesla T4`, 15,360 MiB VRAM, CUDA 13.0, `torch 2.11.0+cu130`, `Ultralytics 8.4.268`, `Python 3.13.16`).

## Environment & Dataset Verification

- **Damage dataset (`cardd_yolo`):** `train`: 2,815 images / 2,815 labels · `val`: 808 images / 808 labels (1,740 instances) · `test`: 374 images / 374 labels (785 instances) · `bad_label_lines`: `0`.
- **Vehicle parts dataset (`carparts-seg.yaml`):** Ultralytics built-in dataset · `val`: 401 images (3,421 instances) · `test`: 276 images (2,361 instances). 22 of 23 classes appear in the val/test splits (`class_id` 18 is absent from both splits).
- **Random seed:** `42` for all training runs.

## 1. Segmentation Models (Section 4.1)

Target: Damage `mask mAP@50 >= 0.50` on `CarDD` test split.

| Task | Model | Img Size | Split | Box mAP@50 | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50-95 | Mean / p95 Latency (ms) | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Damage (`CarDD`) | `yolov8n-seg` | 640 | test | `0.7178` | `0.7524` | `0.6675` | `0.7097` | `0.5274` | `17.19 / 53.90` | Pass (`>= 0.50`) |
| Damage (`CarDD`) | `yolov8s-seg` | 800 | test | `0.7564` | `0.8070` | `0.6835` | `0.7559` | `0.5636` | `31.26 / 56.09` | Pass (`>= 0.50`, selected) |
| Vehicle Parts (`Carparts-Seg`) | `yolov8n-seg` (`fliplr=0.0`) | 640 | test | `0.8271` | `0.8233` | `0.7959` | `0.8253` | `0.6536` | — *(skipped; `6.35 ms` inference)* | Trained & evaluated |

### Training Runs & Validation Split Comparison

| Run | Weights Size | Params / GFLOPs | Epochs | Train Time (h) | `fliplr` | Val Box mAP@50 | Val Mask mAP@50 | Val Mask mAP@50-95 | Test Mask mAP@50 |
|---|---|---|---|---|---|---|---|---|---|
| Damage `yolov8n-seg` (`imgsz=640`, `batch=16`) | 7.0 MB | 3.39M / 11.9 | 50 | 0.428 | 0.5 | `0.7342` | `0.7292` | `0.5592` | `0.7097` |
| Damage `yolov8s-seg` (`imgsz=800`, `batch=8`) | 23.9 MB | 11.78M / 39.9 | 60 | 1.256 | 0.5 | `0.7603` | `0.7508` | `0.5797` | `0.7559` |
| Parts `yolov8n-seg` (`imgsz=640`, `batch=16`) | 7.1 MB | 3.39M / 11.9 | 50 | 0.515 | 0.0 | `0.8893` | `0.8856` | `0.6872` | `0.8253` |

### Per-Class Damage Mask AP@50 (`CarDD` Test Split)

| Class | Polygons (Train/Val/Test Total) | Test Images / Instances | `yolov8n-seg` AP@50 (AP@50-95) | `yolov8s-seg` AP@50 (AP@50-95) | Δ AP@50 | Notes |
|---|---|---|---|---|---|---|
| `dent` | 2,543 | 157 / 236 | `0.6071` (`0.3178`) | `0.6486` (`0.3590`) | `+0.0415` | Solid gain from larger model + higher resolution |
| `scratch` | 3,590 | 183 / 307 | `0.5845` (`0.2850`) | `0.6488` (`0.3151`) | `+0.0643` | Thin surface features improved notably at `imgsz=800` |
| `crack` | 898 | 48 / 70 | `0.3810` (`0.1550`) | `0.4973` (`0.1882`) | `+0.1163` | Biggest gain from `imgsz=800`, still the weakest class |
| `glass shatter` | 680 | 71 / 71 | `0.9916` (`0.8910`) | `0.9832` (`0.9119`) | `-0.0084` | Near-ceiling AP@50; higher mask tightness (AP@50-95 `+0.0209`) |
| `lamp broken` | 704 | 65 / 69 | `0.8197` (`0.6697`) | `0.8593` (`0.7307`) | `+0.0396` | Strong improvement in both AP@50 and AP@50-95 |
| `tire flat` | 319 | 31 / 32 | `0.8746` (`0.8460`) | `0.8984` (`0.8769`) | `+0.0238` | Strong despite smallest class count |

### Latency & Failure Analysis (`eval_segmentation.py`, `CarDD` Test Split)

End-to-end latency was benchmarked on the first 100 test images (`conf=0.25`) on `Tesla T4`. Ultralytics validation pass timings are also recorded for reference.

| Model | Images Benchmarked | End-to-End Mean / p95 (ms) | Val Preprocess / Inference / Postprocess (ms) | Zero-Detection Images | Lowest-Confidence Samples (`max_conf < 0.45`) |
|---|---|---|---|---|---|
| Damage `yolov8n-seg` (`imgsz=640`) | 100 | `17.19 / 53.90` | `0.81 / 4.36 / 1.31` | `2` (`000023.jpg`, `000720.jpg`) | `000811.jpg` (2 dets, `0.3505`), `000088.jpg` (1 det, `0.4494`) |
| Damage `yolov8s-seg` (`imgsz=800`) | 100 | `31.26 / 56.09` | `1.13 / 14.48 / 1.17` | `0` | `000988.jpg` (2 dets, `0.3980`), `000720.jpg` (1 det, `0.4361`), `000015.jpg` (2 dets, `0.4470`) |
| Parts `yolov8n-seg` (`imgsz=640`) | — | — *(skipped — see note)* | `1.33 / 6.35 / 1.52` *(test eval)* | — | — |

> **Why `parts` end-to-end latency is empty:** `eval_segmentation.py --task parts` ran cleanly (Cell 15, `exec=12`), confirming identical test metrics (`mask_map50=0.8253`), but returned `"latency_and_failures": {}` because `data_yaml` was passed as Ultralytics' built-in `"carparts-seg.yaml"` rather than a local file path, so `Path(resolved_data).exists()` returned `False` and skipped `benchmark_latency()`. Passing `--data datasets/carparts-seg/data.yaml` (where the cached images live) enables the 100-image mean/p95 benchmark.

### Per-Class Vehicle Parts Mask Metrics (`Carparts-Seg`, `yolov8n-seg`, `fliplr=0.0`)

Sorted by test `mask_ap50` ascending (22 classes present in val/test splits):

| Class | ID | Test Images / Instances | Test Precision | Test Recall | Test Mask AP@50 | Test Mask AP@50-95 | Val Mask AP@50 |
|---|---|---|---|---|---|---|---|
| `back_light` | 5 | 27 / 33 | `0.2389` | `0.2121` | `0.1468` | `0.0810` | `0.7478` |
| `front_light` | 13 | 35 / 44 | `0.3620` | `0.1364` | `0.1955` | `0.1030` | `0.6261` |
| `back_door` | 1 | 7 / 7 | `0.5332` | `0.7143` | `0.6917` | `0.6385` | `0.7877` |
| `back_right_light` | 7 | 58 / 58 | `0.8059` | `0.5517` | `0.7422` | `0.6101` | `0.9529` |
| `back_bumper` | 0 | 69 / 69 | `0.9708` | `0.6522` | `0.7443` | `0.5836` | `0.9830` |
| `front_door` | 9 | 7 / 7 | `0.8295` | `0.6980` | `0.7493` | `0.6400` | `0.6603` |
| `front_right_door` | 14 | 75 / 75 | `0.7629` | `0.9009` | `0.8379` | `0.6041` | `0.8577` |
| `front_right_light` | 15 | 141 / 141 | `0.8880` | `0.8997` | `0.8803` | `0.6475` | `0.8936` |
| `front_left_door` | 11 | 71 / 71 | `0.7642` | `0.9718` | `0.8911` | `0.6706` | `0.9266` |
| `front_left_light` | 12 | 147 / 147 | `0.8972` | `0.9048` | `0.9017` | `0.6970` | `0.9056` |
| `back_left_light` | 4 | 68 / 68 | `0.9221` | `0.6966` | `0.9027` | `0.7099` | `0.8820` |
| `left_mirror` | 17 | 170 / 170 | `0.8355` | `0.8647` | `0.9078` | `0.6248` | `0.8817` |
| `back_right_door` | 6 | 88 / 88 | `0.9195` | `0.9205` | `0.9305` | `0.7217` | `0.9026` |
| `right_mirror` | 19 | 181 / 181 | `0.9001` | `0.8564` | `0.9307` | `0.6759` | `0.9087` |
| `front_bumper` | 8 | 190 / 190 | `0.9262` | `0.9105` | `0.9372` | `0.7694` | `0.9748` |
| `wheel` | 22 | 223 / 479 | `0.8991` | `0.9186` | `0.9387` | `0.7734` | `0.9376` |
| `back_left_door` | 3 | 92 / 92 | `0.9145` | `0.9295` | `0.9417` | `0.7439` | `0.9680` |
| `tailgate` | 20 | 23 / 23 | `0.9596` | `0.8696` | `0.9512` | `0.6669` | `0.7605` |
| `back_glass` | 2 | 45 / 45 | `0.8597` | `0.9333` | `0.9677` | `0.8170` | `0.9837` |
| `front_glass` | 10 | 177 / 177 | `0.9789` | `0.9831` | `0.9723` | `0.9016` | `0.9960` |
| `hood` | 16 | 172 / 172 | `0.9440` | `1.0000` | `0.9964` | `0.8676` | `0.9563` |
| `trunk` | 21 | 24 / 24 | `1.0000` | `0.9862` | `1.0000` | `0.8325` | `0.9907` |

## 2. Key Takeaways & Next Steps

- **Target exceeded:** Both damage models beat the `mask mAP@50 >= 0.50` target on the `CarDD` test split (`0.7097` for `yolov8n-seg` and `0.7559` for `yolov8s-seg`).
- **Recommended damage model:** `yolov8s-seg` (`imgsz=800`) adds `+0.0462` Mask mAP@50 and `+0.0362` Mask mAP@50-95 over `yolov8n-seg`, eliminates both zero-detection failures (down from `2` to `0` on the 100-image latency sample), and raises `crack` AP@50 by `+0.1163` (`0.3810 → 0.4973`) and `scratch` AP@50 by `+0.0643` (`0.5845 → 0.6488`), while keeping p95 GPU latency nearly flat (`53.90 ms → 56.09 ms`, mean `17.19 ms → 31.26 ms`).
- **Remaining damage weakness:** `crack` still trails the other classes (`0.4973` AP@50, `0.1882` AP@50-95, recall `0.4286`). Future tuning can focus on higher resolution, crack-targeted augmentation, or lower inference confidence thresholds for thin-defect recall.
- **Parts model observation:** Disabling horizontal flips (`fliplr=0.0`) preserved strong left/right separation (`left_mirror` `0.9078` vs `right_mirror` `0.9307`, `front_left_door` `0.8911` vs `front_right_door` `0.8379`). However, generic non-sided light classes (`back_light` `0.1468`, `front_light` `0.1955`) dropped sharply from val (`0.7478` / `0.6261`), unlike the side-specific light classes (`0.7422`–`0.9027`) — worth auditing label taxonomy/ambiguity when mapping damage masks to car parts.
- **Follow-up:** To populate end-to-end mean/p95 latency and failure samples for `parts_yolov8n-seg_img640/weights/best.pt`, resolve Ultralytics' cached dataset YAML path (`--data datasets/carparts-seg/data.yaml`) when running `eval_segmentation.py` (or fall back to `val_res.save_dir` / dataset directory in `eval_segmentation.py`). Also pass distinct `--out-json` filenames for the two damage evals to avoid overwriting `ml/reports/eval_damage_best_test.json`.
