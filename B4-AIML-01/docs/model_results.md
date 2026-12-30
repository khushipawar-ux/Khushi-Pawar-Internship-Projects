# Model Results — InsureClaim Vision (`B4-AIML-01`)

> Metrics are populated from JSON reports written under `ml/reports/` after Colab/Kaggle GPU runs (`ml/colab_train_segmentation.ipynb`). Local machine is CPU-only (`torch 2.15.0+cpu`), so segmentation weights are trained on Colab/Kaggle GPU.

## 1. Segmentation Models (Section 4.1)

Target: Damage `mask mAP@50 >= 0.50` on `CarDD` test split.

| Task | Model | Img Size | Split | Box mAP@50 | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50-95 | Mean / p95 Latency (ms) | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Damage (`CarDD`) | `yolov8n-seg` | 640 | test | _pending GPU run_ | — | — | — | — | — | Ready to run |
| Damage (`CarDD`) | `yolov8s-seg` | 800 | test | _pending GPU run_ | — | — | — | — | — | Ready to run |
| Vehicle Parts (`Carparts-Seg`) | `yolov8n-seg` (`fliplr=0.0`) | 640 | test | _pending GPU run_ | — | — | — | — | — | Ready to run |

### Per-Class Damage Mask AP@50 (`CarDD`)

| Class | Polygons (Train/Val/Test Total) | `yolov8n-seg` AP@50 | `yolov8s-seg` AP@50 | Notes |
|---|---|---|---|---|
| `dent` | 2,543 | — | — | — |
| `scratch` | 3,590 | — | — | Thin surface features; test higher `imgsz=800` if weak |
| `crack` | 898 | — | — | Thin linear features |
| `glass shatter` | 680 | — | — | — |
| `lamp broken` | 704 | — | — | — |
| `tire flat` | 319 | — | — | Smallest class count |
