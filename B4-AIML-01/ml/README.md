# B4-AIML-01 — ML Data Preparation Scripts

All raw datasets live under `data/raw/` (git-ignored) and are converted into clean, leak-free training formats under `data/processed/` (also git-ignored).

## Scripts

| Script | Source (`data/raw/`) | Output (`data/processed/`) | What it does |
|---|---|---|---|
| `prepare_cardd.py` | `cardd/CarDD_release/CarDD_COCO/` | `cardd_yolo/` | Converts COCO polygons (6 damage classes) to YOLO segmentation `.txt` + `data.yaml`, keeping official splits while removing exact/pHash near-duplicates across splits. |
| `prepare_carparts_seg.py` | `carparts_seg/carparts-seg.csv` (or `.ndjson`) | `carparts_yolo/` | Extracts 23-class YOLO segmentation `.txt` labels, `data.yaml`, and `image_manifest.csv`. Pass `--download` to fetch the 3,833 images from the Ultralytics CDN URLs. |
| `prepare_damage_classification.py` | `car_damage_severity/data1a/` (or `data3a/`) | `damage_binary/` (or `damage_severity/`) | Verifies image integrity, removes exact & perceptual-hash (`pHash`) duplicates **before** splitting, and builds stratified 70/15/15 `train`/`val`/`test` splits. |
| `build_severity_from_cardd.py` | `cardd/CarDD_release/CarDD_COCO/` | `damage_severity_weak/` | Builds a documented rule-based 3-class (`01-minor`, `02-moderate`, `03-severe`) fallback dataset from CarDD masks if human-labeled `data3a` is unavailable. |
| `prepare_fraud_data.py` | `fraud/fraud_oracle.csv` | `fraud/` | Builds stratified 70/15/15 splits with **public-only** and **synthetic-extended** variants kept strictly separate. |
| `augment_yolo_seg.py` | `data/processed/*_yolo/` | `images/train/`, `labels/train/` | Applies flips (swapping left/right part classes for `parts`), brightness jitter, blur, and small rotations. |
| `train_segmentation.py` | `cardd_yolo` / `carparts_yolo` | `runs/segment/`, `ml/reports/` | Trains `yolov8n-seg` / `yolov8s-seg` (`fliplr=0.0` for parts) and logs overall + per-class mask mAP metrics. |
| `eval_segmentation.py` | Trained `.pt` weights | `ml/reports/` | Evaluates test split per-class mask mAP, mean/p95 latency, and lowest-confidence failure samples. |
| `colab_train_segmentation.ipynb` | Colab / Kaggle GPU | `runs/segment/`, `ml/reports/` | End-to-end GPU notebook to train and benchmark both damage and vehicle part segmentation models. |
| `verify_datasets.py` | `data/processed/` | stdout JSON report | Checks YOLO `data.yaml` + label bounds, verifies zero MD5 overlap across classification splits, and checks fraud split counts/nulls. |

## Usage

```powershell
# 1. CarDD COCO -> YOLO segmentation
python ml/prepare_cardd.py

# 2. Carparts-Seg NDJSON -> YOLO labels (add --download to fetch images)
python ml/prepare_carparts_seg.py --download

# 3. Binary damage classification (data1a) with pre-split pHash deduplication
python ml/prepare_damage_classification.py

# 3b. Optional 3-class severity (once data3a with 01-minor/02-moderate/03-severe is added)
python ml/prepare_damage_classification.py --raw-dir data/raw/car_damage_severity/data3a --out-dir data/processed/damage_severity

# 4. Fraud tabular splits (public + separate synthetic-extended)
python ml/prepare_fraud_data.py

# 5. Verify all processed outputs
python ml/verify_datasets.py
```
