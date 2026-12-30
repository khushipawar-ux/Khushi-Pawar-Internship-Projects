# Data Documentation — InsureClaim Vision (`B4-AIML-01`)

All raw datasets live under `data/raw/` (excluded from Git via [.gitignore](../../.gitignore)). Processed, deduplicated, and split datasets live under `data/processed/` (also excluded from Git) and are reproduced by scripts in [ml/](../ml/).

## 1. Datasets Summary

| Task | Dataset | Raw Location | Processed Location | Cleaned Totals (Train / Val / Test) | Notes |
|---|---|---|---|---|---|
| **Damage segmentation** | CarDD (`CarDD_COCO`) | `data/raw/cardd/` | `data/processed/cardd_yolo/` | `3,997` images (`2,815` / `808` / `374`), `8,734` polygons | 6 classes: `dent`, `scratch`, `crack`, `glass shatter`, `lamp broken`, `tire flat`. Research use only; never commit images. |
| **Vehicle part segmentation** | Ultralytics Carparts-Seg | `data/raw/carparts_seg/carparts-seg.csv` | `data/processed/carparts_yolo/` | `3,833` label files (`3,156` / `401` / `276`), `32,658` segments | 23 classes (`0..22`). Signed CDN URLs in the CSV export expired `2026-12-22`; training falls back to Ultralytics `carparts-seg.yaml` unless images are downloaded locally. |
| **Damage severity (3-class)** | Kaggle `data3a` | `data/raw/car_damage_severity/data3a/` | `data/processed/damage_severity/` | `1,603` images (`1,122` / `240` / `241`) | Balanced across `01-minor`, `02-moderate`, `03-severe`. |
| **Damage vs. whole (binary)** | Kaggle `anujms/car-damage-detection` (`data1a`) | `data/raw/car_damage_severity/data1a/` | `data/processed/damage_binary/` | `2,278` images (`1,594` / `342` / `342`) | Binary pre-screen (`00-damage`, `01-whole`). |
| **Fraud screening** | `fraud_oracle.csv` | `data/raw/fraud/fraud_oracle.csv` | `data/processed/fraud/` | `15,420` rows (`10,794` / `2,313` / `2,313`; `923` fraud positives) | Saved separately under `public/` (`46` cols) and `synthetic_extended/` (`+7` `synth_*` cols). |

## 2. Deduplication & Leakage Prevention (`pHash <= 4`)

Perceptual hashing (`imagehash.phash`, Hamming distance `<= 4`) + exact MD5 hashing were run **before** final split generation:

- **`cardd_yolo`:** `4,000` raw images -> `3` duplicate clusters removed (`2` cross-split duplicates removed from `val`, `1` intra-split duplicate removed from `train`), `0` empty labels.
- **`damage_binary` (`data1a`):** `2,300` raw images -> `22` exact/near-duplicates removed (`0` corrupt, `0` cross-class conflicts) before stratified 70/15/15 split.
- **`damage_severity` (`data3a`):** `1,631` raw images -> `22` exact/near-duplicates removed + `6` cross-class conflicting images dropped (`3` conflicting pairs across severity classes) before stratified 70/15/15 split.

## 3. Class Breakdown (Segmentation)

- **CarDD (`8,734` polygons):** `scratch` (`3,590`), `dent` (`2,543`), `crack` (`898`), `lamp broken` (`704`), `glass shatter` (`680`), `tire flat` (`319`).
- **Carparts-Seg (`32,658` segments across 23 classes):** includes left/right paired classes (`back_left_door` <-> `back_right_door`, `back_left_light` <-> `back_right_light`, `front_left_door` <-> `front_right_door`, `front_left_light` <-> `front_right_light`, `left_mirror` <-> `right_mirror`). Horizontal flip augmentation uses [augment_yolo_seg.py](../ml/augment_yolo_seg.py) `--preset parts` to swap class IDs, or disables `fliplr=0.0` during YOLO training.
