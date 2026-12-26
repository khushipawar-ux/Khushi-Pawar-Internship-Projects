# InsureClaim Vision: Implementation Plan

Motor claims damage assessment, fraud screening and adjuster decision platform.

**Assumptions:** 6 weeks, a small team or one developer, one GPU through Colab or Kaggle, local deployment with Docker Compose. Metric targets below are proposed goals, not benchmarks.

## 1. Scope

**Must have**
- Upload claim photos and metadata
- Detect damaged areas and vehicle parts
- Grade severity: minor, moderate, severe
- Estimate repair cost as a range
- Score fraud risk with reasons
- Adjuster dashboard with overlays, heatmaps, approve and override
- Audit log, metrics and Docker setup

**Out of scope for version 1:** video input, mobile app, live insurer integration, automatic claim rejection.

## 2. Architecture

```mermaid
flowchart LR
    UI[React dashboard] --> API[FastAPI]
    API --> CV[Vision service]
    CV --> P[Part segmentation]
    CV --> D[Damage segmentation]
    CV --> S[Severity classifier + Grad-CAM]
    P --> M[Damage-to-part matching]
    D --> M
    M --> C[Cost engine]
    S --> C
    API --> F[Fraud model + SHAP]
    C --> DB[(PostgreSQL)]
    F --> DB
    API --> DB
```

Run the models inside the FastAPI app at first. Split them into a separate service only if it becomes necessary.

## 3. Data

| Purpose | Source | Notes |
|---|---|---|
| Damage boxes and masks | CarDD | Six damage types. Needs prior consent, research use only. |
| Severity | Kaggle `anujms/car-damage-detection` | Verify labels and licence after download. |
| Vehicle parts | Ultralytics Carparts-Seg | Map its classes to your cost table. |
| Fraud | Public vehicle-claim fraud set from Kaggle | Check its columns. Add synthetic timestamps and locations. |

**Preparation steps**
1. Convert all annotations to YOLO segmentation format.
2. Remove near-duplicate images with perceptual hashing **before** splitting, to avoid leakage.
3. Split 70/15/15, keeping CarDD's official split if one is provided.
4. Augment with flips, brightness, blur and small rotations. Recheck left/right part labels if you flip.
5. Keep raw data out of Git. Commit download instructions and conversion scripts instead.

**If CarDD access is delayed:** use an openly licensed segmentation set from Roboflow Universe and swap CarDD in later.

## 4. Models

### 4.1 Part and damage segmentation
- Start with `yolov8n-seg` to prove the pipeline, then try `yolov8s-seg`.
- Train two separate models, one for parts and one for damage.
- Match each damage mask to the part with the largest overlap: `intersection area / damage area`. Mark it "unassigned" below a chosen threshold.
- Target: damage mask mAP@50 of at least 0.50. Report per-class results, since thin scratches and cracks are likely to be weaker.
- Check the Ultralytics AGPL-3.0 licence before any non-academic use.

### 4.2 Severity
- Fine-tune EfficientNet-B0 or ResNet-50.
- Show Grad-CAM heatmaps from this model.
- Target: macro F1 of at least 0.65.
- **Limitation:** severity labels describe the whole photo, not each damage instance. Report severity per photo. For each damage, use a documented rule based on damage type and the share of the part's area affected.

### 4.3 Cost estimation (rules, not ML)
A versioned table keyed by `part × damage type × severity`:

|     Column     |        Meaning             |
|----------------|----------------------------|
| `action`       | repair, repaint or replace |
| `part_cost`    | cost of the part           |
| `labour_hours` | estimated hours            |
| `paint_cost`   | paint and material         |

`line cost = part_cost + labour_hours × labour_rate + paint_cost`

Show the total as a range, label the prices as illustrative, and count the same damage only once across multiple photos.

### 4.4 Fraud screening
- **Features:** days from policy start to claim, reporting delay, claims in the past 12 months, distance between stated and photo locations, mismatch between photo and incident times, reused-image flag, estimate-to-vehicle-value ratio.
- **Model:** logistic regression as a baseline, then LightGBM.
- **Imbalance:** class weights first. If you try SMOTE, apply it to training folds only.
- **Metrics:** PR-AUC, recall at a fixed review rate, confusion matrix.
- **Explanations:** top SHAP factors in plain language.
- Treat missing EXIF data as unknown, not as proof of fraud.
- Keep synthetic-feature results separate from public-data results.

## 5. Backend

### API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/claims` | Create a claim |
| POST | `/claims/{id}/images` | Upload photos |
| POST | `/claims/{id}/assess` | Run vision, cost and fraud |
| GET | `/claims` | Review queue |
| GET | `/claims/{id}` | Full result with overlays |
| POST | `/claims/{id}/decision` | Approve, override or escalate |
| GET | `/claims/{id}/audit` | Decision history |
| GET | `/health`, `/metrics` | Monitoring |

### Database tables
- `users`: id, name, role, password hash
- `claims`: id, policy and vehicle details, incident time and location, status
- `images`: id, claim_id, path, hash, EXIF summary
- `detections`: id, image_id, part, damage type, confidence, mask, severity
- `assessments`: id, claim_id, cost range, fraud score, reasons, model and price-table versions
- `decisions`: id, assessment_id, user_id, action, final amount, reason, time
- `audit_log`: id, claim_id, actor, event, payload, time (append only)

## 6. Dashboard
1. **Login:** adjuster and admin roles.
2. **Queue:** claims sortable by risk, cost and date.
3. **Claim detail:** photos with toggles for masks and Grad-CAM, editable cost lines, fraud score with reasons.
4. **Decision panel:** approve, override or escalate. A reason is required for override and escalate.
5. **History:** audit timeline.

A fraud score only routes a claim for review. A person makes every decision.

## 7. Repository layout

One public repository holds both capstone projects. This plan covers Project 1, assumed to be `B4-AIML-01`.

```
<repo-name>/
├── README.md              # overview and links to both projects
├── .gitignore
├── B4-AIML-01/            # InsureClaim Vision
│   ├── README.md          # architecture, install/run, features
│   ├── backend/
│   ├── frontend/
│   ├── ml/                # data scripts, training, evaluation
│   ├── config/            # price table, thresholds
│   ├── tests/
│   ├── docs/              # architecture, API, data, model results
│   ├── screenshots/
│   ├── .env.example
│   └── docker-compose.yml
└── B4-AIML-02/            # Project 2 (same pattern)
```

Use subfolders on `main`, not separate branches, so evaluators see both projects at once.

## 8. Timeline

| Week | Work | Done when |
|---|---|---|
| 1 | Request CarDD, gather data, set up repo, stub API and UI | A dummy claim flows end to end |
| 2 | Convert data, train part and damage models | Baseline mAP recorded |
| 3 | Severity, Grad-CAM, matching, cost engine | Photo returns itemised estimate |
| 4 | Fraud model, SHAP, database, API | `/assess` returns the full result |
| 5 | Dashboard, approvals, audit log | Adjuster can review and override a claim |
| 6 | Docker, logging, tests, docs, demo, slides | Fresh clone runs from the README |

**Possible team split:** vision, fraud and cost, backend and DevOps, frontend.

## 9. Testing
- **Unit:** cost calculation, mask matching, fraud features.
- **API:** pytest for valid requests, bad files, large files and unauthorised access.
- **End to end:** upload, assess, override, check the audit log.
- **Model:** fixed test set, per-class metrics, failure examples (night, glare, dirt, reflections).
- **Performance:** record average and 95th percentile assessment time.

## 10. Logging, security and privacy
- JSON logs with request ID and claim ID, without personal details.
- Track request count, latency, errors, confidence scores and override rate.
- Validate file type and size.
- Blur faces and number plates in demo images.
- Keep secrets in `.env`, excluded from Git.

## 11. Risks

| Risk | Response |
|---|---|
| CarDD approval is late | Use the fallback dataset |
| Weak scratch and crack detection | Larger image size, more augmentation, show confidence |
| Severity set is small or noisy | Transfer learning, review mislabelled images |
| Synthetic fraud data looks too good | State it clearly, add noise, do not claim real-world accuracy |
| Running out of time | Cut login roles and UI polish before the core flow |

## 12. Deliverables checklist
- [ ] Working demo or screen recording
- [ ] GitHub repository with clean commits, README and setup steps
- [ ] Architecture diagram and API and data documentation
- [ ] Test results and model metrics
- [ ] 10-minute presentation: problem, design, challenges, results, next steps
- [ ] Individual reflection: what you learned and what you owned

## 13. Submission rules (check before submitting)

**The repository URL can be submitted only once, and deliverables are then locked.** Submit only after both projects are complete.

- [ ] Repository visibility is **Public**
- [ ] `B4-AIML-01` and `B4-AIML-02` both contain source code, tests and screenshots
- [ ] Root and project READMEs cover architecture, install and run steps, and features
- [ ] No passwords, API keys or `.env` files, including in commit history
- [ ] No CarDD or other restricted images, including in screenshots and notebook outputs
- [ ] No real personal data, faces or number plates
- [ ] No files over GitHub's 100 MB limit; model weights are hosted separately if their licence allows
- [ ] A fresh clone installs and runs using only the README
- [ ] All links open in a logged-out browser window
- [ ] Commit history shows steady, meaningful commits