# InsureClaim Vision: Motor Claims Damage Assessment, Fraud Screening, and Adjuster Decision Platform

## About the Project:
A platform that reads photos of a damaged vehicle, finds and grades the damage, estimates the repair cost, flags suspicious claims and gives a human adjuster a dashboard to approve or override the result. Build a computer-vision pipeline that detects and grades vehicle damage from claim photos and estimates repair cost. Add a fraud-screening model and an adjuster dashboard that shows explanations and lets humans approve or override decisions.

## The Problem It Solves: 
- Insurers still inspect most motor claims by hand. This is slow, inconsistent between adjusters, and fraudulent or inflated claims slip through, costing the insurer money and delaying honest - customers.

## Tools & Technologies Needed:
- Python
- PyTorch with YOLO or Detectron2
- scikit-learn/XGBoost
- SHAP/Grad-CAM
- FastAPI
- PostgreSQL
- React
- Docker

## Detailed Project Instructions & Milestones
1. Source and preprocess vehicle damage images with bounding boxes, segmentation masks, and repair severity labels.
2. Train a computer vision model (YOLOv8 / Mask R-CNN) to detect vehicle parts and classify damage severity into minor, moderate, or severe.
3. Develop a repair cost estimation module mapping detected damages to standard parts and labor rate estimates.
4. Train a fraud-screening classifier (XGBoost / LightGBM) evaluating claim metadata, timestamps, location anomalies, and claim frequency.
5. Build an adjuster dashboard in React with bounding box overlays, Grad-CAM heatmaps, and human-in-the-loop approval workflows.
6. Deploy inference services with FastAPI and Docker, including structured logging, metrics, and decision audit logs.

## Datasets & Recommended Project Resources
[Official Dataset Link: Kaggle Car Damage Detection & Severity Dataset](https://www.kaggle.com/datasets/anujms/car-damage-detection)

* Official Documentation
* Starter Architecture Template
* Dataset & Sample Files

## Submission Deliverables & Evaluation Criteria

* Working demo (deployed or screen-recorded)
* GitHub repository with clean commits, README, and setup instructions
* Architecture diagram and data or API documentation
* Test results and, where relevant, performance or accuracy numbers
* 10-minute final presentation covering problem, design, challenges, results, and next steps
* Individual reflection from each intern on what they learned and what they owned