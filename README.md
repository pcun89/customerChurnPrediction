# Customer Churn Prediction (XGBoost + SHAP)

**Goal:** Predict whether a customer will churn (binary classification) and produce explanations using SHAP.

**Language:** Python 3.9+  
**Model:** XGBoost classifier (tree boosting)  
**Explainability:** SHAP (TreeExplainer)

## Files
churn-prediction/
├── main_churn.py
├── requirements.txt
└── README.md

bash
Copy code

## Quick start
1. Create venv and install deps:
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
pip install -r requirements.txt
Run (uses synthetic dataset by default):

bash
Copy code
python main_churn.py
To run on your CSV:

bash
Copy code
python main_churn.py --csv_path ./data/customers.csv --target churn
CSV must have numeric / categorical columns; the script encodes categoricals automatically.

Outputs:

best_model.joblib — saved XGBoost pipeline

shap_summary.png — SHAP summary plot (top features)

printed evaluation metrics (accuracy, precision, recall, f1, ROC AUC)

Next steps
Replace RandomizedSearchCV with Optuna for more efficient tuning

Deploy model behind an API (FastAPI) or export to ONNX for cross-platform inferencing

Add calibration step (Platt scaling) if probability accuracy matters