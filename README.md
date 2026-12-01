# RetainIQ
Local portfolio MVP: React + FastAPI + SQLite + scikit-learn. No API keys required. The default model trains on explicitly synthetic data, not real telecom records. Do not use for real business decisions without validated real data. Revenue units follow the input dataset; the model has no validated time horizon. Risk thresholds are illustrative.

## Windows / VS Code
Install Python 3.11 or 3.12 and Node.js 20+. Open the extracted RetainIQ folder. In terminal 1:
```
cd backend
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py
.venv\Scripts\python -m uvicorn main:app --port 8000
```
In terminal 2 (from project root):
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. API docs: http://localhost:8000/docs.

## Real data
Train with `python train.py your_data.csv` from backend (use the virtual environment interpreter). Required columns: tenure, monthly_charges, contract (Monthly/Annual/Two years), support (Yes/No), churn (0/1). Clean and map real data first. Restart backend after training. The supplied sample_customers.csv is for bulk prediction, not training. Models are compared on a validation split; selected model evaluated on a separate test split. Only load trusted model files.

## Scope
Implemented: dashboard, individual and bulk predictions, save/list/search/delete customers, CSV export, rule-based recommendations, revenue risk estimate, model metrics. No authentication, multi-tenancy, MySQL, SHAP, campaigns, AI chat, email, PDF, or production security yet. Local use only; do not expose publicly. Frontend deployment requires VITE_API_URL; backend requires FRONTEND_ORIGINS and persistent storage for SQLite. Add authentication and security before public deployment. Synthetic metrics are not evidence of real-world accuracy.

## V1.1 Dataset management
Upload CSV or XLSX from Dataset management. Preview row counts, missing values, duplicates and the first ten cleaned rows. Clean and train replaces the active model after training; requires at least 40 valid unique rows and 10 per class. IBM Telco column aliases are supported (customerID, MonthlyCharges, Contract, TechSupport, Churn). Bulk prediction requires name or customerID plus the four model features. No arbitrary column mapping or imputation yet. The dashboard reflects saved customers, not automatically all uploaded records. Local single-user use only.

## V3 intelligence upgrade
Upload CSV/XLSX in Dataset management, train on labeled data, then select Analyze dataset. Intelligence, Segmentation and Assistant use the most recent analysis in browser memory; rerun after training. What-if uses the current Predict form as baseline. Explain prediction provides one-feature sensitivity, not SHAP. Assistant is offline and menu-driven, not an LLM. Historical churn excludes unlabeled rows; unlabeled customers are assumed active. Revenue estimates use model probabilities without a validated time horizon. No authentication: local use only. Currency follows uploaded data. Python 3.13 recommended if installed; use `py -0p` to check. Existing V1.1 setup commands apply.
