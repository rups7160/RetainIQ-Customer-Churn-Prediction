from pathlib import Path
import sqlite3
import io
import os
import tempfile

import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal

from train import train, FEATURES


# ==================================================
# PROJECT PATHS AND MODEL
# ==================================================

ROOT = Path(__file__).parent
DB = ROOT / "customers.db"
MODEL_FILE = ROOT / "model.joblib"
ACTIVE_DATASET_FILE = ROOT / "active_dashboard_dataset.csv"

model = None
metrics = None
active_dataset = None

# Load an existing trained model.
if MODEL_FILE.exists():
    try:
        model, metrics = joblib.load(MODEL_FILE)
        print("Existing trained model loaded successfully.")

    except Exception as e:
        print(f"Could not load existing model: {e}")

# If no model exists, automatically train a demo model.
if model is None:
    try:
        print("No trained model found. Training demo model...")

        train(None, "Demo Data")

        model, metrics = joblib.load(MODEL_FILE)

        print("Demo model trained successfully.")

    except Exception as e:
        print(f"Automatic model training failed: {e}")

# Restore the latest active dashboard dataset after restart.
if ACTIVE_DATASET_FILE.exists():
    try:
        saved_data = pd.read_csv(ACTIVE_DATASET_FILE)

        if not saved_data.empty:
            active_dataset = saved_data.to_dict("records")

    except Exception:
        active_dataset = None


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(title="RetainIQ")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# DATABASE
# ==================================================

def connect():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


with connect() as c:
    c.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT,
            tenure INTEGER,
            monthly_charges REAL,
            contract TEXT,
            support TEXT,
            probability REAL
        )
    """)


# ==================================================
# CUSTOMER VALIDATION
# ==================================================

class Customer(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    tenure: int = Field(ge=0, le=1200)
    monthly_charges: float = Field(ge=0, le=1000000)
    contract: Literal["Monthly", "Annual", "Two years"]
    support: Literal["Yes", "No"]


# ==================================================
# MODEL STATUS
# ==================================================

@app.get("/model/status")
def model_status():
    return {
        "trained": model is not None,
        "source": metrics.get("source") if metrics else None,
        "metrics": metrics
    }


@app.get("/metrics")
def get_metrics():
    return metrics


def require_model():
    if model is None:
        raise HTTPException(
            status_code=409,
            detail=(
                "No trained model is available. "
                "Upload a training dataset or choose Demo Data first."
            )
        )


# ==================================================
# PREDICTION AND RISK CALCULATION
# ==================================================

def score(items):
    require_model()

    if not items:
        return []

    probs = model.predict_proba(
        pd.DataFrame(items)[FEATURES]
    )[:, 1]

    results = []

    for x, p in zip(items, probs):
        results.append({
            **x,
            "probability": float(p),

            "risk": (
                "High" if p >= 0.7
                else "Medium" if p >= 0.4
                else "Low"
            ),

            "revenue_risk": float(
                p * x["monthly_charges"]
            ),

            "recommendation": (
                "Review contract and offer suitable loyalty options"
                if x["contract"] == "Monthly"
                else "Review service satisfaction"
            ),

            "support_action": (
                "Offer support assistance"
                if x["support"] == "No"
                else "Check support satisfaction"
            )
        })

    return results


@app.post("/predict")
def predict(x: Customer):
    return score([x.model_dump()])[0]


# ==================================================
# CUSTOMERS - UPLOADED AND INDIVIDUALLY SAVED
# ==================================================

@app.get("/customers")
def customers():

    # Get individually saved customers from SQLite.
    with connect() as c:
        saved_rows = [
            dict(r)
            for r in c.execute(
                "SELECT * FROM customers ORDER BY id DESC"
            )
        ]

    # Calculate risk for individually saved customers.
    if model is None:
        for r in saved_rows:
            p = float(r["probability"] or 0)

            r["risk"] = (
                "High" if p >= 0.7
                else "Medium" if p >= 0.4
                else "Low"
            )

            r["revenue_risk"] = (
                p * float(r["monthly_charges"])
            )

            r["recommendation"] = "Review customer details"
            r["support_action"] = "Review support satisfaction"
            r["record_type"] = "Saved Customer"

    else:
        saved_rows = score(saved_rows)

        for r in saved_rows:
            r["record_type"] = "Saved Customer"

    # Get customers from the uploaded dataset.
    uploaded_rows = []

    if active_dataset is not None and model is not None:
        uploaded_rows = score(active_dataset)

        for r in uploaded_rows:
            r["id"] = None
            r["record_type"] = "Uploaded Dataset"

    # Combine both customer lists.
    return uploaded_rows + saved_rows


@app.post("/customers")
def add(x: Customer):

    d = x.model_dump()
    p = score([d])[0]["probability"]

    with connect() as c:
        cur = c.execute(
            """
            INSERT INTO customers
            (name, tenure, monthly_charges, contract, support, probability)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (*d.values(), p)
        )

        return {"id": cur.lastrowid}


@app.delete("/customers/{id}")
def delete(id: int):

    with connect() as c:
        if not c.execute(
            "DELETE FROM customers WHERE id=?",
            (id,)
        ).rowcount:
            raise HTTPException(404, "Customer not found")

    return {"deleted": True}


# ==================================================
# DASHBOARD
# ==================================================

@app.get("/dashboard")
def dashboard():

    if active_dataset is not None and model is not None:
        rows = score(active_dataset)
        source = "Uploaded Dataset"

    else:
        rows = customers()
        source = "Saved Customers"

    total = len(rows)

    high = sum(
        x["risk"] == "High" for x in rows
    )

    medium = sum(
        x["risk"] == "Medium" for x in rows
    )

    low = sum(
        x["risk"] == "Low" for x in rows
    )

    revenue = sum(
        float(x["monthly_charges"])
        for x in rows
    )

    revenue_risk = sum(
        float(x["revenue_risk"])
        for x in rows
    )

    return {
        "total": total,
        "high": high,
        "medium": medium,
        "low": low,
        "revenue": revenue,
        "revenue_risk": revenue_risk,
        "data_source": source
    }


# ==================================================
# BULK PREDICTION
# ==================================================

@app.post("/bulk")
async def bulk(file: UploadFile = File(...)):

    try:
        raw = await file.read(5_000_001)

        if len(raw) > 5_000_000:
            raise ValueError("Maximum file size is 5 MB")

        d = normalize(
            pd.read_excel(io.BytesIO(raw))
            if (file.filename or "").lower().endswith(".xlsx")
            else pd.read_csv(io.BytesIO(raw))
        )

        items = [
            Customer(**r).model_dump()
            for r in d.to_dict("records")
        ]

        return score(items)

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(422, str(e))


# ==================================================
# DATASET READING
# ==================================================

async def read_dataset(file):

    raw = await file.read(5_000_001)

    if len(raw) > 5_000_000:
        raise ValueError("Maximum file size is 5 MB")

    ext = Path(file.filename or "").suffix.lower()

    if ext not in (".csv", ".xlsx"):
        raise ValueError("Upload CSV or XLSX")

    d = (
        pd.read_excel(io.BytesIO(raw))
        if ext == ".xlsx"
        else pd.read_csv(io.BytesIO(raw))
    )

    if len(d) > 50000:
        raise ValueError("Maximum 50,000 rows")

    return d


def normalize(d):

    d = d.rename(columns={
        "customerID": "name",
        "MonthlyCharges": "monthly_charges",
        "Contract": "contract",
        "TechSupport": "support",
        "Churn": "churn"
    }).copy()

    for k in ["contract", "support", "churn"]:

        if k in d:

            replacements = (
                {
                    "Month-to-month": "Monthly",
                    "One year": "Annual",
                    "Two year": "Two years",
                    "No internet service": "No"
                }
                if k != "churn"
                else {
                    "Yes": "1",
                    "No": "0",
                    "yes": "1",
                    "no": "0"
                }
            )

            d[k] = (
                d[k]
                .astype(str)
                .str.strip()
                .replace(replacements)
            )

    return d


# ==================================================
# DATASET PREVIEW
# ==================================================

@app.post("/datasets/preview")
async def dataset_preview(file: UploadFile = File(...)):

    try:
        d = await read_dataset(file)

        clean = (
            d.dropna(how="all")
            .drop_duplicates()
        )

        preview = clean.head(10)

        return {
            "rows": len(d),
            "columns": list(d.columns),
            "missing": int(d.isna().sum().sum()),
            "duplicates": int(d.duplicated().sum()),
            "clean_rows": len(clean),

            "preview": (
                preview.astype(object)
                .where(pd.notna(preview), None)
                .to_dict("records")
            ),

            "training_columns": list(
                normalize(d).columns
            )
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# ==================================================
# DEMO MODEL TRAINING
# ==================================================

@app.post("/datasets/demo")
async def train_demo():

    global model, metrics, active_dataset

    from starlette.concurrency import run_in_threadpool

    try:
        result = await run_in_threadpool(
            train,
            None,
            "Demo Data"
        )

        model, metrics = joblib.load(MODEL_FILE)

        # Clear uploaded dataset from dashboard.
        active_dataset = None

        if ACTIVE_DATASET_FILE.exists():
            ACTIVE_DATASET_FILE.unlink()

        return {
            "message": "Demo model trained successfully",
            "metrics": result
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# ==================================================
# USER DATASET TRAINING
# ==================================================

@app.post("/datasets/train")
async def dataset_train(file: UploadFile = File(...)):

    global model, metrics, active_dataset

    from starlette.concurrency import run_in_threadpool

    try:
        d = normalize(
            await read_dataset(file)
        )

        # Generate names if the uploaded file has no name column.
        if "name" not in d.columns:
            d["name"] = [
                f"Customer {i+1}"
                for i in range(len(d))
            ]

        required_columns = FEATURES + ["churn"]

        missing_columns = [
            col for col in required_columns
            if col not in d.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # Keep name separately for dashboard records.
        d = d[
            required_columns + ["name"]
        ].copy()

        d = (
            d.dropna()
            .drop_duplicates()
        )

        # Convert numerical columns.
        for k in ["tenure", "monthly_charges", "churn"]:
            d[k] = pd.to_numeric(
                d[k],
                errors="coerce"
            )

        d = d.dropna()

        d["name"] = (
            d["name"]
            .astype(str)
            .str.strip()
        )

        # Validate uploaded records.
        d = d[
            (d["name"] != "")
            & d.contract.isin(
                ["Monthly", "Annual", "Two years"]
            )
            & d.support.isin(["Yes", "No"])
            & d.churn.isin([0, 1])
            & d.tenure.between(0, 1200)
            & d.monthly_charges.between(0, 1000000)
            & (d.tenure % 1 == 0)
        ]

        if (
            len(d) < 40
            or len(d.churn.value_counts()) != 2
            or d.churn.value_counts().min() < 10
        ):
            raise ValueError(
                "Need at least 40 valid unique rows "
                "and 10 rows per churn class"
            )

        # Train the model using required ML columns.
        with tempfile.TemporaryDirectory() as tmp:

            p = Path(tmp) / "training.csv"

            d[required_columns].to_csv(
                p,
                index=False
            )

            result = await run_in_threadpool(
                train,
                p,
                "User Dataset"
            )

        # Load the newly trained model.
        model, metrics = joblib.load(MODEL_FILE)

        # Prepare uploaded records for dashboard predictions.
        new_active_dataset = [
            {
                "name": str(r["name"]),
                "tenure": int(r["tenure"]),
                "monthly_charges": float(r["monthly_charges"]),
                "contract": str(r["contract"]),
                "support": str(r["support"])
            }
            for r in d.to_dict("records")
        ]

        # Save active dataset to disk.
        active_frame = pd.DataFrame(new_active_dataset)

        active_frame.to_csv(
            ACTIVE_DATASET_FILE,
            index=False
        )

        active_dataset = new_active_dataset

        return {
            "message": "User dataset model trained successfully",
            "training_rows": len(d),
            "dashboard_rows": len(active_dataset),
            "metrics": result
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# ==================================================
# CUSTOMER INTELLIGENCE
# ==================================================

@app.post("/intelligence")
async def intelligence(file: UploadFile = File(...)):

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    try:
        d = normalize(
            await read_dataset(file)
        ).drop_duplicates()

        if "name" not in d:
            d["name"] = [
                f"Customer {i+1}"
                for i in range(len(d))
            ]

        items = []
        labels = []

        for r in d.to_dict("records"):
            try:
                items.append(
                    Customer(**r).model_dump()
                )

                labels.append(
                    str(r.get("churn", ""))
                )

            except Exception:
                continue

        if not items:
            raise ValueError("No valid customer rows")

        active = [
            x for x, y in zip(items, labels)
            if y not in ("1", "1.0")
        ]

        scored = score(active)

        known = [
            y for y in labels
            if y in ("0", "1", "0.0", "1.0")
        ]

        churn = sum(
            y in ("1", "1.0")
            for y in known
        )

        groups = []

        for k in ["Monthly", "Annual", "Two years"]:

            ys = [
                y for x, y in zip(items, labels)
                if x["contract"] == k
                and y in ("0", "1", "0.0", "1.0")
            ]

            groups.append({
                "contract": k,

                "count": sum(
                    x["contract"] == k for x in items
                ),

                "churn_rate": (
                    sum(
                        y in ("1", "1.0") for y in ys
                    ) / len(ys)
                    if ys else None
                )
            })

        segments = []

        if len(active) >= 3:

            a = pd.DataFrame(active)

            z = StandardScaler().fit_transform(
                a[["tenure", "monthly_charges"]]
            )

            n = min(
                4,
                len(set(map(tuple, z)))
            )

            clusters = KMeans(
                n_clusters=n,
                n_init=10,
                random_state=42
            ).fit_predict(z)

            for k in range(n):

                ix = [
                    i for i, c in enumerate(clusters)
                    if c == k
                ]

                segments.append({
                    "segment": int(k) + 1,
                    "count": len(ix),

                    "average_tenure": float(
                        a.iloc[ix].tenure.mean()
                    ),

                    "average_charges": float(
                        a.iloc[ix].monthly_charges.mean()
                    ),

                    "average_risk": sum(
                        scored[i]["probability"]
                        for i in ix
                    ) / len(ix)
                })

        return {
            "total": len(items),
            "invalid": len(d) - len(items),
            "known": len(known),

            "churn_rate": (
                churn / len(known)
                if known else None
            ),

            "active": len(active),

            "revenue": sum(
                x["monthly_charges"]
                for x in active
            ),

            "revenue_risk": sum(
                x["revenue_risk"]
                for x in scored
            ),

            "high": sum(
                x["risk"] == "High"
                for x in scored
            ),

            "contracts": groups,
            "segments": segments,

            "priority": sorted(
                scored,
                key=lambda x: x["probability"],
                reverse=True
            )[:100],

            "model_source": metrics["source"]
        }

    except Exception as e:
        raise HTTPException(422, str(e))


# ==================================================
# PREDICTION EXPLANATION
# ==================================================

@app.post("/explain")
def explain(x: Customer):

    d = x.model_dump()
    baseline = score([d])[0]

    alternatives = {
        "tenure": 24,

        "monthly_charges": max(
            0,
            d["monthly_charges"] * 0.8
        ),

        "contract": (
            "Annual"
            if d["contract"] == "Monthly"
            else "Monthly"
        ),

        "support": (
            "Yes"
            if d["support"] == "No"
            else "No"
        )
    }

    return {
        "prediction": baseline,

        "factors": [
            {
                "feature": k,
                "alternative": v,

                "probability": score([
                    dict(d, **{k: v})
                ])[0]["probability"]
            }

            for k, v in alternatives.items()
        ]
    }


# ==================================================
# WHAT-IF SCENARIO
# ==================================================

class Scenario(BaseModel):
    original: Customer
    modified: Customer


@app.post("/scenario")
def scenario(x: Scenario):

    a, b = score([
        x.original.model_dump(),
        x.modified.model_dump()
    ])

    return {
        "original": a,
        "modified": b,

        "reduction": (
            a["probability"] - b["probability"]
        )
    }