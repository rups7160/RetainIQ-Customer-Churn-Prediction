
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).parent

FEATURES = [
    'tenure',
    'monthly_charges',
    'contract',
    'support'
]


def train(path=None, source=None):

    # CONDITION 2: Generate synthetic demo data
    if path is None:

        r = np.random.default_rng(42)
        n = 2000

        d = pd.DataFrame({
            'tenure': r.integers(1, 73, n),
            'monthly_charges': r.uniform(20, 120, n).round(2),
            'contract': r.choice(
                ['Monthly', 'Annual', 'Two years'], n
            ),
            'support': r.choice(['Yes', 'No'], n)
        })

        z = (
            0.5
            - d.tenure * 0.045
            + d.monthly_charges * 0.015
            + (d.contract == 'Monthly') * 1.2
            - (d.support == 'Yes') * 0.8
        )

        d['churn'] = r.binomial(
            1,
            1 / (1 + np.exp(-z))
        )

        d.to_csv(ROOT / 'demo_training.csv', index=False)

        source = 'Demo Data'

    # CONDITION 3: Use uploaded user dataset
    else:

        d = pd.read_csv(path)

        source = source or 'User Dataset'

    X = d[FEATURES]
    y = d['churn'].astype(int)

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        stratify=y_train,
        random_state=42
    )

    models = []

    # Compare Logistic Regression and Random Forest
    for estimator in [
        LogisticRegression(max_iter=1000),
        RandomForestClassifier(
            n_estimators=80,
            max_depth=6,
            random_state=42
        )
    ]:

        prep = ColumnTransformer([
            ('num', StandardScaler(), FEATURES[:2]),
            (
                'cat',
                OneHotEncoder(handle_unknown='ignore'),
                FEATURES[2:]
            )
        ])

        m = make_pipeline(prep, estimator)

        m.fit(X_train, y_train)

        validation_score = roc_auc_score(
            y_val,
            m.predict_proba(X_val)[:, 1]
        )

        models.append((validation_score, m))

    # Select the best model
    _, best_model = max(
        models,
        key=lambda x: x[0]
    )

    # Evaluate on unseen test data
    predictions = best_model.predict(X_test)

    probabilities = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(
            y_test, predictions, zero_division=0
        ),
        'recall': recall_score(
            y_test, predictions, zero_division=0
        ),
        'f1': f1_score(
            y_test, predictions, zero_division=0
        ),
        'roc_auc': roc_auc_score(y_test, probabilities),
        'model': type(best_model[-1]).__name__,
        'source': source,
        'training_rows': len(d)
    }

    # Save trained model and its metrics
    joblib.dump(
        (best_model, metrics),
        ROOT / 'model.joblib'
    )

    return metrics


if __name__ == '__main__':

    import sys

    dataset_path = sys.argv[1] if len(sys.argv) > 1 else None

    result = train(
        dataset_path,
        'User Dataset' if dataset_path else 'Demo Data'
    )

    print(result)
