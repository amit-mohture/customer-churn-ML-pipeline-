"""Step 2: compare 3 models fairly, keep the best, save it."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42


def main():
    Path("models").mkdir(exist_ok=True)
    data = pd.read_csv("data/churn.csv")
    X = data.drop(columns=["churn"])
    y = data["churn"]
    numbers = X.select_dtypes(include="number").columns.tolist()
    words = [c for c in X.columns if c not in numbers]

    prep = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("fill", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numbers,
        ),
        (
            "cat",
            Pipeline([
                ("fill", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            words,
        ),
    ])

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=SEED,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}

    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=folds,
            scoring=["roc_auc", "f1"],
        )
        results[name] = {
            "cv_auc": scores["test_roc_auc"].mean(),
            "cv_f1": scores["test_f1"].mean(),
        }
        print(
            f"{name:22s} AUC {results[name]['cv_auc']:.3f}  "
            f"F1 {results[name]['cv_f1']:.3f}"
        )

    best = max(results, key=lambda n: results[n]["cv_auc"])
    print("Winner:", best)
    final = Pipeline([
        ("prep", prep),
        ("model", models[best]),
    ]).fit(X_train, y_train)

    chance = final.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, chance)
    test_f1 = f1_score(y_test, chance >= 0.5)
    print(f"Test set (never seen before): AUC {test_auc:.3f}  F1 {test_f1:.3f}")

    joblib.dump(final, "models/model.joblib")
    X_train.sample(
        min(len(X_train), 1000),
        random_state=SEED,
    ).to_csv("data/reference.csv", index=False)

    report = {
        "winner": best,
        "cv": results,
        "test_auc": test_auc,
        "test_f1": test_f1,
        "features": X.columns.tolist(),
        "numeric": numbers,
    }
    with open("models/report.json", "w") as report_file:
        json.dump(report, report_file, indent=2)

    print("Saved models/model.joblib and models/report.json")


if __name__ == "__main__":
    main()