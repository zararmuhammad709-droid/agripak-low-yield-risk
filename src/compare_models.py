"""Week 2: compare five models with stratified 5-fold CV and test-set scores."""
from pathlib import Path
import time
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "model_comparison.csv"

TARGET = "low_yield_risk"
SEED = 42
NUM_COLS = ["rainfall_mm", "temperature_c", "days_to_harvest"]
CAT_COLS = ["region", "soil_type", "crop", "weather_condition"]
BINARY_COLS = ["fertilizer_used", "irrigation_used"]
METRICS = ["accuracy", "precision", "recall", "f1"]


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("bin", "passthrough", BINARY_COLS),
    ])


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "SVM (RBF)": SVC(random_state=SEED),
    }


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    for name, clf in get_models().items():
        start = time.time()
        pipe = Pipeline([("pre", preprocessor()), ("clf", clf)])

        # 5-fold CV on the TRAINING set only
        cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=METRICS)

        # Fit on full training set, score once on the untouched test set
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        row = {"model": name}
        for m in METRICS:
            scores = cvres[f"test_{m}"]
            row[f"cv_{m}_mean"] = scores.mean()
            row[f"cv_{m}_std"] = scores.std()
        row["test_accuracy"] = accuracy_score(y_test, pred)
        row["test_precision"] = precision_score(y_test, pred)
        row["test_recall"] = recall_score(y_test, pred)
        row["test_f1"] = f1_score(y_test, pred)
        rows.append(row)
        print(f"{name:20s} done in {time.time() - start:5.1f}s "
              f"| CV F1 {row['cv_f1_mean']:.4f} | test F1 {row['test_f1']:.4f}")

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    # Compact table for the README
    print("\nCross-validation (mean +/- std) and test scores:")
    for _, r in results.iterrows():
        print(f"\n{r['model']}")
        for m in METRICS:
            print(f"  {m:9s} CV {r[f'cv_{m}_mean']:.4f} +/- {r[f'cv_{m}_std']:.4f}"
                  f" | test {r[f'test_{m}']:.4f}")
    print(f"\nSaved results to {RESULTS_PATH}")