"""
train.py - Customer Churn Prediction: data cleaning, analysis, model training.

Run from the project folder:
    python src/train.py

What this script does, in order:
    1. Loads the Telco Customer Churn dataset (about 7,000 customers).
    2. Cleans the data (fixes blank values, drops the ID column).
    3. Draws charts (EDA = Exploratory Data Analysis) and saves them as PNGs.
    4. Trains two models: Logistic Regression and Random Forest.
    5. Compares them and saves the better one to models/churn_model.joblib.
    6. Writes the scores to reports/metrics.txt.
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_FILE = ROOT / "models" / "churn_model.joblib"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_FILE = ROOT / "reports" / "metrics.txt"

# Columns that hold numbers; every other input column is a category (Yes/No etc.)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"


# ---------------------------------------------------------------------------
# Step 1 + 2: load and clean
# ---------------------------------------------------------------------------
def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # TotalCharges is stored as text and has 11 blank values (brand-new
    # customers who have not been billed yet). Convert to numbers; blanks
    # become NaN, and we fill them with 0 because they have paid nothing yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # SeniorCitizen is 0/1; turn it into No/Yes so it matches other columns.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # customerID is just a label, it tells the model nothing useful.
    df = df.drop(columns=["customerID"])

    # Target: 1 = customer left, 0 = customer stayed.
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------------------
# Step 3: exploratory charts for the report
# ---------------------------------------------------------------------------
def churn_rate_by(df: pd.DataFrame, col: str, filename: str, title: str):
    rate = df.groupby(col)[TARGET].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(rate.index.astype(str), rate.values, color="#4C72B0")
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


def make_eda_charts(df: pd.DataFrame):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. How many customers left vs stayed
    counts = df[TARGET].map({0: "Stayed", 1: "Left"}).value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"])
    ax.bar_label(bars)
    ax.set_title("Customers who stayed vs left")
    ax.set_ylabel("Number of customers")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2-4. Churn rate by the most telling categories
    churn_rate_by(df, "Contract", "02_churn_by_contract.png", "Churn rate by contract type")
    churn_rate_by(df, "PaymentMethod", "03_churn_by_payment.png", "Churn rate by payment method")
    churn_rate_by(df, "InternetService", "04_churn_by_internet.png", "Churn rate by internet service")

    # 5. Tenure (months with company): leavers vs stayers
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[df[TARGET] == 0]["tenure"], bins=30, alpha=0.6, label="Stayed", color="#4C72B0")
    ax.hist(df[df[TARGET] == 1]["tenure"], bins=30, alpha=0.6, label="Left", color="#DD8452")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of customers")
    ax.set_title("New customers leave far more often")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_tenure_distribution.png", dpi=150)
    plt.close(fig)

    # 6. Monthly charges: leavers vs stayers
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(
        [df[df[TARGET] == 0]["MonthlyCharges"], df[df[TARGET] == 1]["MonthlyCharges"]]
    )
    ax.set_xticks([1, 2], ["Stayed", "Left"])
    ax.set_ylabel("Monthly charges ($)")
    ax.set_title("Customers who left paid more per month")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_monthly_charges.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 4: build models
# ---------------------------------------------------------------------------
def build_pipeline(model, categorical_cols):
    """A Pipeline bundles preprocessing + model, so the app can feed raw
    customer details straight in and get a prediction out."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_COLS),  # put numbers on same scale
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),  # text -> 0/1 columns
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(name, pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "name": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "report": classification_report(y_test, pred, target_names=["Stayed", "Left"]),
    }


def save_feature_importance(pipe, filename):
    """Which inputs matter most? Uses the Logistic Regression coefficients."""
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    coefs = pipe.named_steps["model"].coef_[0]
    s = pd.Series(coefs, index=names).sort_values()
    top = pd.concat([s.head(7), s.tail(7)])

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0" if v < 0 else "#DD8452" for v in top.values]
    ax.barh(top.index, top.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Effect on churn (orange = raises risk, blue = lowers risk)")
    ax.set_title("What drives churn (Logistic Regression)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


def main():
    print("Loading data...")
    df = load_and_clean(DATA_FILE)
    print(f"  {len(df)} customers, {df[TARGET].mean():.1%} of them left")

    print("Drawing EDA charts...")
    make_eda_charts(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    # 80% of customers to learn from, 20% held back to test on.
    # stratify keeps the same left/stayed ratio in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # class_weight="balanced": only ~27% of customers churn, so we tell the
    # model to pay extra attention to them instead of just guessing "stays".
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
        ),
    }

    results, pipes = [], {}
    for name, model in models.items():
        print(f"Training {name}...")
        pipe = build_pipeline(model, categorical_cols)
        pipe.fit(X_train, y_train)
        pipes[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    # Pick the model with the best ROC-AUC (how well it ranks risky customers).
    best = max(results, key=lambda r: r["roc_auc"])
    best_pipe = pipes[best["name"]]

    # Confusion matrix for the best model
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        best_pipe, X_test, y_test, display_labels=["Stayed", "Left"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion matrix - {best['name']}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_confusion_matrix.png", dpi=150)
    plt.close(fig)

    save_feature_importance(pipes["Logistic Regression"], "08_feature_importance.png")

    # Save model + the info the app needs
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best_pipe, "model_name": best["name"]}, MODEL_FILE)

    # Write metrics
    lines = ["MODEL COMPARISON (test set, 20% of customers)", "=" * 60,
             f"{'Model':<22}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>7}{'ROC-AUC':>9}"]
    for r in results:
        lines.append(f"{r['name']:<22}{r['accuracy']:>9.3f}{r['precision']:>10.3f}"
                     f"{r['recall']:>8.3f}{r['f1']:>7.3f}{r['roc_auc']:>9.3f}")
    lines += ["", f"Best model (by ROC-AUC): {best['name']}", "", "Detailed report:", best["report"]]
    METRICS_FILE.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()
