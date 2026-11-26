#!/usr/bin/env python3
"""Reproducible experiments for student-depression label classification.

This script implements the leakage-controlled workflow reported in the
associated research manuscript. It does NOT diagnose depression. The target
is the dataset-provided binary label.

Usage:
    python student_depression_reproducible.py \
        --data "Student Depression Dataset.csv" --output results

The CSV is not redistributed by this script. Obtain it from the Kaggle source
listed in the README and comply with its terms of use.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, brier_score_loss, classification_report, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=UserWarning)
RANDOM_STATE = 42
TARGET = "Depression"
SUICIDAL_FEATURE = "Have you ever had suicidal thoughts ?"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create train-fitted numeric and categorical preprocessing."""
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop")


def make_models():
    """Model configurations used in the consolidated evaluation."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
        "Linear Discriminant Analysis": LinearDiscriminantAnalysis(),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, random_state=RANDOM_STATE, n_jobs=1,
            class_weight="balanced_subsample", min_samples_leaf=2),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=120, random_state=RANDOM_STATE, n_jobs=1,
            class_weight="balanced", min_samples_leaf=2),
    }


def calibration_slope_intercept(y_true, probabilities):
    """Estimate calibration intercept/slope using logit(probability)."""
    eps = 1e-6
    p = np.clip(np.asarray(probabilities), eps, 1 - eps)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    calibrator.fit(logits, np.asarray(y_true))
    return float(calibrator.intercept_[0]), float(calibrator.coef_[0, 0])


def save_eda(df: pd.DataFrame, y: pd.Series, out: Path):
    # Label distribution
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(["0: No depression label", "1: Depression label"], counts.values)
    ax.set_title("Distribution of Dataset-Provided Target Labels", fontsize=15, pad=12)
    ax.set_ylabel("Number of records", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=10)
    fig.tight_layout(); fig.savefig(out / "eda_target_distribution.png", dpi=320); plt.close(fig)

    # Academic pressure vs label rate; use observed non-missing values
    if "Academic Pressure" in df.columns:
        tmp = pd.DataFrame({"pressure": pd.to_numeric(df["Academic Pressure"], errors="coerce"), "label": y})
        agg = tmp.dropna().groupby("pressure")["label"].agg(["mean", "count"])
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.bar(agg.index.astype(str), agg["mean"] * 100)
        ax.set_title("Positive-Label Proportion by Academic Pressure", fontsize=15, pad=12)
        ax.set_xlabel("Academic pressure category", fontsize=12)
        ax.set_ylabel("Records with positive label (%)", fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        for i, n in enumerate(agg["count"]):
            ax.text(i, agg["mean"].iloc[i] * 100 + 1, f"n={n}", ha="center", fontsize=9)
        ax.set_ylim(0, min(110, max(agg["mean"] * 100) + 15))
        fig.tight_layout(); fig.savefig(out / "eda_academic_pressure.png", dpi=320); plt.close(fig)

    # Missingness and near-constant fields
    missing = df.isna().sum().sort_values(ascending=False)
    numeric = df.select_dtypes(include=np.number)
    unique = numeric.nunique().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    miss = missing[missing > 0]
    if len(miss):
        axes[0].barh(miss.index.astype(str), miss.values)
    else:
        axes[0].text(.5, .5, "No missing values", ha="center", va="center")
    axes[0].set_title("Missing values by field", fontsize=12)
    axes[0].tick_params(labelsize=8)
    axes[0].set_xlabel("Missing count")
    low = unique.head(12).sort_values(ascending=True)
    axes[1].barh(low.index.astype(str), low.values)
    axes[1].set_title("Numeric fields with fewest unique values", fontsize=12)
    axes[1].tick_params(labelsize=8)
    axes[1].set_xlabel("Number of unique values")
    fig.suptitle("Dataset Quality Overview", fontsize=15)
    fig.tight_layout(); fig.savefig(out / "eda_data_quality.png", dpi=320); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to Student Depression Dataset.csv")
    parser.add_argument("--output", default="student_depression_results", help="Output directory")
    args = parser.parse_args()
    data_path = Path(args.data).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    required = {TARGET, "id"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")
    if not set(pd.to_numeric(df[TARGET], errors="coerce").dropna().unique()).issubset({0, 1}):
        raise ValueError("Depression target must contain binary labels 0 and 1.")

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, "id"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}

    models = make_models()
    fitted, predictions, probabilities = {}, {}, {}
    test_rows, cv_rows, calibration_rows, cm_rows = [], [], [], []

    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        fitted[name], predictions[name], probabilities[name] = pipe, pred, prob
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, prob),
        })
        cv_result = cross_validate(
            Pipeline([("preprocess", build_preprocessor(X_train)), ("classifier", estimator)]),
            X_train, y_train, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        cv_rows.append({
            "Model": name,
            "test_accuracy_mean": np.mean(cv_result["test_accuracy"]),
            "test_f1_mean": np.mean(cv_result["test_f1"]),
            "test_roc_auc_mean": np.mean(cv_result["test_roc_auc"]),
            "test_accuracy_sd": np.std(cv_result["test_accuracy"], ddof=1),
            "test_f1_sd": np.std(cv_result["test_f1"], ddof=1),
            "test_roc_auc_sd": np.std(cv_result["test_roc_auc"], ddof=1),
        })
        brier = brier_score_loss(y_test, prob)
        intercept, slope = calibration_slope_intercept(y_test, prob)
        calibration_rows.append({
            "Model": name, "Brier score": brier, "Log loss": log_loss(y_test, prob),
            "Calibration intercept": intercept, "Calibration slope": slope,
            "ROC-AUC": roc_auc_score(y_test, prob),
        })
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        cm_rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})

    # Soft voting ensemble: base learners each carry their own preprocessing pipeline.
    voting_estimators = []
    for key, model_name in [("lr", "Logistic Regression"), ("gnb", "Gaussian Naive Bayes"), ("knn", "K-Nearest Neighbours")]:
        voting_estimators.append((key, Pipeline([
            ("preprocess", build_preprocessor(X_train)), ("classifier", models[model_name])
        ])))
    voting = VotingClassifier(estimators=voting_estimators, voting="soft")
    voting.fit(X_train, y_train)
    vote_pred = voting.predict(X_test)
    vote_prob = voting.predict_proba(X_test)[:, 1]
    predictions["Soft Voting Ensemble"] = vote_pred
    probabilities["Soft Voting Ensemble"] = vote_prob
    test_rows.append({
        "Model": "Soft Voting Ensemble", "Accuracy": accuracy_score(y_test, vote_pred),
        "Precision": precision_score(y_test, vote_pred, zero_division=0),
        "Recall": recall_score(y_test, vote_pred, zero_division=0),
        "F1": f1_score(y_test, vote_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, vote_prob),
    })
    cv_vote = cross_validate(voting, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    cv_rows.append({
        "Model": "Soft Voting Ensemble",
        "test_accuracy_mean": np.mean(cv_vote["test_accuracy"]),
        "test_f1_mean": np.mean(cv_vote["test_f1"]),
        "test_roc_auc_mean": np.mean(cv_vote["test_roc_auc"]),
        "test_accuracy_sd": np.std(cv_vote["test_accuracy"], ddof=1),
        "test_f1_sd": np.std(cv_vote["test_f1"], ddof=1),
        "test_roc_auc_sd": np.std(cv_vote["test_roc_auc"], ddof=1),
    })
    brier = brier_score_loss(y_test, vote_prob)
    ci, cs = calibration_slope_intercept(y_test, vote_prob)
    calibration_rows.append({"Model": "Soft Voting Ensemble", "Brier score": brier,
        "Log loss": log_loss(y_test, vote_prob), "Calibration intercept": ci,
        "Calibration slope": cs, "ROC-AUC": roc_auc_score(y_test, vote_prob)})
    tn, fp, fn, tp = confusion_matrix(y_test, vote_pred, labels=[0, 1]).ravel()
    cm_rows.append({"Model": "Soft Voting Ensemble", "TN": tn, "FP": fp, "FN": fn, "TP": tp})

    test_df = pd.DataFrame(test_rows).sort_values("F1", ascending=False)
    cv_df = pd.DataFrame(cv_rows)
    cal_df = pd.DataFrame(calibration_rows)
    cm_df = pd.DataFrame(cm_rows)
    test_df.to_csv(out / "test_metrics_all_models.csv", index=False)
    cv_df.to_csv(out / "five_fold_cv_all_models.csv", index=False)
    cal_df.to_csv(out / "calibration_metrics_all_models.csv", index=False)
    cm_df.to_csv(out / "confusion_matrices.csv", index=False)

    # Permutation importance for Logistic Regression on held-out data.
    perm = permutation_importance(
        fitted["Logistic Regression"], X_test, y_test,
        scoring="f1", n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
    perm_df = pd.DataFrame({"Feature": X_test.columns,
        "Importance_Mean": perm.importances_mean,
        "Importance_SD": perm.importances_std}).sort_values("Importance_Mean", ascending=False)
    perm_df.to_csv(out / "permutation_importance.csv", index=False)

    # Sensitivity analysis: remove suicidal-thought item and refit selected models.
    if SUICIDAL_FEATURE not in X.columns:
        raise ValueError(f"Expected sensitivity feature not found: {SUICIDAL_FEATURE}")
    X_reduced = X.drop(columns=[SUICIDAL_FEATURE])
    Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(
        X_reduced, y, test_size=.20, random_state=RANDOM_STATE, stratify=y)
    sensitivity = []
    for name in ["Logistic Regression", "Random Forest", "Extra Trees"]:
        est = make_models()[name]
        p = Pipeline([("preprocess", build_preprocessor(Xtr_r)), ("classifier", est)])
        p.fit(Xtr_r, ytr_r)
        pr, pb = p.predict(Xte_r), p.predict_proba(Xte_r)[:, 1]
        sensitivity.append({"Model": name, "Accuracy": accuracy_score(yte_r, pr),
            "Precision": precision_score(yte_r, pr, zero_division=0),
            "Recall": recall_score(yte_r, pr, zero_division=0),
            "F1": f1_score(yte_r, pr, zero_division=0), "ROC_AUC": roc_auc_score(yte_r, pb)})
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity_no_suicidal_feature.csv", index=False)

    # Subgroup metrics for Logistic Regression; small groups are retained but flagged by N.
    subgroup_rows = []
    subgroup_vars = [c for c in ["Gender", "Financial Stress"] if c in X_test.columns]
    for variable in subgroup_vars:
        for group, idx in X_test.groupby(variable, dropna=False).groups.items():
            positions = X_test.index.get_indexer(idx)
            yt = y_test.loc[idx].to_numpy()
            pp = predictions["Logistic Regression"][positions]
            pb = probabilities["Logistic Regression"][positions]
            subgroup_rows.append({
                "Attribute": variable, "Group": str(group), "N": len(idx),
                "Prevalence": float(np.mean(yt)), "Accuracy": accuracy_score(yt, pp),
                "Precision": precision_score(yt, pp, zero_division=0),
                "Recall": recall_score(yt, pp, zero_division=0),
                "F1": f1_score(yt, pp, zero_division=0),
                "ROC-AUC": roc_auc_score(yt, pb) if len(np.unique(yt)) == 2 else np.nan,
                "Brier score": brier_score_loss(yt, pb),
            })
    pd.DataFrame(subgroup_rows).to_csv(out / "subgroup_metrics_logistic_regression.csv", index=False)

    # Figures: model comparison, ROC, confusion matrices, calibration, feature importance.
    plot_df = test_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1); ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Held-Out Test Performance", fontsize=16)
    ax.tick_params(axis="x", labelrotation=25, labelsize=9)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "model_performance.png", dpi=320); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name in ["Logistic Regression", "Linear Discriminant Analysis", "Random Forest", "Extra Trees", "Soft Voting Ensemble"]:
        RocCurveDisplay.from_predictions(y_test, probabilities[name], name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title("ROC Curves on Held-Out Test Set", fontsize=15)
    fig.tight_layout(); fig.savefig(out / "roc_curves.png", dpi=320); plt.close(fig)

    for name in ["Logistic Regression", "Random Forest", "Extra Trees"]:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ConfusionMatrixDisplay.from_predictions(y_test, predictions[name],
            display_labels=["Label 0", "Label 1"], cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix: {name}", fontsize=14)
        fig.tight_layout(); fig.savefig(out / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=320); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for name in ["Logistic Regression", "Linear Discriminant Analysis", "Random Forest", "Extra Trees"]:
        frac_pos, mean_pred = calibration_curve(y_test, probabilities[name], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.8, label=name)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability", fontsize=11)
    ax.set_ylabel("Observed positive fraction", fontsize=11)
    ax.set_title("Calibration Curves", fontsize=15)
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "calibration_curves.png", dpi=320); plt.close(fig)

    top = perm_df.head(12).sort_values("Importance_Mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Feature"].astype(str), top["Importance_Mean"], xerr=top["Importance_SD"])
    ax.set_xlabel("Decrease in F1 after permutation", fontsize=11)
    ax.set_title("Permutation Feature Importance: Logistic Regression", fontsize=14)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout(); fig.savefig(out / "permutation_importance.png", dpi=320); plt.close(fig)

    save_eda(df, y, out)

    # Human-readable run metadata and classification reports.
    metadata = {
        "dataset_file": data_path.name, "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "target_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "duplicates": int(df.duplicated().sum()),
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "train_test_split": {"test_size": 0.2, "random_state": RANDOM_STATE, "stratified": True},
        "cross_validation": {"folds": 5, "shuffle": True, "random_state": RANDOM_STATE,
                             "performed_on": "training partition"},
        "python_packages": {"pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "warning": "Dataset labels are not independently clinically validated by this script; outputs are not diagnoses."
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (out / "classification_reports.txt").open("w", encoding="utf-8") as f:
        for name in ["Logistic Regression", "Linear Discriminant Analysis", "Random Forest", "Extra Trees", "Soft Voting Ensemble"]:
            f.write(f"\n{name}\n")
            f.write(classification_report(y_test, predictions[name], digits=4, zero_division=0))

    print("\nCompleted. Results saved to:", out)
    print("\nHeld-out test metrics:\n", test_df.to_string(index=False))
    print("\nFive-fold CV summary:\n", cv_df.to_string(index=False))
    print("\nCalibration summary:\n", cal_df.to_string(index=False))


if __name__ == "__main__":
    main()
