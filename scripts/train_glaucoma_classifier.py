"""
Train a glaucoma binary classifier using multiple non-linear models.

Usage:
    python scripts/train_glaucoma_classifier.py

Input:  data/glaucoma_features.npz
Output: models/glaucoma_classifier.pkl
        models/glaucoma_scaler.pkl
"""

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = BASE_DIR / "data" / "glaucoma_features.npz"
MODEL_OUT = BASE_DIR / "models" / "glaucoma_classifier.pkl"
SCALER_OUT = BASE_DIR / "models" / "glaucoma_scaler.pkl"

LABEL_NAMES = {0: "Normal", 1: "Glaucoma"}


def evaluate(name, clf, X_train, X_val, y_train, y_val):
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    probas = clf.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, probas)
    print(f"\n  [{name}]  ROC-AUC: {auc:.4f}")
    return auc, clf


def main():
    print(f"📦 Loading features from {FEATURES_PATH}")
    if not FEATURES_PATH.exists():
        print("❌ Features file not found. Run extract_glaucoma_features.py first.")
        raise SystemExit(1)

    data = np.load(FEATURES_PATH)
    X = data["X"]
    y = data["y"]

    print(f"   Samples: {X.shape[0]}  |  Feature dim: {X.shape[1]}")
    for label, name in LABEL_NAMES.items():
        print(f"   {name}: {int((y == label).sum())}")

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw = dict(zip(classes.tolist(), weights.tolist()))
    print(f"\n⚖️  Class weights: Normal={cw[0]:.3f}, Glaucoma={cw[1]:.3f}")

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # PCA-reduced versions (1024 → 256 dims, captures ~90% variance typically)
    pca = PCA(n_components=256, random_state=42)
    X_train_pca = pca.fit_transform(X_train_s)
    X_val_pca = pca.transform(X_val_s)
    print(f"\n📐 PCA variance explained: {pca.explained_variance_ratio_.sum():.3f}")

    print("\n🏋️  Comparing classifiers...")

    candidates = [
        # SVM with RBF kernel — best for high-dimensional, non-linearly separable data
        ("SVM-RBF",
         SVC(kernel="rbf", C=10, gamma="scale", class_weight=cw,
             probability=True, random_state=42),
         X_train_pca, X_val_pca),

        # SVM with RBF on full features
        ("SVM-RBF (full)",
         SVC(kernel="rbf", C=10, gamma="scale", class_weight=cw,
             probability=True, random_state=42),
         X_train_s, X_val_s),

        # Random Forest — handles non-linearity, robust to feature scale
        ("RandomForest",
         RandomForestClassifier(n_estimators=300, max_depth=10, class_weight=cw,
                                n_jobs=-1, random_state=42),
         X_train_s, X_val_s),

        # Gradient Boosting — often best for tabular/feature-vector tasks
        ("GradientBoosting",
         GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                    random_state=42),
         X_train_pca, X_val_pca),

        # Logistic Regression baseline (for comparison)
        ("LogisticRegression",
         LogisticRegression(max_iter=5000, solver="lbfgs", class_weight=cw, random_state=42),
         X_train_pca, X_val_pca),
    ]

    best_auc = -1
    best_name = None
    best_clf = None
    best_X_train = None
    best_X_val = None

    for name, clf, X_tr, X_v in candidates:
        auc, fitted_clf = evaluate(name, clf, X_tr, X_v, y_train, y_val)
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_clf = fitted_clf
            best_X_train = X_tr
            best_X_val = X_v

    print(f"\n🏆 Best model: {best_name}  (ROC-AUC: {best_auc:.4f})")

    # Rebuild best model as a Pipeline so predict.py gets one consistent interface:
    # pipeline.predict(scaled_features) and pipeline.predict_proba(scaled_features)
    if best_X_train is X_train_pca:
        # Best model used PCA — wrap PCA + clf in a Pipeline
        pipeline = Pipeline([("pca", pca), ("clf", best_clf)])
        # Refit on un-PCA'd scaled data so the pipeline owns the transform
        pipeline.fit(X_train_s, y_train)
        eval_X = X_val_s
    else:
        # Best model used full scaled features — no PCA step
        pipeline = Pipeline([("clf", best_clf)])
        pipeline.fit(X_train_s, y_train)
        eval_X = X_val_s

    # Detailed report
    preds = pipeline.predict(eval_X)
    probas = pipeline.predict_proba(eval_X)[:, 1]
    auc = roc_auc_score(y_val, probas)
    print(f"\n📊 Validation results ({best_name}, pipeline re-check):")
    print(classification_report(y_val, preds, target_names=["Normal", "Glaucoma"]))
    print(f"   ROC-AUC: {auc:.4f}")

    cm = confusion_matrix(y_val, preds)
    print("   Confusion matrix:")
    print(f"     Predicted Normal  | Predicted Glaucoma")
    print(f"     {cm[0,0]:5d}             | {cm[0,1]:5d}     ← True Normal")
    print(f"     {cm[1,0]:5d}             | {cm[1,1]:5d}     ← True Glaucoma")

    if auc < 0.65:
        print(
            "\n⚠️  ROC-AUC below 0.65 — the RETFound features from the DR pipeline "
            "may not capture enough optic-disc structure for glaucoma. "
            "The model will still work but accuracy may be limited."
        )

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)

    print(f"\n✅ Saved pipeline ({best_name}) → {MODEL_OUT}")
    print(f"✅ Saved scaler              → {SCALER_OUT}")


if __name__ == "__main__":
    main()
