"""
Classical Machine Learning models for SMS spam detection.
Covers: Naive Bayes, Logistic Regression (L1/L2/ElasticNet), Ridge, SVM.
FOUQUET Adrien
"""
import time
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

def _default_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=15_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def build_pipeline(classifier, tfidf_params: dict = None) -> Pipeline:
    """Wrap any sklearn classifier with a TF-IDF vectorizer in a Pipeline."""
    tfidf = _default_tfidf()
    if tfidf_params:
        tfidf.set_params(**tfidf_params)
    return Pipeline([("tfidf", tfidf), ("clf", classifier)])


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

def get_all_models() -> dict:
    """
    Return a catalogue of pipelines demonstrating different regularization strategies.

    Regularization rationale:
    - L2 (Ridge): penalizes large weights uniformly → smooths decision boundary
    - L1 (Lasso): promotes sparsity → implicit feature selection
    - ElasticNet: convex combination of L1+L2, balances both effects
    """
    return {
        "Naive Bayes (Complement)": build_pipeline(ComplementNB(alpha=0.1)),
        "Logistic Regression — L2 (Ridge)": build_pipeline(
            LogisticRegression(
                penalty="l2", C=1.0, max_iter=1000,
                solver="liblinear", random_state=42
            )
        ),
        "Logistic Regression — L1 (Lasso)": build_pipeline(
            LogisticRegression(
                penalty="l1", solver="liblinear", C=1.0,
                max_iter=1000, random_state=42
            )
        ),
        "Logistic Regression — ElasticNet": build_pipeline(
            LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5,
                C=1.0, max_iter=3000, random_state=42
            )
        ),
        "Ridge Classifier": build_pipeline(RidgeClassifier(alpha=1.0)),
        "Linear SVM (L2)": build_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=1.0, max_iter=3000, random_state=42)
            )
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cross_validate_models(
    models: dict,
    X_train,
    y_train,
    cv: int = 5,
    scoring: str = "f1",
) -> dict:
    """Run stratified k-fold CV on every model; return mean/std scores."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    results = {}
    for name, pipeline in models.items():
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=skf, scoring=scoring, n_jobs=-1
        )
        results[name] = {
            "f1_mean": scores.mean(),
            "f1_std": scores.std(),
            "scores": scores,
        }
        print(f"  {name:45s}  F1 = {scores.mean():.4f} ± {scores.std():.4f}")
    return results


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_logistic_regression(X_train, y_train) -> Pipeline:
    """Grid search over TF-IDF + LogisticRegression parameters."""
    pipeline = build_pipeline(
        LogisticRegression(max_iter=2000, random_state=42)
    )
    param_grid = {
        "tfidf__max_features": [10_000, 20_000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.1, 1.0, 10.0],
        "clf__penalty": ["l1", "l2"],
        "clf__solver": ["liblinear"],
    }
    gs = GridSearchCV(
        pipeline, param_grid,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="f1", n_jobs=1, verbose=1,
    )
    gs.fit(X_train, y_train)
    print(f"\nBest params : {gs.best_params_}")
    print(f"Best F1     : {gs.best_score_:.4f}")
    return gs.best_estimator_


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def save_model(model, path: str):
    joblib.dump(model, path)
    print(f"Model saved: {path}")


def load_model(path: str):
    model = joblib.load(path)
    print(f"Model loaded: {path}")
    return model


# ---------------------------------------------------------------------------
# Timed fit helper
# ---------------------------------------------------------------------------

def fit_and_time(pipeline: Pipeline, X_train, y_train) -> float:
    """Fit a pipeline and return elapsed wall-clock seconds."""
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    return time.perf_counter() - t0
