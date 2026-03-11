from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, roc_auc_score, f1_score
import pandas as pd
import numpy as np
from sklearn.svm import SVC



def train_logistic_regression(X, y, n_splits=10, random_state=42):
    """
    Train logistic regression with stratified k-fold cross-validation
    and GridSearchCV hyperparameter tuning.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (samples x features)
    y : pd.Series
        Binary target labels (e.g. 'midgut' / 'non-midgut')
    n_splits : int
        Number of CV folds (default 10 for small n)
    random_state : int

    Returns
    -------
    results : dict
        CV scores, fitted pipeline, summary, and best params
    """
    pipeline = Pipeline([
    ("model", LogisticRegression(max_iter=1000, random_state=random_state))
    ])

    #Cross validation setup
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    #Hyperparameter grid for tuning
    param_grid = {
        "model__C":       [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "model__penalty": ["l1", "l2"],
        "model__solver":  ["liblinear", "saga"]
    }

    scoring = {
        "accuracy": "accuracy",
        "roc_auc":  "roc_auc",
        "f1":  make_scorer(f1_score, pos_label="midgut")
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
        n_jobs=-1
    )
    grid_search.fit(X, y)

    best_params = grid_search.best_params_
    print(f"Best params:  {best_params}")
    "across all folds, this was the best average AUC achieved by any hyperparameter combination tested."
    print(f"Best AUC:     {grid_search.best_score_:.3f}")

    # Re-run cross_validate with best pipeline for full scoring breakdown
    best_pipeline = grid_search.best_estimator_
    cv_results = cross_validate(best_pipeline, X, y, cv=cv, scoring=scoring, return_train_score=True)

    # Summary table
    summary = pd.DataFrame({
        metric: {
            "mean": np.mean(cv_results[f"test_{metric}"]),
            "std":  np.std(cv_results[f"test_{metric}"])
        }
        for metric in scoring
    }).T

    print("\nLogistic Regression CV Results:")
    print(summary.round(3))

    # Fit final model on all data
    best_pipeline.fit(X, y)

    return {
        "pipeline":    best_pipeline,
        "cv_results":  cv_results,
        "summary":     summary,
        "best_params": best_params
    }










def train_random_forest(X, y, n_splits=5, random_state=42):
    """
    Train Random Forest with stratified k-fold cross-validation
    and hyperparameter tuning via GridSearchCV.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (samples x features)
    y : pd.Series
        Binary target labels (e.g. 'midgut' / 'non-midgut')
    n_splits : int
        Number of CV folds
    random_state : int

    Returns
    -------
    results : dict
        CV scores, fitted pipeline, summary, feature importances, and best params
    """
    pipeline = Pipeline([
        ("model", RandomForestClassifier(
            random_state=random_state,
            class_weight="balanced"
        ))
    ])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scoring = {
        "accuracy": "accuracy",
        "roc_auc":  "roc_auc",
        "f1":       make_scorer(f1_score, pos_label="midgut")
    }

    param_grid = {
        "model__n_estimators":      [50, 100, 200, 500],
        "model__max_depth":         [None, 3, 5, 10],
        "model__max_features":      ["sqrt", "log2", 0.5],
        "model__min_samples_split": [2, 5, 10]
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
        n_jobs=-1
    )
    grid_search.fit(X, y)

    best_params = grid_search.best_params_
    print(f"Best params:  {best_params}")
    print(f"Best AUC:     {grid_search.best_score_:.3f}")

    best_pipeline = grid_search.best_estimator_
    cv_results = cross_validate(best_pipeline, X, y, cv=cv, scoring=scoring, return_train_score=True)

    # Summary table
    summary = pd.DataFrame({
        metric: {
            "mean": np.mean(cv_results[f"test_{metric}"]),
            "std":  np.std(cv_results[f"test_{metric}"])
        }
        for metric in scoring
    }).T

    print("\nRandom Forest CV Results:")
    print(summary.round(3))

    # Fit final model on all data
    best_pipeline.fit(X, y)

    # Feature importances
    model = best_pipeline.named_steps["model"]
    importances = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    print("\nFeature Importances:")
    print(importances.round(3))

    return {
        "pipeline":    best_pipeline,
        "cv_results":  cv_results,
        "summary":     summary,
        "best_params": best_params,
        "importances": importances
    }




def train_svm(X, y, n_splits=5, random_state=42):
    """
    Train SVM with RBF kernel and stratified k-fold cross-validation
    and hyperparameter tuning via GridSearchCV.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (samples x features)
    y : pd.Series
        Binary target labels (e.g. 'midgut' / 'non-midgut')
    n_splits : int
        Number of CV folds
    random_state : int

    Returns
    -------
    results : dict
        CV scores, fitted pipeline, summary, and best params
    """
    pipeline = Pipeline([
        ("model", SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=random_state
        ))
    ])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scoring = {
        "accuracy": "accuracy",
        "roc_auc":  "roc_auc",
        "f1":       make_scorer(f1_score, pos_label="midgut")
    }

    param_grid = {
        "model__C":     [0.01, 0.1, 1.0, 10.0, 100.0],
        "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1.0]
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
        n_jobs=-1
    )
    grid_search.fit(X, y)

    best_params = grid_search.best_params_
    print(f"Best params:  {best_params}")
    print(f"Best AUC:     {grid_search.best_score_:.3f}")

    best_pipeline = grid_search.best_estimator_
    cv_results = cross_validate(best_pipeline, X, y, cv=cv, scoring=scoring, return_train_score=True)

    # Summary table
    summary = pd.DataFrame({
        metric: {
            "mean": np.mean(cv_results[f"test_{metric}"]),
            "std":  np.std(cv_results[f"test_{metric}"])
        }
        for metric in scoring
    }).T

    print("\nSVM (RBF) CV Results:")
    print(summary.round(3))

    # Fit final model on all data
    best_pipeline.fit(X, y)

    return {
        "pipeline":    best_pipeline,
        "cv_results":  cv_results,
        "summary":     summary,
        "best_params": best_params
    }