"""
Quick-fit 50 sklearn models (one per catalog id in models.json) for demo predictions.
Run:  python -m neuralhub_py.train_50_models
Takes ~10–30s depending on CPU. Outputs joblibs under neuralhub_py/data/trained/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import ConvergenceWarning
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
MODELS_JSON = ROOT / "data" / "models.json"
OUT_DIR = ROOT / "data" / "trained"


def _train_one(meta: dict) -> tuple[object, np.ndarray, str]:
    mid = int(meta["id"])
    cat = meta.get("category") or "Classification"
    rs = mid  # reproducible per model

    if cat == "Regression":
        X, y = make_regression(n_samples=100, n_features=10, noise=8.0, random_state=rs)
        est = Ridge(alpha=1.0)
        est.fit(X, y)
        kind = "reg"
    elif cat == "Classification":
        X, y = make_classification(
            n_samples=150,
            n_features=12,
            n_informative=8,
            n_redundant=2,
            random_state=rs,
        )
        # vary estimator by id for speed diversity
        if mid % 3 == 0:
            est = LogisticRegression(max_iter=300, random_state=rs)
        elif mid % 3 == 1:
            est = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=rs)
        else:
            est = SVC(kernel="rbf", probability=True, random_state=rs)
        est.fit(X, y)
        kind = "cls"
    elif cat == "Clustering":
        X, _ = make_classification(n_samples=120, n_features=10, random_state=rs)
        est = KMeans(n_clusters=4, random_state=rs, n_init=10)
        est.fit(X)
        kind = "cluster"
    elif cat == "Dimensionality Reduction":
        X, _ = make_classification(n_samples=100, n_features=16, random_state=rs)
        est = PCA(n_components=3, random_state=rs)
        est.fit(X)
        kind = "pca"
    elif cat == "Deep Learning":
        X, y = make_classification(n_samples=200, n_features=14, random_state=rs)
        est = MLPClassifier(hidden_layer_sizes=(24, 12), max_iter=250, random_state=rs)
        est.fit(X, y)
        kind = "cls"
    elif cat == "Reinforcement Learning":
        X, y = make_classification(n_samples=100, n_features=8, random_state=rs)
        est = ExtraTreesClassifier(n_estimators=40, random_state=rs)
        est.fit(X, y)
        kind = "cls"
    else:
        X, y = make_classification(n_samples=100, n_features=10, random_state=rs)
        est = LogisticRegression(max_iter=250, random_state=rs)
        est.fit(X, y)
        kind = "cls"

    X_demo = X[:1].copy()
    return est, X_demo, kind


def main() -> int:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if not MODELS_JSON.is_file():
        print("Missing", MODELS_JSON, file=sys.stderr)
        return 1
    models = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    if len(models) != 50:
        print(f"Expected 50 models in JSON, got {len(models)}", file=sys.stderr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for meta in models:
        mid = int(meta["id"])
        est, X_demo, kind = _train_one(meta)
        path = OUT_DIR / f"m{mid}.joblib"
        joblib.dump({"estimator": est, "X_demo": X_demo, "kind": kind, "category": meta.get("category")}, path)
        ok += 1
        print(f"trained id={mid} kind={kind} -> {path.name}")
    print(f"Done: {ok} models saved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
