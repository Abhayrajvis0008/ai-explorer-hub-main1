"""Train sklearn models from an uploaded CSV and return metrics."""
from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any

SESSION_DIR = Path(__file__).resolve().parent / "data" / "csv_train_sessions"


def _is_train_session_id(s: str) -> bool:
    import re

    return bool(re.match(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", (s or "").strip(), re.I))

# algorithm_key -> (factory callable, "classification" | "regression")
def _build_algorithms() -> dict[str, tuple[Any, str]]:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    return {
        "logistic_regression": (lambda: LogisticRegression(max_iter=500, random_state=42), "classification"),
        "random_forest_classifier": (lambda: RandomForestClassifier(n_estimators=80, random_state=42), "classification"),
        "gradient_boosting_classifier": (lambda: GradientBoostingClassifier(random_state=42), "classification"),
        "svc_rbf": (lambda: SVC(kernel="rbf", probability=True, random_state=42), "classification"),
        "decision_tree_classifier": (lambda: DecisionTreeClassifier(random_state=42), "classification"),
        "ridge_regression": (lambda: Ridge(alpha=1.0, random_state=42), "regression"),
        "random_forest_regressor": (lambda: RandomForestRegressor(n_estimators=80, random_state=42), "regression"),
        "gradient_boosting_regressor": (lambda: GradientBoostingRegressor(random_state=42), "regression"),
        "svr_rbf": (lambda: SVR(kernel="rbf"), "regression"),
        "decision_tree_regressor": (lambda: DecisionTreeRegressor(random_state=42), "regression"),
    }


ALGORITHMS = _build_algorithms()

ALGO_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest_classifier": "Random Forest (Classifier)",
    "gradient_boosting_classifier": "Gradient Boosting (Classifier)",
    "svc_rbf": "SVM RBF (Classifier)",
    "decision_tree_classifier": "Decision Tree (Classifier)",
    "ridge_regression": "Ridge Regression",
    "random_forest_regressor": "Random Forest (Regressor)",
    "gradient_boosting_regressor": "Gradient Boosting (Regressor)",
    "svr_rbf": "SVR RBF (Regressor)",
    "decision_tree_regressor": "Decision Tree (Regressor)",
}


def list_algorithms_ui() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for key, (_, task) in ALGORITHMS.items():
        out.append({"value": key, "label": ALGO_LABELS.get(key, key), "task": task})
    return out


def run_csv_training(
    file_bytes: bytes,
    algorithm: str,
    target_column: str,
    feature_columns: list[str] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Train on CSV bytes. feature_columns=None means all columns except target.
    Returns (payload_dict, error_message).
    """
    algorithm = (algorithm or "").strip()
    target_column = (target_column or "").strip()
    if not file_bytes:
        return None, "Empty file."
    if algorithm not in ALGORITHMS:
        return None, f"Unknown algorithm: {algorithm}"
    if not target_column:
        return None, "Select target column."

    try:
        import numpy as np
        import pandas as pd
    except ImportError as e:
        return None, f"Missing dependency: {e}"

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:  # noqa: BLE001
        return None, f"Could not read CSV: {e}"

    if df.empty or len(df.columns) < 2:
        return None, "CSV needs at least 2 columns and 1 data row."

    if target_column not in df.columns:
        return None, f"Target column not found: {target_column}"

    _, task = ALGORITHMS[algorithm]

    if feature_columns is not None and len(feature_columns) == 0:
        return None, "Select at least one feature column, or leave empty to use all except target."

    if feature_columns:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            return None, f"Unknown feature columns: {missing}"
        if target_column in feature_columns:
            return None, "Target column cannot be in feature list."
        feat_cols = list(feature_columns)
    else:
        feat_cols = [c for c in df.columns if c != target_column]

    if not feat_cols:
        return None, "No feature columns available."

    df = df[feat_cols + [target_column]].copy()
    df = df.dropna()
    if len(df) < 10:
        return None, f"Need at least 10 rows after removing missing values (got {len(df)})."

    y_raw = df[target_column]
    X_raw = df[feat_cols]

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
    )
    from sklearn.preprocessing import LabelEncoder

    X = pd.get_dummies(X_raw, drop_first=True)
    feature_names_after_encoding = list(X.columns)

    le_y: LabelEncoder | None = None
    target_classes: list[str] | None = None
    if task == "classification":
        if y_raw.dtype == object or str(y_raw.dtype).startswith("string"):
            le_y = LabelEncoder()
            y = le_y.fit_transform(y_raw.astype(str))
            target_classes = [str(x) for x in le_y.classes_.tolist()]
        else:
            y = y_raw.values.astype(int)
            if len(np.unique(y)) < 2:
                return None, "Classification needs at least 2 classes in target."
            target_classes = [str(x) for x in np.unique(y)]
    else:
        try:
            y = y_raw.astype(float).values
        except Exception:
            return None, "Regression target must be numeric."

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y if task == "classification" and len(np.unique(y)) > 1 else None
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    factory, _ = ALGORITHMS[algorithm]
    est = factory()
    try:
        est.fit(X_train, y_train)
    except Exception as e:  # noqa: BLE001
        return None, f"Training failed: {e}"

    out: dict[str, Any] = {
        "task": task,
        "algorithm": algorithm,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_column": target_column,
        "feature_columns_input": feat_cols,
        "features_after_encoding": feature_names_after_encoding,
    }

    if task == "classification":
        y_pred = est.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        out["metrics"] = {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_score": round(f1, 6),
        }
        try:
            rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            out["classification_report"] = rep
        except Exception:
            pass
        if target_classes is not None:
            out["target_classes"] = target_classes
    else:
        y_pred = est.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        out["metrics"] = {
            "r2_score": round(r2, 6),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
        }

    try:
        import joblib
    except ImportError:
        return out, None

    y_unique_list: list[float] = []
    if task == "regression":
        y_unique_list = [float(x) for x in sorted(np.unique(y).tolist())]

    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    train_session_id = str(uuid.uuid4())
    bundle_path = SESSION_DIR / f"{train_session_id}.joblib"
    bundle = {
        "estimator": est,
        "feature_columns_orig": feat_cols,
        "feature_names_after_encoding": feature_names_after_encoding,
        "task": task,
        "label_encoder_y": le_y,
        "target_classes": target_classes,
        "target_column": target_column,
        "y_unique_regression": y_unique_list,
    }
    try:
        joblib.dump(bundle, bundle_path)
        out["train_session_id"] = train_session_id
    except Exception:
        pass

    return out, None


def predict_from_train_session(train_session_id: str, raw_values: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Load saved session; one row prediction. raw_values keys = original feature column names."""
    tid = (train_session_id or "").strip()
    if not _is_train_session_id(tid):
        return None, "Invalid session."
    path = SESSION_DIR / f"{tid}.joblib"
    if not path.is_file():
        return None, "Session expired or not found. Train again."

    try:
        import joblib
        import numpy as np
        import pandas as pd
    except ImportError as e:
        return None, str(e)

    try:
        bundle = joblib.load(path)
    except Exception as e:  # noqa: BLE001
        return None, f"Could not load model: {e}"

    est = bundle["estimator"]
    feat_cols: list[str] = bundle["feature_columns_orig"]
    cols_enc: list[str] = bundle["feature_names_after_encoding"]
    task: str = bundle["task"]
    le_y = bundle.get("label_encoder_y")

    row: dict[str, Any] = {}
    for c in feat_cols:
        if c not in raw_values:
            return None, f"Missing value for feature: {c}"
        v = raw_values[c]
        if v is None or (isinstance(v, str) and not str(v).strip()):
            return None, f"Empty value for feature: {c}"
        s = str(v).strip()
        try:
            row[c] = float(s) if "." in s or "e" in s.lower() or "E" in s else int(s)
        except ValueError:
            try:
                row[c] = float(s)
            except ValueError:
                row[c] = s

    df = pd.DataFrame([row])
    X = pd.get_dummies(df, drop_first=True)
    X = X.reindex(columns=cols_enc, fill_value=0)

    try:
        pred = est.predict(X)[0]
    except Exception as e:  # noqa: BLE001
        return None, f"Prediction failed: {e}"

    def _json_scalar(val: Any) -> Any:
        try:
            import numpy as np

            if isinstance(val, np.generic):
                return val.item()
        except Exception:
            pass
        return val

    pred_clean = _json_scalar(pred)

    def _fmt_reg_float(v: float) -> str:
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        return s if s else "0"

    y_uniq: list[float] = list(bundle.get("y_unique_regression") or [])

    if task == "classification":
        if le_y is not None:
            try:
                label = le_y.inverse_transform(np.array([int(round(float(pred_clean)))], dtype=int))[0]
                pred_str = str(label)
            except Exception:
                pred_str = str(pred_clean)
        else:
            pred_str = str(int(pred_clean)) if isinstance(pred_clean, (int, float)) else str(pred_clean)
    else:
        fv = float(pred_clean)
        if y_uniq:
            arr = np.array(y_uniq, dtype=float)
            span = float(arr.max() - arr.min())
            discrete = bool(np.allclose(arr, np.round(arr)) and span <= 10.0)
            if discrete:
                pred_str = str(int(round(fv)))
            else:
                pred_str = _fmt_reg_float(fv)
        else:
            pred_str = _fmt_reg_float(fv)

    return {"prediction": pred_str, "task": task}, None
