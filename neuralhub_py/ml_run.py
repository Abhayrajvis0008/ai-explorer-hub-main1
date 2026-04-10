"""Load quick-trained joblibs and format a one-line demo prediction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

_TRAINED = Path(__file__).resolve().parent / "data" / "trained"
_STATIC = Path(__file__).resolve().parent / "static"


def _load_estimator_bundle(model_id: int, model_meta: dict | None = None) -> tuple[Any, int, str] | None:
    """Return (estimator, n_features, kind) or None."""
    path = _TRAINED / f"m{model_id}.joblib"
    if path.is_file():
        try:
            import joblib
        except ImportError:
            return None
        try:
            bundle = joblib.load(path)
            est = bundle["estimator"]
            x_demo = bundle["X_demo"]
            n_feat = int(x_demo.shape[1])
            kind = str(bundle.get("kind", "cls"))
            return est, n_feat, kind
        except Exception:
            return None
    if model_meta and model_meta.get("model_file"):
        rel = str(model_meta["model_file"]).replace("\\", "/")
        up = _STATIC / rel
        if not up.is_file():
            return None
        try:
            import joblib
        except ImportError:
            return None
        try:
            obj = joblib.load(up)
        except Exception:
            try:
                import pickle

                obj = pickle.loads(up.read_bytes())
            except Exception:
                return None
        if isinstance(obj, dict) and "estimator" in obj:
            est = obj["estimator"]
            xd = obj.get("X_demo")
            if xd is not None:
                import numpy as np

                n_feat = int(np.asarray(xd).shape[1])
            else:
                n_feat = getattr(est, "n_features_in_", None)
                if n_feat is None:
                    return None
            kind = str(obj.get("kind", "cls"))
            return est, int(n_feat), kind
        est = obj
        n_feat = getattr(est, "n_features_in_", None)
        if n_feat is None:
            return None
        return est, int(n_feat), "cls"
    return None


def get_predict_meta(model_id: int, model_meta: dict | None = None) -> dict[str, Any]:
    loaded = _load_estimator_bundle(model_id, model_meta)
    if not loaded:
        return {
            "trained": False,
            "n_features": None,
            "kind": None,
            "message": "Trained artifact missing. For built-ins run: python -m neuralhub_py.train_50_models",
        }
    _est, n_feat, kind = loaded
    return {"trained": True, "n_features": n_feat, "kind": kind, "message": None}


def predict_from_user_features(
    model_id: int, model_meta: dict | None, features: list[float]
) -> tuple[str | None, str | None]:
    loaded = _load_estimator_bundle(model_id, model_meta)
    if not loaded:
        return (
            None,
            "No loadable model found. For catalog models run: python -m neuralhub_py.train_50_models. "
            "For uploaded models, use sklearn-compatible .pkl / .joblib.",
        )
    est, n_feat, kind = loaded
    if len(features) != n_feat:
        return None, f"Expected exactly {n_feat} numbers (comma-separated), you sent {len(features)}."
    try:
        import numpy as np
    except ImportError:
        return None, "numpy required for prediction"
    x = np.asarray(features, dtype=float).reshape(1, -1)
    try:
        if kind == "reg":
            v = float(est.predict(x)[0])
            return f"Prediction: {v:.6f}", None
        if kind == "cluster":
            lab = int(est.predict(x)[0])
            return f"Cluster assignment: {lab}", None
        if kind == "pca":
            t = est.transform(x)[0]
            return f"Transformed vector (first 5 values): {t[:5].tolist()}", None
        if kind == "cls":
            pred = est.predict(x)[0]
            line = f"Class prediction: {int(pred)}"
            if hasattr(est, "predict_proba"):
                proba = est.predict_proba(x)[0]
                conf = float(np.max(proba))
                line += f" (confidence: {conf:.2%})"
            return line, None
        out = est.predict(x)
        return f"Output: {out!r}", None
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def predict_from_artifact(model_id: int) -> str | None:
    path = _TRAINED / f"m{model_id}.joblib"
    if not path.is_file():
        return None
    try:
        import joblib
        import numpy as np
    except ImportError:
        return None
    bundle = joblib.load(path)
    est = bundle["estimator"]
    X = bundle["X_demo"]
    kind = bundle.get("kind", "cls")
    cat = bundle.get("category", "")

    if kind == "reg":
        v = float(est.predict(X)[0])
        return f"Prediction: {v:.4f} (demo regression on synthetic data)"
    if kind == "cluster":
        lab = int(est.predict(X)[0])
        return f"Cluster assignment: {lab} (KMeans demo, synthetic features)"
    if kind == "pca":
        t = est.transform(X)[0]
        return f"PCA embedding (first comp): {float(t[0]):.4f} (demo)"
    if kind == "cls":
        pred = est.predict(X)[0]
        line = f"Class prediction: {int(pred)}"
        if hasattr(est, "predict_proba"):
            proba = est.predict_proba(X)[0]
            conf = float(np.max(proba))
            line += f" (confidence: {conf:.2%})"
        acc_note = f" [catalog metric: see card]" if cat else ""
        return line + acc_note
    return f"Output: {est.predict(X)!r}"
