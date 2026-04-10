"""NeuralHub Flask app — Python templates + same data as the React project."""
from __future__ import annotations

import csv
import io
import os
import pickle
import random
import re
from datetime import datetime, timezone
import secrets
import threading
import uuid
from functools import wraps
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from supabase import create_client
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from neuralhub_py.data.competitions import COMPETITIONS, MEDAL_CLASS, STATUS_CLASS
from neuralhub_py import data_io
from neuralhub_py.csv_train import SESSION_DIR as CSV_TRAIN_SESSION_DIR
from neuralhub_py.csv_train import list_algorithms_ui, predict_from_train_session, run_csv_training
from neuralhub_py.ml_run import get_predict_meta, predict_from_user_features, predict_from_artifact

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
LOCAL_USERS_FILE = APP_DIR / "data" / "local_users.json"
MODEL_UPLOAD_DIR = APP_DIR / "static" / "uploads" / "models"
TRAINED_MODEL_DIR = APP_DIR / "data" / "trained"
_local_users_lock = threading.Lock()
ALLOWED_MODEL_EXTENSIONS = {".joblib", ".pkl", ".onnx"}


def _load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path)


_load_env()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _human_time(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        sec = (now - dt).total_seconds()
        if sec < 45:
            return "just now"
        if sec < 3600:
            m = max(1, int(sec // 60))
            return f"{m} min ago"
        if sec < 86400:
            h = max(1, int(sec // 3600))
            return f"{h} hr ago"
        if sec < 86400 * 7:
            d = int(sec // 86400)
            return "1 day ago" if d == 1 else f"{d} days ago"
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        s = str(iso)
        return s[:28] + ("…" if len(s) > 28 else "")


def _activity_primary_label(ev: dict) -> str:
    t = ev.get("type")
    if t == "csv_train":
        a = ev.get("algorithm") or "train"
        return f'{str(a).replace("_", " ").title()} · CSV train'
    if t == "csv_predict":
        return "CSV prediction"
    if t == "model_upload":
        return ev.get("name") or "Model upload"
    if t == "dataset_upload":
        return ev.get("name") or "Dataset upload"
    if t == "catalog_predict":
        mn = ev.get("model_name") or f"Model #{ev.get('model_id')}"
        return f"Predict · {mn}"
    if t == "run_model_card":
        mn = ev.get("model_name") or f"Model #{ev.get('model_id')}"
        return f"Quick run · {mn}"
    return str(t or "activity").replace("_", " ").title()


def _activity_badge_summary(ev: dict) -> str:
    t = ev.get("type")
    if t == "csv_train":
        task = ev.get("task") or ""
        m = ev.get("metrics") or {}
        if task == "classification":
            acc = m.get("accuracy")
            if isinstance(acc, (int, float)):
                pct = acc * 100 if acc <= 1 else acc
                return f"Accuracy: {pct:.1f}%"
            return "Classification"
        r2 = m.get("r2_score")
        rmse = m.get("rmse")
        parts: list[str] = []
        if isinstance(r2, (int, float)):
            r2disp = r2 * 100 if abs(r2) <= 1.0 else r2
            parts.append(f"R²: {r2disp:.2f}%")
        if isinstance(rmse, (int, float)):
            parts.append(f"RMSE: {rmse:.4g}")
        return " · ".join(parts) if parts else "Regression"
    if t == "csv_predict":
        pred = ev.get("prediction")
        return f"Pred: {pred}" if pred is not None else "CSV predict"
    if t in ("model_upload", "dataset_upload"):
        return "Uploaded"
    if t == "catalog_predict":
        s = (ev.get("result_summary") or "").strip()
        return (s[:72] + "…") if len(s) > 72 else (s or "API predict")
    if t == "run_model_card":
        s = (ev.get("result_summary") or "").strip()
        return (s[:72] + "…") if len(s) > 72 else (s or "Run")
    return str(t or "Event").replace("_", " ")


def _activity_detail_lines(ev: dict) -> list[str]:
    lines: list[str] = []
    t = ev.get("type")
    if t == "csv_train":
        if ev.get("task"):
            lines.append(f"Task: {ev['task']}")
        if ev.get("target_column"):
            lines.append(f"Target: {ev['target_column']}")
        if ev.get("n_rows") is not None:
            lines.append(
                f"Rows: {ev['n_rows']} · train {ev.get('n_train')} · test {ev.get('n_test')}"
            )
        feats = ev.get("feature_columns") or []
        if feats:
            preview = ", ".join(str(x) for x in feats[:14])
            if len(feats) > 14:
                preview += f", +{len(feats) - 14} more"
            lines.append(f"Features ({len(feats)}): {preview}")
        tid = ev.get("train_session_id")
        if tid:
            lines.append(f"Session: {tid}")
        m = ev.get("metrics") or {}
        if ev.get("task") == "classification":
            for key, lab in (
                ("accuracy", "Accuracy"),
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1_score", "F1"),
            ):
                v = m.get(key)
                if isinstance(v, (int, float)):
                    pct = v * 100 if v <= 1 else v
                    lines.append(f"{lab}: {pct:.2f}%")
        elif ev.get("task") == "regression":
            r2 = m.get("r2_score")
            if isinstance(r2, (int, float)):
                rd = r2 * 100 if abs(r2) <= 1.0 else r2
                lines.append(f"R²: {rd:.2f}%")
            for key, lab in (("rmse", "RMSE"), ("mae", "MAE")):
                v = m.get(key)
                if isinstance(v, (int, float)):
                    lines.append(f"{lab}: {v:.6g}")
    elif t == "csv_predict":
        if ev.get("task"):
            lines.append(f"Task: {ev['task']}")
        if ev.get("prediction") is not None:
            lines.append(f"Prediction: {ev['prediction']}")
        tid = ev.get("train_session_id")
        if tid:
            lines.append(f"Session: {tid}")
    elif t == "model_upload":
        if ev.get("algorithm_used"):
            lines.append(f"Algorithm: {ev['algorithm_used']}")
        if ev.get("model_id") is not None:
            lines.append(f"Catalog ID: {ev['model_id']}")
    elif t == "dataset_upload":
        if ev.get("rows"):
            rows_l = ev.get("rows")
            lines.append(f"Rows: {rows_l}")
        if ev.get("dataset_id") is not None:
            lines.append(f"Catalog ID: {ev['dataset_id']}")
    elif t in ("catalog_predict", "run_model_card"):
        r = (ev.get("result_summary") or "").strip() or "—"
        lines.append(r if len(r) <= 280 else r[:277] + "…")
    return lines


def _append_activity(user_id: str | None, entry: dict) -> None:
    uid = str(user_id or "").strip()
    if not uid:
        return
    row = dict(entry)
    row["user_id"] = uid
    if "at" not in row:
        row["at"] = _utc_now_iso()
    data_io.append_user_activity(row)


def all_models_data() -> list:
    return data_io.all_models_merged()


def all_datasets_data() -> list:
    return data_io.all_datasets_merged()


def _safe_filename(name: str) -> str:
    base = re.sub(r"[^\w\s\-]", "", (name or "dataset").strip())[:80] or "dataset"
    return base.replace(" ", "_")


def _parse_preview_csv(text: str) -> list:
    if not text or not text.strip():
        return []
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rows.append([p.strip() for p in ln.split(",")])
    return rows


def _human_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(max(0, num_bytes))
    idx = 0
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024
        idx += 1
    return f"{size:.1f} {units[idx]}" if idx > 0 else f"{int(size)} {units[idx]}"


def _ingest_uploaded_csv(file_obj: Any) -> tuple[str, int, str, list]:
    raw = file_obj.read() or b""
    text = raw.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    preview: list[list[str]] = []
    total_rows = 0
    max_cols = 0
    for row in reader:
        total_rows += 1
        max_cols = max(max_cols, len(row))
        if len(preview) < 6:
            preview.append([str(x) for x in row])
    if not preview:
        preview = [["Column A", "Column B"], ["—", "—"], ["—", "—"]]
    rows_label = f"{total_rows:,}"
    return rows_label, max_cols, _human_size(len(raw)), preview


def supabase_client():
    url = os.environ.get("VITE_SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    key = os.environ.get("VITE_SUPABASE_PUBLISHABLE_KEY") or os.environ.get("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def _read_local_users() -> list[dict]:
    if not LOCAL_USERS_FILE.is_file():
        return []
    try:
        import json

        data = json.loads(LOCAL_USERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_local_users(users: list[dict]) -> None:
    import json

    LOCAL_USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LOCAL_USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LOCAL_USERS_FILE)


def _ensure_local_users_file() -> None:
    if not LOCAL_USERS_FILE.is_file():
        _write_local_users([])


def _get_local_user(email: str) -> dict | None:
    email_l = (email or "").strip().lower()
    for user in _read_local_users():
        if (user.get("email") or "").strip().lower() == email_l:
            return user
    return None


def _create_local_user(name: str, email: str, password: str) -> tuple[bool, str]:
    if not email or not password:
        return False, "Email and password are required."
    with _local_users_lock:
        users = _read_local_users()
        email_l = email.strip().lower()
        if any((u.get("email") or "").strip().lower() == email_l for u in users):
            return False, "Email already registered."
        users.append(
            {
                "id": f"local-{uuid.uuid4()}",
                "name": name.strip(),
                "email": email.strip(),
                "password_hash": generate_password_hash(password),
                "provider": "local",
            }
        )
        _write_local_users(users)
    return True, ""


def ensure_csrf_token() -> None:
    if not session.get("csrf_token"):
        session["csrf_token"] = secrets.token_urlsafe(32)


def validate_csrf() -> None:
    if request.form.get("csrf_token") != session.get("csrf_token"):
        abort(400)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return jsonify({"error": "Login required. Please sign in to train models."}), 401
        return view(*args, **kwargs)

    return wrapped


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(APP_DIR / "templates"),
        static_folder=str(APP_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    app.secret_key = os.environ.get("SECRET_KEY", "dev-neuralhub-change-in-production")
    data_io.ensure_custom_files_exist()
    _ensure_local_users_file()
    MODEL_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CSV_TRAIN_SESSION_DIR.mkdir(parents=True, exist_ok=True)

    @app.before_request
    def _before():
        ensure_csrf_token()

    @app.context_processor
    def _ctx():
        return {
            "csrf_token": session.get("csrf_token", ""),
            "user": (
                {"id": session.get("user_id"), "email": session.get("email")}
                if session.get("user_id")
                else None
            ),
        }

    preview_models = [
        {"name": "Linear Regression", "desc": "Predict continuous values"},
        {"name": "Random Forest", "desc": "Ensemble learning classifier"},
        {"name": "SVM", "desc": "Support Vector Machines"},
        {"name": "KNN", "desc": "K-Nearest Neighbors"},
    ]
    preview_datasets = [
        {"name": "Student Performance", "rows": "1,000+", "type": "Classification"},
        {"name": "Stock Market", "rows": "5,000+", "type": "Time Series"},
        {"name": "Sentiment Analysis", "rows": "10,000+", "type": "NLP"},
    ]

    @app.get("/")
    def index():
        n_models = len(all_models_data())
        n_datasets = len(all_datasets_data())
        return render_template(
            "index.html",
            preview_models=preview_models,
            preview_datasets=preview_datasets,
            n_models=n_models,
            n_datasets=n_datasets,
        )

    @app.get("/models")
    def models():
        q = (request.args.get("q") or "").strip()
        category = (request.args.get("category") or "All").strip()
        rows = all_models_data()
        if category != "All":
            rows = [m for m in rows if m.get("category") == category]
        if q:
            ql = q.lower()
            rows = [
                m
                for m in rows
                if ql in (m.get("name") or "").lower()
                or ql in (m.get("trainedOn") or "").lower()
                or ql in (m.get("desc") or "").lower()
                or ql in (m.get("category") or "").lower()
            ]
        cats = ["All"] + sorted({m["category"] for m in all_models_data()})
        return render_template(
            "models.html",
            filtered=rows,
            categories=cats,
            q=q,
            category=category,
            total_count=len(all_models_data()),
        )

    @app.get("/datasets")
    def datasets():
        q = (request.args.get("q") or "").strip()
        dtype = (request.args.get("type") or "All").strip()
        rows = all_datasets_data()
        if dtype != "All":
            rows = [d for d in rows if d.get("type") == dtype]
        if q:
            ql = q.lower()
            rows = [
                d
                for d in rows
                if ql in (d.get("name") or "").lower() or ql in (d.get("desc") or "").lower() or ql in (d.get("type") or "").lower()
            ]
        types_ = ["All"] + sorted({d["type"] for d in all_datasets_data()})
        return render_template(
            "datasets.html",
            filtered=rows,
            types=types_,
            q=q,
            dtype=dtype,
            total_count=len(all_datasets_data()),
        )

    @app.get("/competitions")
    def competitions():
        return render_template(
            "competitions.html",
            competitions=COMPETITIONS,
            status_class=STATUS_CLASS,
            medal_class=MEDAL_CLASS,
        )

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            validate_csrf()
            email = (request.form.get("email") or "").strip()
            password = request.form.get("password") or ""
            local_user = _get_local_user(email)
            if local_user and check_password_hash(local_user.get("password_hash") or "", password):
                session["user_id"] = local_user.get("id")
                session["email"] = local_user.get("email")
                session["access_token"] = None
                session["refresh_token"] = None
                flash("Welcome back!", "success")
                nxt = request.args.get("next") or url_for("dashboard")
                if not nxt.startswith("/"):
                    nxt = url_for("dashboard")
                return redirect(nxt)
            client = supabase_client()
            if not client:
                flash("Invalid email or password", "error")
                return render_template("login.html")
            try:
                res = client.auth.sign_in_with_password({"email": email, "password": password})
            except Exception as e:  # noqa: BLE001
                flash(getattr(e, "message", None) or str(e) or "Login failed", "error")
                return render_template("login.html")
            sess = getattr(res, "session", None)
            user = getattr(res, "user", None)
            if not sess or not user:
                flash("Invalid email or password", "error")
                return render_template("login.html")
            session["user_id"] = user.id
            session["email"] = user.email
            session["access_token"] = sess.access_token
            session["refresh_token"] = getattr(sess, "refresh_token", None)
            flash("Welcome back!", "success")
            nxt = request.args.get("next") or url_for("dashboard")
            if not nxt.startswith("/"):
                nxt = url_for("dashboard")
            return redirect(nxt)
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            validate_csrf()
            name = (request.form.get("name") or "").strip()
            email = (request.form.get("email") or "").strip()
            password = request.form.get("password") or ""
            if _get_local_user(email):
                flash("Email already registered. Please login.", "error")
                return render_template("register.html")
            client = supabase_client()
            if client:
                try:
                    client.auth.sign_up(
                        {
                            "email": email,
                            "password": password,
                            "options": {"data": {"full_name": name}},
                        }
                    )
                except Exception as e:  # noqa: BLE001
                    flash(getattr(e, "message", None) or str(e) or "Registration failed", "error")
                    return render_template("register.html")
            ok, msg = _create_local_user(name, email, password)
            if not ok:
                flash(msg or "Registration failed", "error")
                return render_template("register.html")
            flash("Account created successfully. You can login now.", "success")
            return redirect(url_for("login"))
        return render_template("register.html")

    @app.post("/logout")
    def logout():
        validate_csrf()
        client = supabase_client()
        if client and session.get("access_token"):
            try:
                client.auth.sign_out()
            except Exception:
                pass
        session.clear()
        ensure_csrf_token()
        return redirect(url_for("index"))

    @app.get("/train-csv")
    @login_required
    def train_csv_page():
        return render_template("train_csv.html", algorithms=list_algorithms_ui())

    @app.post("/api/train-csv")
    @api_login_required
    def train_csv_api():
        f = request.files.get("file")
        if not f or not getattr(f, "filename", None):
            return jsonify({"error": "CSV file required."}), 400
        if not f.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are allowed."}), 400
        algorithm = (request.form.get("algorithm") or "").strip()
        target_column = (request.form.get("target_column") or "").strip()
        raw_feats = (request.form.get("feature_columns") or "").strip()
        feature_columns: list[str] | None = None
        if raw_feats:
            feature_columns = [c.strip() for c in raw_feats.split(",") if c.strip()]
        raw = f.read()
        if len(raw) > 15 * 1024 * 1024:
            return jsonify({"error": "File too large (max 15 MB)."}), 413
        payload, err = run_csv_training(raw, algorithm, target_column, feature_columns)
        if err:
            return jsonify({"error": err}), 400
        uid = session.get("user_id")
        _append_activity(
            str(uid) if uid else None,
            {
                "type": "csv_train",
                "algorithm": payload.get("algorithm"),
                "task": payload.get("task"),
                "target_column": payload.get("target_column"),
                "n_rows": payload.get("n_rows"),
                "n_train": payload.get("n_train"),
                "n_test": payload.get("n_test"),
                "train_session_id": payload.get("train_session_id"),
                "feature_columns": (payload.get("feature_columns_input") or [])[:40],
                "metrics": payload.get("metrics"),
            },
        )
        return jsonify(payload)

    @app.post("/api/train-csv/predict")
    @api_login_required
    def train_csv_predict_api():
        data = request.get_json(silent=True) or {}
        sid = (data.get("train_session_id") or data.get("session_id") or "").strip()
        values = data.get("values")
        if not sid:
            return jsonify({"error": "train_session_id required."}), 400
        if not isinstance(values, dict):
            return jsonify({"error": "values must be an object (feature column -> value)."}), 400
        payload, err = predict_from_train_session(sid, values)
        if err:
            return jsonify({"error": err}), 400
        uid = session.get("user_id")
        _append_activity(
            str(uid) if uid else None,
            {
                "type": "csv_predict",
                "train_session_id": sid,
                "task": payload.get("task"),
                "prediction": payload.get("prediction"),
            },
        )
        return jsonify(payload)

    @app.get("/predict")
    def predict_page():
        rows = sorted(all_models_data(), key=lambda m: int(m.get("id") or 0))
        return render_template("predict.html", models=rows)

    @app.get("/api/models/<int:model_id>/predict-meta")
    def predict_meta_api(model_id: int):
        model = next((m for m in all_models_data() if m.get("id") == model_id), None)
        if not model:
            return jsonify({"error": "not found"}), 404
        meta = get_predict_meta(model_id, model)
        return jsonify(
            {
                "model_id": model_id,
                "name": model.get("name"),
                "category": model.get("category"),
                **meta,
            }
        )

    @app.post("/api/models/<int:model_id>/predict-input")
    def predict_input_api(model_id: int):
        model = next((m for m in all_models_data() if m.get("id") == model_id), None)
        if not model:
            return jsonify({"error": "not found"}), 404
        data = request.get_json(silent=True) or {}
        raw = data.get("features")
        if raw is None:
            return jsonify({"error": "Provide 'features' as array of numbers or comma-separated string."}), 400
        if isinstance(raw, str):
            parts = [p for p in re.split(r"[\s,;]+", raw.strip()) if p]
        elif isinstance(raw, list):
            parts = raw
        else:
            return jsonify({"error": "features must be a list or string"}), 400
        try:
            feats = [float(p) for p in parts]
        except (TypeError, ValueError):
            return jsonify({"error": "All feature values must be numbers."}), 400
        result, err = predict_from_user_features(model_id, model, feats)
        if err:
            return jsonify({"error": err}), 400
        _append_activity(
            session.get("user_id"),
            {
                "type": "catalog_predict",
                "model_id": model_id,
                "model_name": model.get("name"),
                "result_summary": str(result)[:800],
            },
        )
        return jsonify({"result": result})

    @app.get("/dashboard")
    @login_required
    def dashboard():
        uid = str(session.get("user_id") or "")
        my_models = [m for m in data_io.custom_models() if str(m.get("owner_id")) == uid]
        my_datasets = [d for d in data_io.custom_datasets() if str(d.get("owner_id")) == uid]
        raw_acts = data_io.user_activities(uid, limit=2000)
        pred_n = sum(
            1
            for e in raw_acts
            if e.get("type") in ("csv_predict", "catalog_predict", "run_model_card")
        )
        train_csv_n = sum(1 for e in raw_acts if e.get("type") == "csv_train")
        activity_items: list[dict[str, Any]] = []
        for ev in raw_acts[:80]:
            activity_items.append(
                {
                    "kind": ev.get("type"),
                    "title": _activity_primary_label(ev),
                    "when": _human_time(ev.get("at")),
                    "badge": _activity_badge_summary(ev),
                    "details": _activity_detail_lines(ev),
                }
            )
        return render_template(
            "dashboard.html",
            stat_models=len(my_models),
            stat_datasets=len(my_datasets),
            stat_competitions=len(COMPETITIONS),
            stat_predictions=pred_n,
            train_csv_sessions=train_csv_n,
            my_models=my_models,
            my_datasets=my_datasets,
            activity_items=activity_items,
        )

    @app.post("/api/models/<int:model_id>/run")
    def run_model_api(model_id: int):
        model = next((m for m in all_models_data() if m.get("id") == model_id), None)
        if not model:
            return jsonify({"error": "not found"}), 404
        trained = predict_from_artifact(model_id)
        if trained:
            acc = model.get("accuracy") or "N/A"
            extra = f" | Card accuracy: {acc}" if acc != "N/A" else ""
            res_text = trained + extra
        else:
            val = f"{random.random() * 100:.2f}"
            acc = model.get("accuracy") or "N/A"
            suffix = f" (Confidence: {acc})" if acc != "N/A" else ""
            res_text = (
                f"Prediction: {val}{suffix} (train 50 models: python -m neuralhub_py.train_50_models)"
            )
        _append_activity(
            session.get("user_id"),
            {
                "type": "run_model_card",
                "model_id": model_id,
                "model_name": model.get("name"),
                "result_summary": res_text[:800],
            },
        )
        return jsonify({"result": res_text})

    @app.get("/models/<int:model_id>/download-trained.pkl")
    def download_trained_model(model_id: int):
        model = next((m for m in all_models_data() if int(m.get("id", -1)) == model_id), None)
        if not model:
            abort(404)
        trained_path = TRAINED_MODEL_DIR / f"m{model_id}.joblib"
        payload = None
        if trained_path.is_file():
            try:
                import joblib

                payload = joblib.load(trained_path)
            except Exception:
                payload = None
        if payload is None:
            payload = {
                "model_id": model_id,
                "name": model.get("name"),
                "category": model.get("category"),
                "accuracy": model.get("accuracy"),
                "trainedOn": model.get("trainedOn"),
                "note": "Trained artifact missing. Run: python -m neuralhub_py.train_50_models",
            }
        data = pickle.dumps(payload)
        filename = _safe_filename((model.get("name") or f"model_{model_id}") + "_trained") + ".pkl"
        return send_file(
            io.BytesIO(data),
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name=filename,
        )

    @app.route("/models/new", methods=["GET", "POST"])
    @login_required
    def models_new():
        if request.method == "POST":
            validate_csrf()
            name = (request.form.get("name") or "").strip()
            desc = (request.form.get("desc") or "").strip()
            category = (request.form.get("model_type") or request.form.get("category") or "Custom").strip() or "Custom"
            trained_on = (request.form.get("trained_on") or "User uploaded").strip() or "User uploaded"
            accuracy = (request.form.get("accuracy") or "N/A").strip() or "N/A"
            algorithm_used = (request.form.get("algorithm_used") or "").strip() or "Not specified"
            feature_columns = (request.form.get("feature_columns") or "").strip() or "Not specified"
            training_notes = (request.form.get("training_notes") or "").strip() or "No training notes"
            model_file = request.files.get("model_file")
            if not name or not desc:
                flash("Name and description are required.", "error")
                return render_template("models_new.html")
            if not model_file or not model_file.filename:
                flash("Please upload model file (.joblib, .pkl, .onnx).", "error")
                return render_template("models_new.html")
            filename = secure_filename(model_file.filename)
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_MODEL_EXTENSIONS:
                flash("Only .joblib, .pkl, .onnx files are allowed.", "error")
                return render_template("models_new.html")
            safe_name = f"{uuid.uuid4().hex}_{filename}"
            save_path = MODEL_UPLOAD_DIR / safe_name
            model_file.save(save_path)
            entry = {
                "id": data_io.next_model_id(),
                "name": name,
                "desc": desc,
                "category": category,
                "accuracy": accuracy,
                "trainedOn": trained_on,
                "algorithm_used": algorithm_used,
                "feature_columns": feature_columns,
                "training_notes": training_notes,
                "model_file": f"uploads/models/{safe_name}",
                "owner_id": session.get("user_id"),
            }
            data_io.append_custom_model(entry)
            _append_activity(
                session.get("user_id"),
                {
                    "type": "model_upload",
                    "model_id": entry["id"],
                    "name": name,
                    "algorithm_used": algorithm_used,
                },
            )
            flash("Your model was added and is visible to everyone on the Models page.", "success")
            return redirect(url_for("models"))
        cats = sorted({m["category"] for m in data_io.builtin_models()}, key=str.lower)
        if "Custom" not in cats:
            cats.append("Custom")
        return render_template("models_new.html", builtin_categories=cats)

    @app.route("/datasets/new", methods=["GET", "POST"])
    @login_required
    def datasets_new():
        if request.method == "POST":
            validate_csrf()
            name = (request.form.get("name") or "").strip()
            desc = (request.form.get("desc") or "").strip()
            dtype = (request.form.get("type") or "Custom").strip() or "Custom"
            rows_s = (request.form.get("rows") or "0").strip() or "0"
            cols_s = (request.form.get("cols") or "0").strip() or "0"
            size_s = (request.form.get("size") or "—").strip() or "—"
            preview_text = (request.form.get("preview_csv") or "").strip()
            csv_file = request.files.get("dataset_file")
            if not name or not desc:
                flash("Name and description are required.", "error")
                return render_template("datasets_new.html")
            if csv_file and csv_file.filename:
                if not csv_file.filename.lower().endswith(".csv"):
                    flash("Only CSV file is allowed for dataset upload.", "error")
                    return render_template("datasets_new.html")
                rows_s, cols, size_s, preview = _ingest_uploaded_csv(csv_file)
            else:
                try:
                    cols = max(0, int(cols_s))
                except ValueError:
                    cols = 0
                preview = _parse_preview_csv(preview_text)
                if not preview:
                    preview = [["Column A", "Column B"], ["—", "—"], ["—", "—"]]
            entry = {
                "id": data_io.next_dataset_id(),
                "name": name,
                "desc": desc,
                "rows": rows_s,
                "cols": cols,
                "type": dtype,
                "size": size_s,
                "preview": preview,
                "owner_id": session.get("user_id"),
            }
            data_io.append_custom_dataset(entry)
            _append_activity(
                session.get("user_id"),
                {
                    "type": "dataset_upload",
                    "dataset_id": entry["id"],
                    "name": name,
                    "rows": rows_s,
                },
            )
            flash("Your dataset was added.", "success")
            return redirect(url_for("datasets"))
        types_ = sorted({d["type"] for d in data_io.builtin_datasets()}, key=str.lower)
        if "Custom" not in types_:
            types_.append("Custom")
        return render_template("datasets_new.html", builtin_types=types_)

    @app.get("/datasets/<int:dataset_id>/download.csv")
    def dataset_download(dataset_id: int):
        d = next((x for x in all_datasets_data() if x.get("id") == dataset_id), None)
        if not d:
            abort(404)
        preview = d.get("preview") or [["col1"], [""]]
        buf = io.StringIO()
        w = csv.writer(buf)
        for row in preview:
            w.writerow(row)
        fn = _safe_filename(d.get("name", "dataset")) + ".csv"
        return Response(
            buf.getvalue().encode("utf-8"),
            headers={
                "Content-Type": "text/csv; charset=utf-8",
                "Content-Disposition": f'attachment; filename="{fn}"',
            },
        )

    @app.post("/models/<int:model_id>/delete")
    @login_required
    def model_delete(model_id: int):
        validate_csrf()
        if data_io.remove_custom_model(model_id, str(session.get("user_id"))):
            flash("Model removed.", "success")
        else:
            flash("You can only delete models you added (not built-in).", "error")
        return redirect(url_for("models"))

    @app.post("/datasets/<int:dataset_id>/delete")
    @login_required
    def dataset_delete(dataset_id: int):
        validate_csrf()
        if data_io.remove_custom_dataset(dataset_id, str(session.get("user_id"))):
            flash("Dataset removed.", "success")
        else:
            flash("You can only delete datasets you added (not built-in).", "error")
        return redirect(url_for("datasets"))

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("not_found.html"), 404

    return app


app = create_app()

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=8080, debug=debug_mode, use_reloader=debug_mode)
