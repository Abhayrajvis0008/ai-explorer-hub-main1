"""Load built-in + user-added models/datasets from JSON files (no stale cache)."""
from __future__ import annotations

import json
import threading
from pathlib import Path

_lock = threading.Lock()

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
MODELS_FILE = DATA_DIR / "models.json"
DATASETS_FILE = DATA_DIR / "datasets.json"
CUSTOM_MODELS_FILE = DATA_DIR / "custom_models.json"
CUSTOM_DATASETS_FILE = DATA_DIR / "custom_datasets.json"
USER_ACTIVITY_FILE = DATA_DIR / "user_activity.json"


def _read_list(path: Path) -> list:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _write_list_atomic(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = json.dumps(data, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def builtin_models() -> list:
    return _read_list(MODELS_FILE)


def builtin_datasets() -> list:
    return _read_list(DATASETS_FILE)


def custom_models() -> list:
    return _read_list(CUSTOM_MODELS_FILE)


def custom_datasets() -> list:
    return _read_list(CUSTOM_DATASETS_FILE)


def all_models_merged() -> list:
    return builtin_models() + custom_models()


def all_datasets_merged() -> list:
    return builtin_datasets() + custom_datasets()


def next_model_id() -> int:
    ids = [int(m["id"]) for m in all_models_merged() if m.get("id") is not None]
    return (max(ids) if ids else 0) + 1


def next_dataset_id() -> int:
    ids = [int(d["id"]) for d in all_datasets_merged() if d.get("id") is not None]
    return (max(ids) if ids else 0) + 1


def append_custom_model(entry: dict) -> None:
    with _lock:
        cur = custom_models()
        cur.append(entry)
        _write_list_atomic(CUSTOM_MODELS_FILE, cur)


def append_custom_dataset(entry: dict) -> None:
    with _lock:
        cur = custom_datasets()
        cur.append(entry)
        _write_list_atomic(CUSTOM_DATASETS_FILE, cur)


def remove_custom_model(model_id: int, owner_id: str) -> bool:
    with _lock:
        cur = custom_models()
        new = [m for m in cur if not (m.get("id") == model_id and str(m.get("owner_id")) == str(owner_id))]
        if len(new) == len(cur):
            return False
        _write_list_atomic(CUSTOM_MODELS_FILE, new)
        return True


def remove_custom_dataset(dataset_id: int, owner_id: str) -> bool:
    with _lock:
        cur = custom_datasets()
        new = [d for d in cur if not (d.get("id") == dataset_id and str(d.get("owner_id")) == str(owner_id))]
        if len(new) == len(cur):
            return False
        _write_list_atomic(CUSTOM_DATASETS_FILE, new)
        return True


def ensure_custom_files_exist() -> None:
    for p in (CUSTOM_MODELS_FILE, CUSTOM_DATASETS_FILE, USER_ACTIVITY_FILE):
        if not p.is_file():
            _write_list_atomic(p, [])


def append_user_activity(entry: dict) -> None:
    """Newest events first. Stores small dicts keyed by user_id."""
    with _lock:
        cur = _read_list(USER_ACTIVITY_FILE)
        cur.insert(0, entry)
        if len(cur) > 5000:
            cur = cur[:5000]
        _write_list_atomic(USER_ACTIVITY_FILE, cur)


def user_activities(user_id: str, limit: int = 100) -> list:
    uid = str(user_id)
    return [e for e in _read_list(USER_ACTIVITY_FILE) if str(e.get("user_id")) == uid][:limit]
