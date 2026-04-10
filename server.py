"""
NeuralHub — Python (Flask) site.

  pip install -r requirements.txt
  npm install && npm run build:css
  python -m neuralhub_py.fix_datasets_preview
  python -m neuralhub_py.train_50_models
  python server.py

http://127.0.0.1:8080
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuralhub_py.app import app

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=8080, debug=debug_mode, use_reloader=debug_mode)
