# NeuralHub (Flask)

ML demo site: models, datasets, CSV training, predictions, competitions.

## Local setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
copy .env.example .env          # Windows — edit SECRET_KEY
# cp .env.example .env          # Unix

npm install
npm run build:css

python server.py
```

Open `http://127.0.0.1:8080`.

Optional: `python -m neuralhub_py.fix_datasets_preview` and `python -m neuralhub_py.train_50_models` (see `server.py` docstring).

## GitHub par upload

1. `.env` kabhi commit mat karo — `.gitignore` mein hai.
2. Pehli baar: `git init`, phir `git add` / `git commit`, remote add karke `git push`.
3. Agar pehle se `custom_models.json` ya `local_users.json` track ho chuke hon, unhe history se hatane ke liye `git rm --cached <file>` use karo (secrets leak na hon).

## Production deploy

Hosts jaise **Render**, **Railway**, **Heroku** par:

- **Build:** `pip install -r requirements.txt` aur agar CSS change kiya ho to `npm install && npm run build:css` (ya pre-built `neuralhub_py/static/css/app.css` commit rakho).
- **Start:** `gunicorn -w 2 -b 0.0.0.0:$PORT neuralhub_py.app:app` (ya `Procfile` use karo).
- **Env:** `SECRET_KEY` (random), `FLASK_DEBUG=0`, optional Supabase keys — `.env.example` dekho.

`runtime.txt` Python 3.12 ke liye hai (Heroku-style stacks).

Zyaada detail: [DEPLOY.md](DEPLOY.md).
