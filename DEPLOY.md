## Environment variables

| Variable | Required | Notes |
|----------|----------|--------|
| `SECRET_KEY` | Yes (production) | Long random string for Flask sessions |
| `FLASK_DEBUG` | Recommended | `0` in production |
| `SUPABASE_URL` | No | Optional; local login works without it |
| `SUPABASE_ANON_KEY` | No | Same as above |

## Render (example)

1. New **Web Service**, connect your GitHub repo; root directory = this folder (jahan `server.py` hai).
2. **Build command:**  
   `pip install -r requirements.txt && npm install && npm run build:css`
3. **Start command:**  
   `gunicorn -w 2 -b 0.0.0.0:$PORT neuralhub_py.app:app`
4. **Environment:** add `SECRET_KEY` (generate), `FLASK_DEBUG=0`.

Ephemeral disk: CSV train sessions and JSON data files live on disk under `neuralhub_py/data/`. Free tier par redeploy se yeh reset ho sakta hai — production ke liye persistent disk ya external storage socho.

## Heroku

- `runtime.txt` + `Procfile` already in repo.
- Set config vars: `SECRET_KEY`, `FLASK_DEBUG=0`.
- Buildpack: heroku/python; agar CSS build chahiye to Node buildpack add karke build phase mein `npm install && npm run build:css`.

## Railway

- Root directory set karo; start command same as Render.
- `PORT` Railway automatically set karta hai.

## Gunicorn locally (Linux / macOS)

```bash
export PORT=8080
export FLASK_DEBUG=0
gunicorn -w 2 -b 0.0.0.0:$PORT neuralhub_py.app:app
```

Windows par local dev ke liye `python server.py` use karo.
