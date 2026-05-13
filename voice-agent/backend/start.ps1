# Local development server.
# Uses whichever Python is on PATH so deps installed via `pip install -e .`
# (in the active conda env / venv) are picked up. Avoids the hardcoded-path
# mismatch where pip installs into one Python and uvicorn runs from another.
#
# For production, use Docker (docker compose up) or run gunicorn directly:
#   gunicorn app.main:app -c gunicorn_conf.py

# Pin CWD to this script's folder so relative paths (.env, logs/) resolve
# correctly no matter where the script is invoked from.
Set-Location -LiteralPath $PSScriptRoot

# `python -m uvicorn` runs uvicorn from the SAME interpreter pip uses.
# Whatever Python `python` resolves to (your active conda env), uvicorn
# will run there too — guaranteed to see the same site-packages.
& "C:\Users\rajap\AppData\Local\Programs\Python\Python313\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --reload-include "*.env"
# Backend writes logs to ./logs/backend.log itself (see app/logger.py).
