# Pin CWD to this script's folder so relative paths (.env, logs/) resolve
# correctly no matter where the script is invoked from.
Set-Location -LiteralPath $PSScriptRoot

$uvicorn = "C:\Users\rajap\AppData\Local\Programs\Python\Python313\Scripts\uvicorn.exe"
& $uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
# Backend writes logs to ./logs/backend.log itself (see app/logger.py).
# No shell redirection — avoids PS 5.1's UTF-16 default and 2>&1 quirks.
