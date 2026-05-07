# Restart the voice-agent backend.
# Usage: .\restart_backend.ps1

Write-Host "Killing any process on port 8000..." -ForegroundColor Yellow
$conn = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Where-Object { $_.State -eq 'Listen' }
if ($conn) {
    $pids = $conn.OwningProcess | Sort-Object -Unique
    foreach ($processId in $pids) {
        if ($processId -gt 100) {
            taskkill /F /PID $processId /T 2>&1 | Out-Null
            Write-Host "  killed PID $processId" -ForegroundColor Gray
        }
    }
    Start-Sleep -Seconds 2
} else {
    Write-Host "  no backend was running" -ForegroundColor Gray
}

Write-Host "Starting backend with fresh KB..." -ForegroundColor Cyan
Set-Location "c:\Users\rajap\treefeni\voice-agent\backend"
& "C:\Users\rajap\AppData\Local\Programs\Python\Python313\Scripts\uvicorn.exe" app.main:app --host 0.0.0.0 --port 8000 --log-level info
