# Остановка всех сервисов проекта.
# Использование:  powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1

foreach ($port in 5000, 8000, 11434) {
    $conns = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($procId in ($conns.OwningProcess | Select-Object -Unique)) {
            try {
                Stop-Process -Id $procId -Force -ErrorAction Stop
                Write-Host "  [ok] порт $port остановлен (PID $procId)" -ForegroundColor Green
            } catch {
                Write-Host "  [!!] не удалось остановить PID $procId : $($_.Exception.Message)" -ForegroundColor Yellow
            }
        }
    } else {
        Write-Host "  [--] порт $port уже свободен" -ForegroundColor DarkGray
    }
}

Write-Host "Все сервисы остановлены."