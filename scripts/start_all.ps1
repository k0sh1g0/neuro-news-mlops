# Запуск всех сервисов проекта: Ollama, MLflow UI, REST API.
# Использование:  powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-Port($port) {
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
}

function Wait-Port($port, $seconds, $name) {
    for ($i = 0; $i -lt $seconds; $i++) {
        if (Test-Port $port) { Write-Host "  [ok] $name -> порт $port" -ForegroundColor Green; return $true }
        Start-Sleep -Seconds 1
    }
    Write-Host "  [!!] $name не поднялся на порту $port" -ForegroundColor Red
    return $false
}

Write-Host "1/3 Ollama (локальная LLM)" -ForegroundColor Cyan
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Test-Port 11434)) {
    if (Test-Path $ollama) {
        Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden
        Wait-Port 11434 30 "Ollama" | Out-Null
    } else {
        Write-Host "  [!!] Ollama не установлена: см. docs/OLLAMA_SETUP.md" -ForegroundColor Yellow
    }
} else {
    Write-Host "  [ok] Ollama уже работает" -ForegroundColor Green
}

Write-Host "2/3 MLflow UI (эксперименты)" -ForegroundColor Cyan
if (-not (Test-Port 5000)) {
    Start-Process -FilePath "$root\.venv\Scripts\mlflow.exe" `
        -ArgumentList 'ui', '--backend-store-uri', 'sqlite:///mlflow.db', '--port', '5000' `
        -WindowStyle Hidden
    Wait-Port 5000 40 "MLflow UI" | Out-Null
} else {
    Write-Host "  [ok] MLflow UI уже работает" -ForegroundColor Green
}

Write-Host "3/3 REST API (классификатор)" -ForegroundColor Cyan
if (-not (Test-Port 8000)) {
    Start-Process -FilePath "$root\.venv\Scripts\python.exe" `
        -ArgumentList '-m', 'src.api', '--port', '8000' `
        -WindowStyle Hidden -WorkingDirectory $root
    # холодный старт: импорт torch + веса из реестра MLflow
    Wait-Port 8000 120 "REST API" | Out-Null
} else {
    Write-Host "  [ok] REST API уже работает" -ForegroundColor Green
}

Write-Host ""
Write-Host "Готово. Адреса:" -ForegroundColor Cyan
Write-Host "  MLflow UI   http://localhost:5000"
Write-Host "  API docs    http://127.0.0.1:8000/docs"
Write-Host "  API health  http://127.0.0.1:8000/health"
Write-Host "  Ollama      http://127.0.0.1:11434"
Write-Host ""
Write-Host "Остановить всё: powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1"
