param(
  [string]$BackendDir = "backend"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..\$BackendDir

if (-not (Test-Path .venv)) {
  python -m venv .venv
}

.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
Write-Host "Backend setup complete."
