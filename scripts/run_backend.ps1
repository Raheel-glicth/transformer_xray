param(
  [string]$BackendDir = "backend",
  [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..\$BackendDir
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port $Port
