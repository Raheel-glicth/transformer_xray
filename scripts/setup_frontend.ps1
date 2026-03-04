param(
  [string]$FrontendDir = "frontend"
)

$ErrorActionPreference = "Stop"
$nodePath = "C:\Program Files\nodejs"
$env:Path = "$nodePath;$env:Path"

Set-Location $PSScriptRoot\..\$FrontendDir
& "$nodePath\npm.cmd" install
Write-Host "Frontend setup complete."
