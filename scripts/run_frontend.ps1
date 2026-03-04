param(
  [string]$FrontendDir = "frontend",
  [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$nodePath = "C:\Program Files\nodejs"
$env:Path = "$nodePath;$env:Path"

Set-Location $PSScriptRoot\..\$FrontendDir
$env:PORT = "$Port"
& "$nodePath\npm.cmd" run dev
