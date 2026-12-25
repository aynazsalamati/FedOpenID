# Run the complete smoke protocol (static checks, tests, data verification, all methods, verification).
# Optional: set $env:FEDOPENID_CICIOT2023_ROOT to the folder containing the per-pcap CICIoT2023 CSV folders.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $venv)) { throw 'Run setup_env.ps1 first' }
& $venv scripts\run_smoke.py
$code = $LASTEXITCODE
Write-Host "run_smoke exit code: $code"
exit $code
