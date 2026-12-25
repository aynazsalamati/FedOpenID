$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$dataRoot = Join-Path $projectRoot 'fedopenid/fedopenid_baseline_code/data/ciciot2023'
$python = Join-Path $projectRoot 'fedopenid/fedopenid_baseline_code/.venv/Scripts/python.exe'
$script = Join-Path $PSScriptRoot 'fedopenid/fedopenid_framework/train_federated.py'
$manifest = Join-Path $PSScriptRoot 'fedopenid/fedopenid_framework/splits/file_pilot/manifest.csv'
$out = Join-Path $PSScriptRoot 'real_results'
if (-not (Test-Path -LiteralPath $dataRoot)) { throw "CICIoT2023 dataset not found: $dataRoot" }
if (-not (Test-Path -LiteralPath $python)) { throw "Python environment not found: $python" }
& $python $script --data $dataRoot --manifest $manifest --out $out --scenario noniid_drift --score-mode prototype --class-balance --rounds 8 --steps 15 --seed 42
if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
