# Create the project-level .venv (Python 3.11 or 3.12) and install pinned dependencies.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = $null
foreach ($v in '3.11', '3.12') { try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = $v; break } } catch {} }
if (-not $py) { throw 'Python 3.11 or 3.12 not found (py launcher). Install CPython 3.11 from python.org.' }
Write-Host "Using Python $py"
if (-not (Test-Path .\.venv\Scripts\python.exe)) { & py "-$py" -m venv .venv }
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $venv -m pip install --upgrade pip
& $venv -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { Write-Warning 'Exact lock failed on this platform; falling back to requirements.txt'; & $venv -m pip install -r requirements.txt }
& $venv -m pip check
if ($LASTEXITCODE -ne 0) { throw 'pip check failed' }
& $venv -c "import numpy, pandas, sklearn, scipy; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__, 'scipy', scipy.__version__)"
Write-Host 'Environment ready.'
