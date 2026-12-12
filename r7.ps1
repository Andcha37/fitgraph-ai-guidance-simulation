# FG-RESET-001-R7 runner wrapper: runs src/fg_r7.py with the FitGraph backend interpreter (UTF-8 output).
# Usage: .\r7.ps1 <command> [args]   (see src/fg_r7.py; e.g. .\r7.ps1 status <run>)
$ErrorActionPreference = "Stop"
$py = if ($env:FITGRAPH_BACKEND_PY) { $env:FITGRAPH_BACKEND_PY } else { "C:\Users\user\fitgraph\backend\.venv\Scripts\python.exe" }
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
& $py "$PSScriptRoot\src\fg_r7.py" @args
exit $LASTEXITCODE
