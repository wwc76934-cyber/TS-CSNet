param(
    [switch]$FetchData = $false,
    [ValidateSet("FORWARD_PAPER", "HISTORICAL_REPLAY")]
    [string]$RecordType = "FORWARD_PAPER",
    [switch]$AllowIncomplete = $false
)

$ErrorActionPreference = "Stop"
$PythonExe = "D:\QuantProjects\regime-factor\.venv\Scripts\python.exe"
$ProjectRoot = "D:\QuantProjects\tscs-alpha"
Set-Location $ProjectRoot

Write-Host "=== TS-T01A V1.0 Paper Trading Daily Runner ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ===" -ForegroundColor Cyan

if ($FetchData) {
    Write-Host "[Step 1] Fetching incremental CSI 500 + H00905 + dividend data..."
    & $PythonExe -B "scripts\09_fetch_paper_market_data.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Data fetch failed with exit code $LASTEXITCODE"
    }
}

Write-Host "[Step 2] Validating local market data integrity (offline)..."
& $PythonExe -B "scripts\10_validate_paper_data.py"
$valCode = $LASTEXITCODE

if ($valCode -ne 0 -and -not $AllowIncomplete) {
    Write-Host "[Notice] Market data not up-to-date. Recording DATA_DELAYED status cleanly..." -ForegroundColor Yellow
}

Write-Host "[Step 3] Running offline V1.0 paper trading update..."
$cliArgs = @("-B", "scripts\11_paper_trading_cli.py", "run-daily", "--record-type", $RecordType)
if ($AllowIncomplete) {
    $cliArgs += "--allow-incomplete"
}
& $PythonExe @cliArgs
$runCode = $LASTEXITCODE

Write-Host "[Step 4] Current account status:"
& $PythonExe -B "scripts\11_paper_trading_cli.py" status
exit $runCode
