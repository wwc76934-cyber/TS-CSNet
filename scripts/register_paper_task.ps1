param(
    [string]$TaskName = "TSCS_PaperTrading_V1_Daily",
    [string]$RunTime = "16:30",
    [switch]$FetchData = $false,
    [switch]$Unregister = $false
)

$ErrorActionPreference = "Stop"
$ScriptPath = "D:\QuantProjects\tscs-alpha\scripts\run_paper_daily.ps1"

if ($Unregister) {
    schtasks.exe /Delete /TN $TaskName /F
    Write-Host "Unregistered scheduled task: $TaskName" -ForegroundColor Yellow
    exit 0
}

$extra = if ($FetchData) { " -FetchData" } else { "" }
$actionCmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`"$extra"

# Schedule Monday-Friday at 16:30 Beijing Time (after A-share close & data update)
schtasks.exe /Create /TN $TaskName /TR $actionCmd /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST $RunTime /F

Write-Host "Registered Windows Scheduled Task [$TaskName] (MON-FRI at $RunTime Beijing Time)." -ForegroundColor Green
Write-Host "Command: $actionCmd"
Write-Host "Manual test trigger: schtasks.exe /Run /TN $TaskName"
Write-Host "Query status       : schtasks.exe /Query /TN $TaskName /V /FO LIST"
Write-Host "Remove task        : powershell -File `"$PSCommandPath`" -Unregister"
