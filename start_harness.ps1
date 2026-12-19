$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$HostAddr = "127.0.0.1"
$Port = 4173
$Url = "http://${HostAddr}:${Port}"

Write-Host "Starting Qwen Dual-Model Agent Harness at $Url ..." -ForegroundColor Cyan

# Launch default browser once the local server begins listening.
Start-Job -ScriptBlock {
    param($TargetUrl)
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 300
        try {
            $resp = Invoke-WebRequest -Uri "$TargetUrl/api/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                Start-Process $TargetUrl
                break
            }
        } catch {
            # Server still warming up
        }
    }
} -ArgumentList $Url | Out-Null

uv run uvicorn backend.server:app --host $HostAddr --port $Port
