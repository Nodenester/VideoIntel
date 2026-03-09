# VideoIntel CLI wrapper for PowerShell
# Usage: .\vi.ps1 extract --url "https://youtube.com/watch?v=..."

$ComposeFile = Join-Path $PSScriptRoot "docker\docker-compose.yml"

switch ($args[0]) {
    "build" {
        Write-Host "Building VideoIntel containers..." -ForegroundColor Cyan
        docker compose -f $ComposeFile build
        Write-Host "`nDone! Now run: .\vi.ps1 up" -ForegroundColor Green
    }
    "up" {
        Write-Host "Starting background services..." -ForegroundColor Cyan
        docker compose -f $ComposeFile up -d dashboard openface
        Write-Host "`nDashboard: http://localhost:8080" -ForegroundColor Green
        Write-Host "Ready! Run: .\vi.ps1 extract --url `"https://youtube.com/watch?v=...`"" -ForegroundColor Green
    }
    "down" {
        docker compose -f $ComposeFile down
    }
    "shell" {
        docker compose -f $ComposeFile run --rm --entrypoint bash core
    }
    "dashboard" {
        docker compose -f $ComposeFile up -d dashboard
        Start-Process "http://localhost:8080"
    }
    "logs" {
        docker compose -f $ComposeFile logs -f $args[1]
    }
    default {
        if ($args.Count -eq 0) {
            Write-Host @"

  VideoIntel - Full Video Intelligence Extraction
  ================================================

  FIRST TIME:  .\vi.ps1 build  then  .\vi.ps1 up
  EXTRACT:     .\vi.ps1 extract --url "https://youtube.com/watch?v=..."
  BATCH:       .\vi.ps1 batch urls.txt
  DASHBOARD:   .\vi.ps1 dashboard

"@ -ForegroundColor Cyan
        } else {
            docker compose -f $ComposeFile run --rm core @args
        }
    }
}
