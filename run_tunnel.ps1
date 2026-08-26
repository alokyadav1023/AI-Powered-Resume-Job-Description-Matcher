while ($true) { Write-Host "Starting Cloudflare Tunnel..."; .\cloudflared.exe tunnel --url http://localhost:8501; Start-Sleep -Seconds 2 }
