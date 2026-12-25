# Phase IX F4 live monitor (read-only). Run:  powershell -ExecutionPolicy Bypass -File scripts\phase9_monitor.ps1
param([int]$Interval = 5)
$root = Split-Path -Parent $PSScriptRoot
$prog = Join-Path $root "runs\phase9\main\progress"
function Fmt([double]$s) { if ($s -lt 0 -or [double]::IsInfinity($s) -or [double]::IsNaN($s)) { return "--:--:--" }; return [TimeSpan]::FromSeconds([math]::Round($s)).ToString("hh\:mm\:ss") }
while ($true) {
    Clear-Host
    Write-Host ("Phase IX F4 monitor   " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -ForegroundColor Cyan
    Write-Host ("{0,-11}{1,14}{2,8}{3,10}{4,12}{5,11}{6,11}{7,9}" -f "Stage", "Done/Total", "%", "Failed", "Runs/min", "Elapsed", "Remaining", "FreeGB")
    foreach ($st in "train", "build_test", "score", "verify") {
        $f = Join-Path $prog "$st.json"
        if (-not (Test-Path $f)) { Write-Host ("{0,-11}{1,14}" -f $st, "waiting") -ForegroundColor DarkGray; continue }
        try { $p = Get-Content $f -Raw | ConvertFrom-Json } catch { continue }
        $now = [double]([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) / 1000
        $el = $p.updated - $p.started; $pct = if ($p.total -gt 0) { 100.0 * $p.done / $p.total } else { 0 }
        $newdone = $p.done - $(if ($p.PSObject.Properties.Name -contains "already") { $p.already } else { 0 })
        $rate = if ($el -gt 0) { $p.done / $el * 60 } else { 0 }
        $rem = if ($p.done -ge $p.total) { 0 } elseif ($rate -gt 0) { ($p.total - $p.done) / $rate * 60 } else { -1 }
        $stale = if (($now - $p.updated) -gt 120 -and $p.done -lt $p.total) { "  (no update for " + (Fmt ($now - $p.updated)) + ")" } else { "" }
        $col = if ($p.failed -gt 0) { "Red" } elseif ($p.done -ge $p.total) { "Green" } else { "Yellow" }
        Write-Host ("{0,-11}{1,14}{2,7:N1}%{3,10}{4,12:N1}{5,11}{6,11}{7,9}{8}" -f $st, "$($p.done)/$($p.total)", $pct, $p.failed, $rate, (Fmt $el), (Fmt $rem), $p.free_gb, $stale) -ForegroundColor $col
    }
    Write-Host "`nCtrl+C closes the monitor only; it never stops the run." -ForegroundColor DarkGray
    Start-Sleep -Seconds $Interval
}
