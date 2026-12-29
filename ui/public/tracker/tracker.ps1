# Kestrel match tracker for Windows (PowerShell 5.1 or newer).
#
# Install:    irm https://kestrel-six-kappa.vercel.app/tracker/tracker.ps1 | iex
# Uninstall:  powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\KestrelTracker\tracker.ps1" -Uninstall
#
# What it does:
#  - switches on the game's own match log ([MatchLog] enabled = true in CompanionFiles.ini)
#  - copies itself to %LOCALAPPDATA%\KestrelTracker and starts with Windows, hidden
#  - sends each finished match log to the Kestrel site, where player names are removed before saving
# It never touches the game process, its memory or its network traffic.
param([switch]$Watch, [switch]$Once, [switch]$Uninstall)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Site = 'https://kestrel-six-kappa.vercel.app'
if ($env:KESTREL_SITE) { $Site = $env:KESTREL_SITE }
$Dir = Join-Path $env:LOCALAPPDATA 'KestrelTracker'
$Self = Join-Path $Dir 'tracker.ps1'
$SentFile = Join-Path $Dir 'sent.txt'
$LogFile = Join-Path $Dir 'tracker.log'
$Utf8 = New-Object System.Text.UTF8Encoding($false)
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

function Get-GameDirs {
    if ($env:ORIGINS_GAME_DIR) { return @($env:ORIGINS_GAME_DIR) }
    $koin = Join-Path $env:USERPROFILE 'AppData\LocalLow\Koin Games'
    if (-not (Test-Path -LiteralPath $koin)) { return @() }
    return @(Get-ChildItem -LiteralPath $koin -Directory | Where-Object { $_.Name -like 'Origins*' } | ForEach-Object { $_.FullName })
}

function Write-Log([string]$text) {
    $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $text
    [IO.File]::AppendAllText($LogFile, $line + "`r`n", $Utf8)
}

# Sets only "enabled" in the [MatchLog] section. Everything else in the file stays as it is.
function Enable-MatchLog([string]$gameDir) {
    $ini = Join-Path $gameDir 'CompanionFiles.ini'
    $text = ''
    if (Test-Path -LiteralPath $ini) { $text = [IO.File]::ReadAllText($ini) }
    $eol = "`r`n"
    if ($text -and -not $text.Contains("`r`n")) { $eol = "`n" }
    $lines = New-Object System.Collections.Generic.List[string]
    if ($text) { foreach ($l in ($text.TrimEnd("`r", "`n") -split "`r?`n")) { $lines.Add($l) } }
    $start = -1
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i].Trim().TrimStart([char]0xFEFF) -ieq '[MatchLog]') { $start = $i; break }
    }
    if ($start -lt 0) {
        $lines.Add('[MatchLog]')
        $lines.Add('enabled = true')
    } else {
        $at = -1
        for ($i = $start + 1; $i -lt $lines.Count -and -not $lines[$i].TrimStart().StartsWith('['); $i++) {
            if ($lines[$i] -match '^\s*enabled\s*=\s*([^;]*)') { $at = $i; $value = $Matches[1].Trim(); break }
        }
        if ($at -ge 0) {
            if ($value -ieq 'true') { return $false }
            $lines[$at] = 'enabled = true'
        } else { $lines.Insert($start + 1, 'enabled = true') }
    }
    if ($text) { Copy-Item -LiteralPath $ini -Destination "$ini.kestrel-backup" -Force }
    [IO.File]::WriteAllText($ini, ($lines -join $eol) + $eol, $Utf8)
    return $true
}

function Read-Shared([string]$path) {
    $fs = New-Object IO.FileStream($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
    try {
        $ms = New-Object IO.MemoryStream
        $fs.CopyTo($ms)
        return , $ms.ToArray()
    } finally { $fs.Dispose() }
}

# Sends every log that is finished, or that nobody has written to for 30 minutes.
function Send-NewMatches {
    $sent = New-Object System.Collections.Generic.HashSet[string]
    if (Test-Path -LiteralPath $SentFile) { foreach ($l in [IO.File]::ReadAllLines($SentFile)) { [void]$sent.Add($l) } }
    $count = 0
    foreach ($game in (Get-GameDirs)) {
        $logs = Join-Path $game 'MatchLog'
        if (-not (Test-Path -LiteralPath $logs)) { continue }
        foreach ($f in @(Get-ChildItem -LiteralPath $logs -Filter '*.jsonl' -File | Sort-Object LastWriteTimeUtc)) {
            $stamp = '{0}|{1}' -f $f.Name, $f.Length
            if ($f.Length -eq 0 -or $sent.Contains($stamp)) { continue }
            $age = ([DateTime]::UtcNow - $f.LastWriteTimeUtc).TotalSeconds
            if ($age -lt 15) { continue }
            try {
                $bytes = Read-Shared $f.FullName
                $done = [Text.Encoding]::UTF8.GetString($bytes) -match '"t"\s*:\s*"end"'
                if (-not $done -and $age -lt 1800) { continue }
                [void](Invoke-RestMethod -Uri "$Site/api/matches" -Method Post -Body $bytes -ContentType 'application/x-ndjson' -TimeoutSec 60 -UseBasicParsing)
                [IO.File]::AppendAllText($SentFile, $stamp + "`r`n", $Utf8)
                Write-Log "sent $($f.Name)"
                $count++
            } catch {
                $code = 0
                if ($_.Exception.PSObject.Properties['Response'] -and $_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
                if ($code -eq 400 -or $code -eq 413) {
                    # The site cannot use this file. Do not try the same content again.
                    [IO.File]::AppendAllText($SentFile, $stamp + "`r`n", $Utf8)
                    Write-Log "skipped $($f.Name): HTTP $code"
                } else {
                    Write-Log "will retry $($f.Name): $($_.Exception.Message)"
                    return $count
                }
            }
        }
    }
    return $count
}

function Get-Shortcut { Join-Path ([Environment]::GetFolderPath('Startup')) 'Kestrel tracker.lnk' }

function Stop-Watchers {
    Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" |
        Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*KestrelTracker*tracker.ps1*-Watch*' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

if ($Uninstall) {
    Stop-Watchers
    Remove-Item -LiteralPath (Get-Shortcut) -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host 'Kestrel tracker removed. The match log of the game stays on; set enabled = false in CompanionFiles.ini to stop it.'
    return
}

if ($Once) { [void][IO.Directory]::CreateDirectory($Dir); Send-NewMatches; return }

if ($Watch) {
    $created = $false
    $mutex = New-Object Threading.Mutex($true, 'KestrelMatchTracker', [ref]$created)
    if (-not $created) { return }
    Write-Log 'watching'
    $wait = 10
    while ($true) {
        try { [void](Send-NewMatches) } catch { Write-Log "error: $($_.Exception.Message)" }
        Start-Sleep -Seconds $wait
    }
}

# Install
$games = @(Get-GameDirs)
if ($games.Count -eq 0) {
    Write-Host 'Origins TCG was not found on this PC. Start the game once on the PC you play on, then run this again.' -ForegroundColor Yellow
    return
}
[void][IO.Directory]::CreateDirectory($Dir)
$changed = $false
foreach ($g in $games) { if (Enable-MatchLog $g) { $changed = $true } }
Stop-Watchers
Invoke-WebRequest -Uri "$Site/tracker/tracker.ps1" -OutFile $Self -UseBasicParsing
$launch = '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -Watch' -f $Self
$exe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut((Get-Shortcut))
$link.TargetPath = $exe
$link.Arguments = $launch
$link.WindowStyle = 7
$link.Description = 'Sends finished Origins TCG matches to the Kestrel site'
$link.Save()
$old = Send-NewMatches
Start-Process -FilePath $exe -ArgumentList $launch -WindowStyle Hidden
Write-Host ''
Write-Host 'Kestrel tracker is running and will start with Windows.' -ForegroundColor Green
Write-Host "Match logging is on for: $($games -join ', ')"
if ($old -gt 0) { Write-Host "$old older matches were already logged and have been sent." }
if ($changed) { Write-Host 'If Origins is open, restart it now. Logging starts with the next launch.' -ForegroundColor Yellow }
