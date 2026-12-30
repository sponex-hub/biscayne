# Starts the game with the recommended settings and writes a log for every run.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\play.ps1 -Game "D:\Games\GTA VI\game_scarlett_master.exe"
#
# The game path is remembered in play.local.txt (not committed), so later runs need no argument.
# Each run writes logs\<date_time>\err.txt (the runtime's log) and out.txt. Share err.txt when reporting a crash.
param(
    [string]$Game = '',
    [switch]$Diag,               # use target\diag (with diagnostics) instead of target\release
    [switch]$SeriesX,            # run as the larger console (about half the frame rate of the default Series S mode)
    [switch]$NoWarm,             # skip the shader warm-up even if this build has not done it
    [switch]$Warm,               # redo the shader warm-up even if this build already did it
    [switch]$NoPrecompile,       # skip pre-building render pipelines before launch
    [switch]$Precompile,         # force pre-building render pipelines even if already up to date
    [switch]$PrecompileUsed      # pre-build only --used pipelines instead of all recorded pipelines
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$remember = Join-Path $root 'play.local.txt'
if (-not $Game -and (Test-Path $remember)) { $Game = (Get-Content $remember -Raw).Trim() }
if (-not $Game) { throw 'Pass -Game "<path to game_scarlett_master.exe>" once.' }
if (-not (Test-Path $Game)) { throw "Game executable not found: $Game" }
Set-Content -Path $remember -Value $Game -Encoding utf8

$build = if ($Diag) { 'diag' } else { 'release' }
$exe = Join-Path $root "target\$build\biscayne.exe"
if (-not (Test-Path $exe)) {
    throw "Not built yet: $exe. Build first: cargo build --locked --release -p victory"
}

# Recommended preset (shadowdog00's, tested on an RTX 5060 Ti and an RX 6700 XT 12 GB).
# Cache and saves default to %LOCALAPPDATA%\victory.
$env:VICTORY_DISPLAY_MODE        = '1280x720'   # indoor walls draw with this
$env:VICTORY_SHADER_LOOP_LIMIT   = '256'        # without it the GPU hangs in the open world
$env:VICTORY_RELAY               = '2'
$env:VICTORY_INDIRECT_WINDOW     = '1'          # if the game loses the GPU, remove this first
$env:VICTORY_LATE_WAIT           = '3'
$env:VICTORY_LATE_WAIT_LISTS     = '256'        # avoid 160+ ms stalls on the default 128 in-flight list cap
$env:VICTORY_WIDE_BACK           = '1'
$env:VICTORY_WIDE_REFRESH        = '1'          # parallelize buffer refreshes across CPU threads
$env:VICTORY_KEEP_SNAPSHOTS      = '1'          # reuse CPU shadow snapshots across frames
$env:VICTORY_KEEP_SNAPSHOTS_MB   = '256'
$env:VICTORY_CARD_BUFFERS_MIN_MB = '1'
$env:VICTORY_CARD_BUFFERS_MB     = '1536'       # keep all >=1 MiB shader-written buffers on GPU (0 MB CPU fallback)
$env:VICTORY_TEXTURE_DROP_MIPS   = '1'          # drop 1 mip on large 2D textures (4x less VRAM, keeps character textures crisp)
$env:VICTORY_TEXTURE_BUDGET_MB   = '3584'       # keep texture pool under 3.5 GB so VRAM never spills to system RAM
$env:VICTORY_JOIN_COPIES         = '1'
$env:VICTORY_CARD_REHASH_RUNS    = '1'
$env:VICTORY_GPU_DETILE          = '0'          # disable per-texture GPU detile allocs until pooled scratch ring is ready
$console = if ($SeriesX) { 'series-x' } else { 'series-s' }

# Shader warm-up: without it every shader is translated and compiled while the game runs, behind a
# black screen (the loading screen included). Run once per build of victory.exe: on the first run
# and after every update or rebuild (a new exe can translate differently). Same settings as the
# game, so it fills the entries the game looks up. -NoWarm skips it; -Warm forces it.
$exeInfo = Get-Item $exe
$stamp = "$($exeInfo.Length)|$($exeInfo.LastWriteTimeUtc.Ticks)|$env:VICTORY_SHADER_LOOP_LIMIT"
$stampFile = Join-Path $root 'play.local.warm'
$warmed = (Test-Path $stampFile) -and ((Get-Content $stampFile -Raw).Trim() -eq $stamp)
if ($Warm -or (-not $NoWarm -and -not $warmed)) {
    $gameDir = Split-Path -Parent $Game
    Write-Host "Translating the game's shaders for this build (once per build; 5-15 min the first time)..."
    & $exe warm "$gameDir"
    if ($LASTEXITCODE -eq 0) {
        Set-Content -Path $stampFile -Value $stamp -Encoding utf8
    } else {
        Write-Warning "Shader warm-up failed (exit code $LASTEXITCODE); the game will translate shaders while it runs."
    }
}

# Pre-build render pipelines (graphics, mesh, compute) into the D3D12 Pipeline Library
# before starting the game so they load in milliseconds instead of compiling mid-frame.
# Only runs when the binary or recorded pipeline list changed (or when -Precompile is passed).
$createdFile = Join-Path $env:LOCALAPPDATA 'victory\cache\created-pipelines.bin'
$createdStamp = if (Test-Path $createdFile) {
    $ci = Get-Item $createdFile
    "$($ci.Length)|$($ci.LastWriteTimeUtc.Ticks)"
} else { '' }
$preStamp = "$stamp|$createdStamp|$PrecompileUsed"
$preStampFile = Join-Path $root 'play.local.precompile'
$precompiled = (Test-Path $preStampFile) -and ((Get-Content $preStampFile -Raw).Trim() -eq $preStamp)
if ($Precompile -or (-not $NoPrecompile -and -not $precompiled)) {
    $gameDir = Split-Path -Parent $Game
    $preArgs = @('precompile')
    if ($PrecompileUsed) { $preArgs += '--used' }
    $preArgs += $gameDir
    Write-Host "Pre-building render pipelines before launch ($(if ($PrecompileUsed) { '--used' } else { 'all recorded' }))..."
    & $exe @preArgs
    if ($LASTEXITCODE -eq 0) {
        Set-Content -Path $preStampFile -Value $preStamp -Encoding utf8
    } else {
        Write-Warning "Pipeline precompile exited with code $LASTEXITCODE; continuing to launch."
    }
}

$log = Join-Path $root ('logs\' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Force $log | Out-Null
"biscayne $build | console $console | $([Environment]::OSVersion.VersionString) | game $Game" | Set-Content (Join-Path $log 'run.txt') -Encoding utf8
Write-Host "Log: $log\err.txt"
$p = Start-Process -FilePath $exe -WorkingDirectory $root -PassThru `
    -ArgumentList 'run', "`"$Game`"", '--console', $console, '--execute' `
    -RedirectStandardError (Join-Path $log 'err.txt') -RedirectStandardOutput (Join-Path $log 'out.txt')
$p.WaitForExit()
"exit code $($p.ExitCode)" | Add-Content (Join-Path $log 'run.txt')
Write-Host "Game exited with code $($p.ExitCode). Log: $log\err.txt"
