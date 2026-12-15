# Manual launch only. With no arguments or any unrecognised argument, do nothing.
if ($args.Count -ne 2 -or $args[0] -cnotin @('sampling','smearing') -or $args[1] -cne 'start') {
    throw 'Usage: .\run_pair.ps1 sampling start   OR   .\run_pair.ps1 smearing start'
}
$caseName = [string]$args[0]
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$project = Join-Path $here 'workspace\ecco_zn_dilute'
$production = Join-Path (Split-Path -Parent $here) 'ecco_b5\02_dftk\ecco_zn_dilute'
$environmentDir = Join-Path $production 'env_i9'
$worker = Join-Path $here 'worker.jl'
$reportDir = Join-Path $here "reports\$caseName"
$logs = Join-Path $here "logs\$caseName"
$completed = Join-Path $reportDir 'complete.toml'
$mutex = [Threading.Mutex]::new($false, 'Local\ECCO-B5-c126')
$owned = $false
$savedStage = $env:ECCO_FOLLOWUP_STAGE
$savedLoad = $env:JULIA_LOAD_PATH

function Confirm-FollowupInputs {
    $manifest = Join-Path $here 'inputs.sha256'
    foreach ($line in Get-Content -LiteralPath $manifest -Encoding UTF8) {
        if ($line -cnotmatch '^([a-f0-9]{64})  (.+)$') { throw 'Malformed input manifest.' }
        $expected = $Matches[1]
        $file = Join-Path $here $Matches[2]
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) {
            throw "An input changed. Review before launching any work: $file"
        }
    }
    if (Test-Path -LiteralPath $completed) { throw "Case already completed. See $completed" }
    if ($caseName -ceq 'smearing' -and
        -not (Test-Path -LiteralPath (Join-Path $here 'reports\sampling\complete.toml') -PathType Leaf)) {
        throw 'The optional width comparison requires a completed sampling comparison.'
    }
    # Never follow a junction or symlink into the production result tree.
    foreach ($path in @($here, (Join-Path $here 'workspace'), $project, (Join-Path $here 'logs'),
        $logs, (Join-Path $here 'reports'), $reportDir)) {
        if ((Test-Path -LiteralPath $path) -and
            ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Unsafe output path: $path"
        }
    }
    foreach ($item in Get-ChildItem -LiteralPath $project -Recurse -Force) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Link in workspace: $($item.FullName)" }
    }
}

function Confirm-FollowupCapacity([string]$StageName) {
    if (@(Get-Process -Name julia -ErrorAction SilentlyContinue).Count -ne 0) {
        throw 'A Julia process is running. No new job was started.'
    }
    $memory = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory
    $free = [double]$memory.AvailableBytes / 1GB
    $commit = ([double]$memory.CommitLimit - [double]$memory.CommittedBytes) / 1GB
    $disk = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($here)).AvailableFreeSpace / 1GB
    Write-Host ('{0}   Available RAM {1:N1} GiB   Commit headroom {2:N1} GiB   Disk {3:N1} GiB' -f $StageName,$free,$commit,$disk)
    if ($free -lt 45 -or $commit -lt 50 -or $disk -lt 15) {
        throw 'Deferred. The starting margins are 45 GiB RAM, 50 GiB commit headroom and 15 GiB disk.'
    }
}

try {
    try { $owned = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owned = $true }
    if (-not $owned) { throw 'A c126 launcher already owns the lock.' }
    Confirm-FollowupInputs
    $juliaExe = (Get-Command julia -CommandType Application | Select-Object -First 1).Source
    $versionOption = @()
    if (Get-Command juliaup -CommandType Application -ErrorAction SilentlyContinue) { $versionOption = @('+1.13.3') }
    $env:JULIA_LOAD_PATH = '@;@stdlib'
    [void][IO.Directory]::CreateDirectory($logs)
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    foreach ($stageName in @('twin','zn1','analyse')) {
        Confirm-FollowupCapacity $stageName
        $env:ECCO_FOLLOWUP_STAGE = "$caseName/$stageName"
        $out = Join-Path $logs "$stamp-$stageName.log"
        $err = Join-Path $logs "$stamp-$stageName.err"
        $options = $versionOption + @('--startup-file=no','--threads=16','--heap-size-hint=42G',
            ('"--project=' + $environmentDir + '"'), ('"' + $worker + '"'), $caseName, $stageName)
        Write-Host "Stage $stageName. Output goes to $out"
        $job = Start-Process -FilePath $juliaExe -ArgumentList $options -WorkingDirectory $project `
            -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -Wait -PassThru
        if ($job.ExitCode -ne 0) {
            throw "The $stageName stage failed ($($job.ExitCode)). See $out and $err. Later stages were skipped."
        }
        if (-not (Select-String -LiteralPath $out -Pattern "^FOLLOWUP_END .* $caseName $stageName$" -Quiet)) {
            throw "Missing completion record for $stageName. Inspect $out"
        }
    }
    if (-not (Test-Path -LiteralPath $completed -PathType Leaf)) { throw 'Comparison receipt missing.' }
    Write-Host "Pair complete. See $reportDir\comparison.csv"
    Get-Content -LiteralPath $completed -Encoding UTF8
}
finally {
    $env:ECCO_FOLLOWUP_STAGE = $savedStage
    $env:JULIA_LOAD_PATH = $savedLoad
    if ($owned) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
