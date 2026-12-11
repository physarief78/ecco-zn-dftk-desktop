# Extract joint-SCF histories (iteration, density residual, Hubbard residual, M, |M|, E) from B5 job logs
# into whitespace-separated .dat files for pgfplots. Read-only on the logs.
param([Parameter(Mandatory)] [string]$OutDir)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$J = Join-Path $RepoRoot 'logs\b5\jobs'
$T = Join-Path $RepoRoot 'logs\solver_trials'

function Read-Lines([string]$Path) {
    $fs = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
    try { $t = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() } finally { $fs.Dispose() }
    $t -split "`r?`n"
}

# Sections: (name, file, first line, last line, iteration offset)
function Export-Section([string]$Name, [string]$Path, [int]$From, [int]$To, [int]$Offset = 0, [switch]$Append) {
    $lines = Read-Lines $Path
    if ($To -le 0 -or $To -gt $lines.Count) { $To = $lines.Count }
    $rows = @{}; $res = @{}
    for ($i = $From - 1; $i -lt $To; $i++) {
        $line = $lines[$i]
        if ($line -match '^VERIFY_STANDARD_SCF') { break }
        if ($line -match '^JOINT_RES iteration=(\d+) density=(\S+) Hubbard=(\S+)') {
            $res[[int]$matches[1]] = @([double]::Parse($matches[2], $inv), [double]::Parse($matches[3], $inv))
            continue
        }
        if ($line -match '^\s*(\d+)\s+(-\d+\.\d+)\s') {
            $tok = ($line.Trim() -split '\s+')
            $n = [int]$tok[0]
            $rows[$n] = @([double]::Parse($tok[1], $inv), [double]::Parse($tok[-5], $inv), [double]::Parse($tok[-4], $inv))
        }
    }
    $file = Join-Path $OutDir "$Name.dat"
    $out = New-Object System.Collections.Generic.List[string]
    if (-not $Append -or -not (Test-Path $file)) { $out.Add('it drho hub M absM E') }
    foreach ($n in ($res.Keys | Sort-Object)) {
        $r = $res[$n]
        $m = if ($rows.ContainsKey($n)) { $rows[$n] } else { @([double]::NaN, [double]::NaN, [double]::NaN) }
        $out.Add(('{0} {1:0.000000e+00} {2:0.000000e+00} {3:F4} {4:F4} {5:F9}' -f ($n + $Offset), $r[0], $r[1], $m[1], $m[2], $m[0]).Replace(',', '.'))
    }
    if ($Append) { Add-Content -LiteralPath $file -Value $out -Encoding ASCII } else { Set-Content -LiteralPath $file -Value $out -Encoding ASCII }
    "{0,-22} {1,4} rows (from {2})" -f $Name, $res.Count, (Split-Path $Path -Leaf)
    return $res.Count
}

# First steps of the ordinary verification SCF of a job (DFTK table after VERIFY_STANDARD_SCF):
# step and density residual 10^log10(drho)
function Export-Verify([string]$Name, [string]$Path, [int]$From, [int]$To) {
    $lines = Read-Lines $Path
    if ($To -le 0 -or $To -gt $lines.Count) { $To = $lines.Count }
    $out = New-Object System.Collections.Generic.List[string]
    $out.Add('it drho')
    $on = $false
    for ($i = $From - 1; $i -lt $To; $i++) {
        $line = $lines[$i]
        if ($line -match '^VERIFY_STANDARD_SCF') { $on = $true; continue }
        if ($on -and $line -match '^\s*(\d+)\s+(-\d+\.\d+)\s') {
            $tok = ($line.Trim() -split '\s+')
            $out.Add(('{0} {1:0.000000e+00}' -f [int]$tok[0], [math]::Pow(10, [double]::Parse($tok[-6], $inv))).Replace(',', '.'))
        }
    }
    Set-Content -LiteralPath (Join-Path $OutDir "$Name.dat") -Value $out -Encoding ASCII
    "{0,-22} {1,4} rows (verification, from {2})" -f $Name, ($out.Count - 1), (Split-Path $Path -Leaf)
}

$k4 = "$J\c56_zn1_k4x4x1s_t003.log"
$n1 = Export-Section 'c56_k4_twinseed' $k4 7 265
$n1 = ($n1 | Select-Object -Last 1)
Export-Section 'c56_k4_twinseed' $k4 266 364 -Offset $n1 -Append | Out-Null
Export-Section 'c56_k4_reseed'   $k4 365 0
Export-Section 'c56_k4_trial_kA' "$T\20261126-071026_zn56_baseline_solver_trial.jl.log" 9 0
Export-Section 'c56_k4_trial_kB' "$T\20261126-150725_zn56_baseline_solver_trial.jl.log" 9 0
Export-Section 'c56_kA'          "$J\c56_zn1_kA_t003.log" 7 0
Export-Section 'c56_kB'          "$J\c56_zn1_kB_t003.log" 7 0
$ka = "$J\c112_zn1_kA_t003.log"
Export-Section 'c112_kA_twinseed' $ka 11 243
Export-Section 'c112_kA_reseed'   $ka 244 0
Export-Section 'c112_kB'          "$J\c112_zn1_kB_t003.log" 11 0

# c126 (5.6 % Zn), 2026-12-01 to 12-07: every SCF step of the Zn cell in chronological order
# (iteration offsets accumulate over the runs), the ordinary verifications of the last two jobs,
# and the fixed-spin-moment curve of the converged FSM run.
$B = Join-Path $RepoRoot 'logs\b5_trials'
$Z = "$J\c126_zn1_kA_t003.log"
Export-Section 'c126_run1'  $Z 12 378                                     # from the twin, 40 steps, stall guard
Export-Section 'c126_run2'  $Z 391 799 -Offset 40                         # from the step-40 output, 45 steps
Export-Section 'c126_blend' "$B\trial_c126_zn1_blend7030.log" 19 0 -Offset 85   # 70/30 seed trial, 16 steps
Export-Section 'c126_fsm1'  "$B\converge_c126_fsm.log" 6 0 -Offset 101     # FSM point 1 at M = -0.2964, 80 steps
Export-Section 'c126_fsm2'  "$B\converge_c126_fsm2.log" 8 64 -Offset 181   # FSM run 2, point 1, 5 steps
Export-Section 'c126_fsm2'  "$B\converge_c126_fsm2.log" 65 0 -Offset 186 -Append   # point 2, 7 steps (restart)
Export-Section 'c126_fsm3'  "$B\converge_c126_fsm3.log" 9 265 -Offset 193  # FSM run 3, point 2, 25 steps
Export-Section 'c126_fsm3'  "$B\converge_c126_fsm3.log" 266 392 -Offset 218 -Append   # point 3, 12 steps
Export-Section 'c126_fsm3'  "$B\converge_c126_fsm3.log" 393 1057 -Offset 230 -Append  # point 4, 12 steps
Export-Section 'c126_free'  "$B\converge_c126_fsm3.log" 1058 0 -Offset 242  # unconstrained release, 16 steps
Export-Section 'c126_prod1' $Z 816 948 -Offset 258                        # production from the seed, 6 steps
Export-Section 'c126_prod2' $Z 966 1125 -Offset 263                       # re-run from the step-5 checkpoint
Export-Verify  'c126_verify1' $Z 816 948
Export-Verify  'c126_verify2' $Z 966 1125

# FSM curve (fsm_curve_c126_zn1_fsm3.csv): M, M_KS, h = M_KS - M, F - E_free (micro-Ha, E_free from the
# release), eF_up - eF_down and dF/dM
$E0 = -6097.438577121831
$curve = Import-Csv (Join-Path $RepoRoot 'results\b5_trials\fsm_curve_c126_zn1_fsm3.csv')
$out = New-Object System.Collections.Generic.List[string]
$out.Add('point M Mks h dF deF dFdM')
foreach ($r in $curve) {
    $F = [double]::Parse($r.F_exact_Ha, $inv)
    $out.Add(('{0} {1:F8} {2:F8} {3:0.0000e+00} {4:F6} {5:0.0000e+00} {6:0.0000e+00}' -f [int][double]::Parse($r.step, $inv),
        [double]::Parse($r.M_target, $inv), [double]::Parse($r.M_KS, $inv), [double]::Parse($r.h_M_muB, $inv),
        (1e6 * ($F - $E0)), [double]::Parse($r.deF_Ha, $inv), [double]::Parse($r.dFdM_Ha_per_muB, $inv)).Replace(',', '.'))
}
Set-Content -LiteralPath (Join-Path $OutDir 'c126_fsm_curve.dat') -Value $out -Encoding ASCII
"c126_fsm_curve          {0,4} rows" -f ($out.Count - 1)
