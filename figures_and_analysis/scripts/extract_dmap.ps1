# Downsample a dmap_<id>.csv (CuO2 plane through the Zn: f1,f2,x_A,y_A,m_twin,m_zn,dm in muB/A^3) to
# every `Step`-th grid point, centred on the Zn (fractional coordinates wrapped into [-1/2, 1/2)),
# and write "x y dm" scanlines (blank line between scanlines) for pgfplots. The source grid runs with
# f1 fastest (b2r/local_analysis.jl, b4/series_analysis.jl). In-plane lattice vectors in Angstrom.
# Read-only on the source.
param([Parameter(Mandatory)] [string]$Source, [Parameter(Mandatory)] [string]$Out,
      [Parameter(Mandatory)] [double[]]$A1, [Parameter(Mandatory)] [double[]]$A2,
      [int]$Step = 2, [double]$HalfSpan = 0.5)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
$lines = [IO.File]::ReadAllLines($Source)
$dm = New-Object System.Collections.Generic.List[double]
$f1s = New-Object System.Collections.Generic.HashSet[string]
for ($i = 1; $i -lt $lines.Count; $i++) {
    if ([string]::IsNullOrWhiteSpace($lines[$i])) { continue }
    $p = $lines[$i].Split(',')
    [void]$f1s.Add($p[0])
    $dm.Add([double]::Parse($p[6], $inv))
}
$n1 = $f1s.Count; $n2 = $dm.Count / $n1
$h1 = [int][math]::Ceiling($HalfSpan * $n1)
$h2 = [int][math]::Ceiling($HalfSpan * $n2)
$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine('x y dm')
$min = 0.0; $max = 0.0; $cols = 0
for ($jj = -$h2; $jj -le $h2; $jj += $Step) {
    $j = (($jj % $n2) + $n2) % $n2
    $g2 = $jj / $n2
    $cols = 0
    for ($ii = -$h1; $ii -le $h1; $ii += $Step) {
        $i = (($ii % $n1) + $n1) % $n1
        $g1 = $ii / $n1
        $v = $dm[$j * $n1 + $i]
        $min = [math]::Min($min, $v); $max = [math]::Max($max, $v)
        $x = $g1 * $A1[0] + $g2 * $A2[0]; $y = $g1 * $A1[1] + $g2 * $A2[1]
        [void]$sb.AppendLine([string]::Format($inv, '{0:F4} {1:F4} {2:0.0000e+00}', $x, $y, $v))
        $cols++
    }
    [void]$sb.AppendLine('')
}
[IO.File]::WriteAllText($Out, $sb.ToString())
"{0}: grid {1}x{2}, step {3} -> {4} points per scanline; dm range {5:E3} .. {6:E3} muB/A^3" -f (Split-Path $Source -Leaf), $n1, $n2, $Step, $cols, $min, $max
