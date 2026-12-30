# Porovnanie kroku učenia čítačky riadkov (OCR) IRIS v C# a v Ruste na tomto počítači.
# Nič neinštaluje, nič neposiela na sieť. Riadky nakreslí z vymyslených textov písmami Windows.
# Výsledok sú len čísla v súbore vysledok.txt.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$rust = Join-Path $here 'step.exe'
$cs = Join-Path $here 'krok-cs.exe'
$zip = Join-Path $here 'iris-krok-win-x64.zip'
$start = Join-Path $here 'start.iris'
$batch = Join-Path $here 'davka.iris'
$out = Join-Path $here 'vystup.tmp'
$err = Join-Path $here 'chyba.tmp'
$report = Join-Path $here 'vysledok.txt'
$seconds = 12
if (-not ((Test-Path $rust) -and (Test-Path $cs)) -and (Test-Path $zip)) { Expand-Archive -Path $zip -DestinationPath $here -Force }
if (-not ((Test-Path $rust) -and (Test-Path $cs))) { Write-Host 'Chýba iris-krok-win-x64.zip (step.exe a krok-cs.exe). Stiahnite ho z odkazu a dajte do tohto priečinka.'; return }

function Run($exe, $arguments, $environment) {
    foreach ($name in $environment.Keys) { Set-Item "env:$name" $environment[$name] }
    try {
        $p = Start-Process -FilePath $exe -ArgumentList $arguments -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -PassThru -Wait
    } finally {
        foreach ($name in $environment.Keys) { Remove-Item "env:$name" -ErrorAction SilentlyContinue }
    }
    if ($p.ExitCode -ne 0) { throw ((Split-Path -Leaf $exe) + ' skončil chybou: ' + (Get-Content -Raw $err)) }
    return (Get-Content -Encoding UTF8 $out | Where-Object { $_ -ne '' }) -join ' '
}

$rows = @()
function Measure-Step($exe, $threads, $environment) {
    $line = Run $exe @('bench', ('"' + $start + '"'), ('"' + $batch + '"'), $threads, $seconds) $environment
    Write-Host $line
    $script:rows += $line
}

Write-Host 'Meranie trvá asi 5 minút. Počítač medzitým radšej nechajte bez inej práce.'
Write-Host ''
if (-not ((Test-Path $start) -and (Test-Path $batch))) {
    Write-Host 'Kreslím 32 riadkov a nové váhy (start.iris, davka.iris)...'
    $null = Run $cs @('prepare', ('"' + $here + '"')) @{}
}
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1)
$head = @(
    'Krok učenia čítačky riadkov IRIS: 32 riadkov, dopredu, CTC, dozadu, orezanie, AdamW.',
    ('Procesor: {0} jadier, {1} logických procesorov' -f $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors),
    ''
)
foreach ($t in 1, 4, 8, 14, 20) {
    Measure-Step $cs $t @{}
    Measure-Step $rust $t @{}
}
Write-Host ''
Write-Host 'Ešte bez AVX2 (len SSE2), 8 vlákien:'
Measure-Step $cs 8 @{ DOTNET_EnableAVX = '0' }
Measure-Step $rust 8 @{ IRIS_CORE_KERNELS = 'b' }
Remove-Item $out, $err -ErrorAction SilentlyContinue
$head + $rows | Set-Content -Encoding UTF8 $report
Write-Host ''
Write-Host 'Hotovo. Výsledok je v súbore vysledok.txt.'
