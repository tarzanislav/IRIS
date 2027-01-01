# Porovnanie učenia čítačky riadkov (OCR) IRIS v C# a v Ruste na tomto počítači.
# Nič neinštaluje, nič neposiela na sieť. Riadky nakreslí z vymyslených textov písmami Windows.
# Výsledok sú len čísla v súbore vysledok.txt.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$rust = Join-Path $here 'step.exe'
$cs = Join-Path $here 'krok-cs.exe'
$start = Join-Path $here 'start.iris'
$batch = Join-Path $here 'davka.iris'
$report = Join-Path $here 'vysledok.txt'
$seconds = if ($env:IRIS_MERANIE_SEKUNDY) { [int]$env:IRIS_MERANIE_SEKUNDY } else { 12 }
if (-not ((Test-Path $rust) -and (Test-Path $cs))) { Write-Host 'Chýba step.exe alebo krok-cs.exe. Skopírujte celý priečinok.'; return }

# jeden alebo viac rovnakých behov naraz; vráti ich výpisy
function Run($exe, $arguments, $environment, $times = 1) {
    foreach ($name in $environment.Keys) { Set-Item "env:$name" $environment[$name] }
    try {
        $runs = @(1..$times | ForEach-Object {
            $out, $err = (Join-Path $here "vystup$_.tmp"), (Join-Path $here "chyba$_.tmp")
            $p = Start-Process -FilePath $exe -ArgumentList $arguments -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -PassThru
            $null = $p.Handle # bez toho nie je návratový kód
            [pscustomobject]@{ Process = $p; Out = $out; Err = $err }
        })
        foreach ($r in $runs) { $r.Process.WaitForExit() }
    } finally {
        foreach ($name in $environment.Keys) { Remove-Item "env:$name" -ErrorAction SilentlyContinue }
    }
    foreach ($r in $runs) {
        if ($r.Process.ExitCode -ne 0) { throw ((Split-Path -Leaf $exe) + ' skončil chybou: ' + (Get-Content -Raw $r.Err)) }
        (Get-Content -Encoding UTF8 $r.Out | Where-Object { $_ -ne '' }) -join ' '
    }
    Remove-Item ($runs | ForEach-Object { $_.Out; $_.Err }) -ErrorAction SilentlyContinue
}

$rows = @()
function Say($line) { Write-Host $line; $script:rows += $line }
function Bench($threads, $precision) { @('bench', ('"' + $start + '"'), ('"' + $batch + '"'), $threads, $seconds) + @($precision | Where-Object { $_ }) }
function Measure-Step($exe, $threads, $environment, $precision) {
    Say ($(if ($precision) { "[$precision] " }) + (Run $exe (Bench $threads $precision) $environment))
}
# priepustnosť celého počítača: súčet riadkov za sekundu (priemer) všetkých behov naraz
function Measure-Throughput($times, $threads, $lines) {
    $sum = 0.0
    foreach ($line in (Run $rust (Bench $threads 'auto') @{ STEP_LINES = "$lines" } $times)) {
        if ($line -notmatch 'priemerne ([0-9.]+) riadkov/s') { throw "nečakaný výpis: $line" }
        $sum += [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
    }
    Say ('[auto] {0} × {1} vlákien, dávka {2}: spolu {3} riadkov/s' -f $times, $threads, $lines, $sum.ToString('0.0', [Globalization.CultureInfo]::InvariantCulture))
}

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$logical = [Environment]::ProcessorCount
$load = (1..3 | ForEach-Object { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep 1 } | Measure-Object -Average).Average
if ($load -gt 25) {
    Write-Host ('POZOR: počítač práve pracuje ({0:0} %). Pozastavte na ňom učenie v konzole IRIS, počkajte pol minúty' -f $load)
    Write-Host 'a stlačte Enter. Inak by bol výsledok horší, než naozaj je.'
    if (-not [Console]::IsInputRedirected) { $null = Read-Host }
}
Write-Host 'Meranie trvá asi 7 minút. Počítač medzitým nechajte bez inej práce.'
Write-Host ''
if (-not ((Test-Path $start) -and (Test-Path $batch))) {
    Write-Host 'Kreslím 32 riadkov a nové váhy (start.iris, davka.iris)...'
    $null = Run $cs @('prepare', ('"' + $here + '"')) @{}
}
$head = @(
    'IRIS, meranie učenia 2 (2. 1. 2027): 32 riadkov, dopredu, CTC, dozadu, orezanie, AdamW.',
    ('Procesor: {0} jadier, {1} logických procesorov; zaťaženie pred meraním {2:0} %' -f $cpu.NumberOfCores, $logical, $load),
    ''
)
foreach ($t in @(1, 4, 8, 14, 20 | Where-Object { $_ -le $logical }) + @($logical) | Sort-Object -Unique) {
    Measure-Step $cs $t @{}
    Measure-Step $rust $t @{} 'float'
    Measure-Step $rust $t @{} 'fixed16'
}
Say ''
Say 'Celý počítač (viac učení naraz, väčšia dávka; presnosť si vyberie program):'
foreach ($t in @(8, $logical | Where-Object { $_ -le $logical } | Sort-Object -Unique)) { foreach ($lines in 32, 64) { Measure-Throughput 1 $t $lines } }
if ($logical -ge 4) { Measure-Throughput 2 ([int][Math]::Floor($logical / 2)) 32 }
if ($logical -ge 12) { Measure-Throughput 3 ([int][Math]::Floor($logical / 3)) 32 }
Say ''
Say 'Bez AVX2 (len SSE2):'
$t = [Math]::Min(8, $logical)
Measure-Step $cs $t @{ DOTNET_EnableAVX = '0' }
Measure-Step $rust $t @{ IRIS_CORE_KERNELS = 'b' } 'float'
Measure-Step $rust $t @{ IRIS_CORE_KERNELS = 'b' } 'fixed16'
$head + $rows | Set-Content -Encoding UTF8 $report
Write-Host ''
Write-Host 'HOTOVO. Výsledok je v súbore vysledok.txt v tomto priečinku.'
