# The trial of the classroom package on a real Windows (only on a computer that may be changed, as the runner of CI):
# the installation over version 0.6.3, again over itself, and everything that must end with an error and change nothing.
#   skuska.ps1 -Agent <iris-agent.exe> -Hub <iris-hub.exe> -Old <iris-agent.exe of v0.6.3> [-Console <iris-console.exe>]
param(
    [Parameter(Mandatory)] [string] $Agent,
    [Parameter(Mandatory)] [string] $Hub,
    [Parameter(Mandatory)] [string] $Old,
    [string] $Console
)
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true' -and $env:IRIS_SKUSKA -ne 'ano') { throw 'this changes the computer: only in CI (or IRIS_SKUSKA=ano)' }
$Agent, $Hub, $Old = (Resolve-Path $Agent).Path, (Resolve-Path $Hub).Path, (Resolve-Path $Old).Path
$work = Join-Path ([IO.Path]::GetTempPath()) "IRIS skuska's"
$data, $program, $staging = "$env:ProgramData\IRIS Lab", "$env:ProgramFiles\IRIS Lab", "$env:ProgramFiles\IRIS Lab instalacia"
$me = [Environment]::MachineName
$package, $server = "$work\balik", "$work\server"
New-Item -ItemType Directory $package, $server -Force | Out-Null
Copy-Item "$PSScriptRoot\INSTALUJ.cmd" $package
Copy-Item $Agent "$package\iris-agent.exe"
function Sum($file) { (Get-FileHash $file).Hash.ToLower() | Set-Content -Encoding ascii ($file -replace '\.exe$', '.sha256') }
Sum "$package\iris-agent.exe"
$first = "$package\$($me.ToUpperInvariant()).prvotny"

function Check($ok, $what) { if (-not $ok) { throw "FAILED: $what" }; Write-Host "  ok: $what" }
function Run($expected, $text, $why, [string[]] $with = @('/ticho')) {
    Write-Host "--- $why"
    $start = [Diagnostics.ProcessStartInfo]::new("$env:SystemRoot\System32\cmd.exe", "/d /s /c `"`"$package\INSTALUJ.cmd`" $with < nul`"")
    $start.RedirectStandardOutput = $true; $start.StandardOutputEncoding = [Text.Encoding]::UTF8; $start.UseShellExecute = $false
    $process = [Diagnostics.Process]::Start($start)
    $out = $process.StandardOutput.ReadToEnd(); $process.WaitForExit()
    Write-Host $out
    Check ($process.ExitCode -eq $expected -and $out.Contains($text)) "exit $expected with '$text' (was $($process.ExitCode))"
    Check (-not (Test-Path $staging)) 'nothing left of the installation itself'
}
function Hub { & $Hub @args --folder $server | Write-Host; if ($LASTEXITCODE) { throw "iris-hub $args" } }
function OnlyAdministrators {
    $acl = Get-Acl $data
    $who = $acl.Access | ForEach-Object { $_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value } | Sort-Object -Unique
    $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
    Check ($acl.AreAccessRulesProtected -and "$who" -eq 'S-1-5-18 S-1-5-32-544' -and $owner -eq 'S-1-5-32-544') "the data only for the system and administrators ($who, owner $owner)"
}

$run = $null
try {
    # the version before, as it was installed
    $bytes = [byte[]]::new(32); [Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    Set-Content -Encoding ascii "$work\agent.key" ([Convert]::ToBase64String($bytes))
    & $Old install --hub 127.0.0.1 --key "$work\agent.key"
    Check ($LASTEXITCODE -eq 0 -and (Get-Service IRIS-Lab).Status -eq 'Running' -and (Test-Path "$data\agent.key")) 'version 0.6.3 runs here'
    Set-Content "$program\stary-subor.txt" 'x'

    # an optional folder goes to the desktop of the one who installs, before anything else and only by a double click
    $desktop = Join-Path ([Environment]::GetFolderPath('Desktop')) 'IRIS meranie'
    New-Item -ItemType Directory "$package\meranie" | Out-Null
    Set-Content "$package\meranie\subor.txt" 'x'
    Run 1 'server.txt' 'no address of the server'
    Check (-not (Test-Path $desktop)) 'nothing on the desktop in the silent mode'
    foreach ($i in 1, 2) { Run 1 'server.txt' 'the same by a double click' @(' ') }
    Check ((Get-ChildItem -Recurse $desktop).Name -join ' ' -eq 'subor.txt') 'the measuring on the desktop, once'
    Remove-Item -Recurse $desktop, "$package\meranie"
    Set-Content -Encoding ascii "$package\server.txt" '127.0.0.1'
    Run 1 'Server neodpovedá' 'no server'
    $run = Start-Process $Hub -ArgumentList 'run', '--folder', "`"$server`"", '--wake', 'no' -PassThru -NoNewWindow -RedirectStandardOutput "$work\hub.txt"
    for ($i = 0; $i -lt 60 -and -not (Get-NetTCPConnection -LocalPort 47620 -State Listen -ErrorAction Ignore); $i++) { Start-Sleep 1 }
    Run 1 'Chýba prvotný kľúč' 'no first key'
    Hub enroll add 'INY-POCITAC' --out $package
    Run 1 'iného počítača' 'the first key of another computer'
    Remove-Item "$package\INY-POCITAC.prvotny"
    Hub enroll add $me --out $package
    $good = Get-Content $first -Raw
    Set-Content -Encoding ascii $first ($good -replace 'kod ....', 'kod AAAA')
    Run 1 'prvotný kľúč neprijal' 'a wrong first key'
    Set-Content -Encoding ascii $first $good
    Copy-Item "$package\iris-agent.exe" "$work\agent.exe"; Set-Content "$package\iris-agent.exe" 'x'
    Run 1 'poskodeny' 'a damaged program'
    Copy-Item "$work\agent.exe" "$package\iris-agent.exe" -Force
    Check ((Get-Service IRIS-Lab).Status -eq 'Running' -and (Test-Path "$data\agent.key") -and (Test-Path "$program\stary-subor.txt")) 'after every error the version before is as it was'

    # the folder of the version before belongs to another administrator of this computer, as after an installation by him
    Write-Host "  the folder of 0.6.3 is owned by $((Get-Acl $data).Owner)"
    $password = ConvertTo-SecureString "$([guid]::NewGuid())aA1!" -AsPlainText -Force
    foreach ($who in 'iris-spravca', 'iris-ziak') { New-LocalUser $who -Password $password | Out-Null }
    Add-LocalGroupMember -SID 'S-1-5-32-544' -Member 'iris-spravca'
    icacls $data /setowner iris-ziak | Out-Null
    Run 1 'nezaložila inštalácia IRIS' 'a folder whose owner is no administrator'
    icacls $data /setowner iris-spravca | Out-Null
    Check ((Get-Acl $data).Owner -like '*\iris-spravca') 'owned by another administrator'

    Run 0 'HOTOVO' 'over version 0.6.3'
    Check (-not (Test-Path "$data\agent.key") -and -not (Test-Path "$program\stary-subor.txt")) 'the version before is gone with its key'
    Check ((Test-Path "$data\node.key") -and -not (Test-Path $first) -and -not (Test-Path "$server\enroll\$me.prvotny")) 'its own key, the first key gone on both sides'
    Check ((Get-Service IRIS-Lab).Status -eq 'Running' -and (Get-FileHash "$program\iris-agent.exe").Hash -eq (Get-FileHash $Agent).Hash) 'the service runs with the new program'
    Check ((Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Power').HiberbootEnabled -eq 0) 'fast startup is off'
    OnlyAdministrators
    Hub enroll list

    $key = Get-Content "$data\node.key" -Raw
    Run 0 'HOTOVO' 'again over itself, without a first key'
    Check ((Get-Content "$data\node.key" -Raw) -eq $key) 'with the same key'
    OnlyAdministrators

    Write-Host '--- in a window'
    Run 0 'HOTOVO' 'the double click' @()

    Hub enroll release $me
    Run 1 'Chýba prvotný kľúč' 'released on the server: a new first key is needed'
    Hub enroll add $me --out $package
    Run 0 'HOTOVO' 'enrolled again'
    Check ((Get-Content "$data\node.key" -Raw) -ne $key) 'with another key'

    Write-Host '--- removal'
    & "$program\iris-agent.exe" uninstall --later
    for ($i = 0; $i -lt 30 -and ((Get-Service IRIS-Lab -ErrorAction Ignore) -or (Test-Path $program) -or (Test-Path $data)); $i++) { Start-Sleep 5 }
    Check (-not (Get-Service IRIS-Lab -ErrorAction Ignore) -and -not (Test-Path $program) -and -not (Test-Path $data)) 'nothing is left'

    # a folder of that name that somebody else made: an error, and it stays as it is
    New-Item -ItemType Directory $data | Out-Null
    Set-Content "$data\cudzie.txt" 'x'
    Hub enroll release $me
    Hub enroll add $me --out $package
    Run 1 'nezaložila inštalácia IRIS' 'a folder somebody else made'
    Check ((Get-Content "$data\cudzie.txt") -eq 'x' -and -not (Get-Service IRIS-Lab -ErrorAction Ignore) -and (Test-Path $first)) 'it is not touched, nothing installed, the first key unused'
    Remove-Item $data -Recurse
    New-Item -ItemType Directory "$work\inde" | Out-Null
    Set-Content "$work\inde\cudzie.txt" 'x'
    New-Item -ItemType Junction $data -Target "$work\inde" | Out-Null
    Run 1 'nezaložila inštalácia IRIS' 'a folder that leads elsewhere'
    Check (Test-Path "$work\inde\cudzie.txt") 'what it leads to is not touched'
    [IO.Directory]::Delete($data)
    Run 0 'HOTOVO' 'after it was taken away'
    Check (@(Get-Content "$env:SystemRoot\Logs\IRIS-instalacia.log" | Where-Object { $_ -eq 'CHYBA' -or $_.StartsWith('CHYBA: ') -or $_.StartsWith('HOTOVO') }).Count -ge 10) 'the log has every result'

    if ($Console) {
        Write-Host '--- the console'
        $there = "$work\konzola"
        New-Item -ItemType Directory "$there\kluc" -Force | Out-Null
        Set-Content "$there\kluc\stary.key" 'x'; Copy-Item $Console "$work\iris-console.exe"
        Set-Content -Encoding ascii "$work\server.txt" '127.0.0.1'
        $settings = "$env:APPDATA\IRIS Lab\console.json"
        New-Item -ItemType Directory (Split-Path $settings) -Force | Out-Null
        Set-Content $settings '{"hub":"10.0.0.1","port":47620,"key":"","key_folder":"","theme":"dark"}'
        $process = Start-Process "$work\iris-console.exe" -ArgumentList '--install', '--quiet', 'yes', '--key', "`"$server\console.key`"", '--folder', "`"$there`"" -Wait -PassThru
        $now = Get-Content $settings -Raw | ConvertFrom-Json
        Check ($process.ExitCode -eq 0 -and (Test-Path "$there\iris-console.exe")) 'installed'
        Check ((Get-ChildItem "$there\kluc").Name -eq 'konzola.key' -and $now.key_folder -eq "$there\kluc") 'only the new key'
        Check ($now.hub -eq '127.0.0.1' -and $now.theme -eq 'dark') 'the settings stay, the server from the package'
    }

    Write-Host 'ALL PASSED'
}
catch {
    Write-Host "::error::$_"
    foreach ($file in "$data\agent.log", "$server\logs\hub.log", "$work\hub.txt") { if (Test-Path $file) { Write-Host "=== $file"; Get-Content $file -Tail 40 } }
    exit 1
}
finally {
    foreach ($who in 'iris-spravca', 'iris-ziak') { Remove-LocalUser $who -ErrorAction Ignore }
    if ($run) { Stop-Process -Id $run.Id -Force -ErrorAction Ignore }
    if (Test-Path "$program\iris-agent.exe") { & "$program\iris-agent.exe" uninstall }
}
