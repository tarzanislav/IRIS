@echo off
setlocal EnableExtensions
title IRIS - instalacia na pocitac v ucebni
cd /d "%~dp0"

rem --- prava spravcu
fltmc >nul 2>&1
if errorlevel 1 (
  echo Potvrdte okno Windows tlacidlom Ano...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)

echo.
echo  IRIS - instalacia na pocitac v ucebni
echo  ===========================================
echo.

rem --- 1. subory
echo [1/5] Kontrolujem subory...
if not exist "%~dp0iris-agent.exe" set "CHYBA=Chyba subor iris-agent.exe. Skopirujte cely priecinok." & goto chyba
if not exist "%~dp0agent.key" set "CHYBA=Chyba subor agent.key. Skopirujte ho zo servera do tohto priecinka." & goto chyba
findstr /b /i "console" "%~dp0agent.key" >nul
if not errorlevel 1 set "CHYBA=Toto je kluc konzoly. Do ucebne patri agent.key." & goto chyba
set "SUM="
if exist "%~dp0iris-agent.sha256" set /p SUM=<"%~dp0iris-agent.sha256"
if not defined SUM goto server
certutil -hashfile "%~dp0iris-agent.exe" SHA256 | findstr /i "%SUM%" >nul
if errorlevel 1 set "CHYBA=Subor iris-agent.exe je poskodeny alebo iny. Skopirujte ho znova." & goto chyba

:server
rem --- 2. server (pyta sa len prvykrat, potom ho cita zo server.txt)
if not exist "%~dp0server.txt" goto pytaj
set "HUB="
set /p HUB=<"%~dp0server.txt"
goto mam
:pytaj
set "HUB="
set /p HUB=Adresa servera IRIS (pyta sa len raz): 
:mam
if not defined HUB set "CHYBA=Chyba adresa servera. Zmazte server.txt a spustite znova." & goto chyba
set "HUB=%HUB: =%"
echo [2/5] Skusam spojenie so serverom...
powershell -NoProfile -Command "$c=New-Object Net.Sockets.TcpClient; try { if ($c.ConnectAsync('%HUB%',47620).Wait(5000)) { exit 0 } } catch { }; exit 1"
if errorlevel 1 set "CHYBA=Server neodpoveda. Skontrolujte kabel, switch, adresu (server.txt) a ci server bezi." & goto chyba
>"%~dp0server.txt" echo %HUB%

rem --- 3. sluzba
echo [3/5] Instalujem...
sc query IRIS-Lab >nul 2>&1
if errorlevel 1 goto instaluj
sc stop IRIS-Lab >nul 2>&1
ping -n 16 127.0.0.1 >nul
:instaluj
"%~dp0iris-agent.exe" install --hub "%HUB%" --key "%~dp0agent.key"
if errorlevel 1 set "CHYBA=Instalacia sa nepodarila. Odfotte text vyssie." & goto chyba

rem --- 4. budenie po sieti: vypnut rychle spustenie, povolit budenie sietovej karte
echo [4/5] Nastavujem budenie po sieti...
reg add "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Power" /v HiberbootEnabled /t REG_DWORD /d 0 /f >nul
powershell -NoProfile -Command "Get-NetAdapter -Physical | Where-Object { $_.MediaType -eq '802.3' } | ForEach-Object { Set-NetAdapterPowerManagement -Name $_.Name -WakeOnMagicPacket Enabled -NoRestart -ErrorAction SilentlyContinue; powercfg /deviceenablewake $_.InterfaceDescription }" >nul 2>&1

rem --- 5. kontrola
echo [5/5] Overujem, ze sluzba bezi...
ping -n 11 127.0.0.1 >nul
sc query IRIS-Lab | find "RUNNING" >nul
if errorlevel 1 set "CHYBA=Sluzba sa nespustila. Restartujte pocitac a pozrite sa do konzoly." & goto chyba
color 2F
echo.
echo  HOTOVO. Pocitac %COMPUTERNAME% sa o chvilu ukaze v konzole.
echo  Mozete vybrat USB kluc a ist na dalsi.
echo.
pause
exit /b 0

:chyba
color 4F
echo.
echo  CHYBA: %CHYBA%
echo.
pause
exit /b 1
