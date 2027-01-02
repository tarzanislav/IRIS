@echo off
setlocal EnableExtensions DisableDelayedExpansion
title IRIS - instalacia na pocitac vypoctovej siete
rem IRIS 0.7.0: dvojklik = okno s vysledkom; INSTALUJ.cmd /ticho = bez okna a otazok, vysledok je navratovy kod
rem (0 hotovo, 1 chyba, 5 bez prav spravcu) a zapis v C:\Windows\Logs\IRIS-instalacia.log
set "TICHO="
set "PRIPRAVA="
if /i "%~1"=="/ticho" set "TICHO=1"
set "PLOCHA="
if /i "%~1"=="/plocha-hotova" set "PLOCHA=1"
set "JA=%~f0"
set "BALIK=%~dp0"
set "SYS=%SystemRoot%\System32"
rem 32-bitovy program na dialku vidi spravny priecinok len ako Sysnative
if exist "%SystemRoot%\Sysnative\cmd.exe" set "SYS=%SystemRoot%\Sysnative"
cd /d "%SYS%"

rem --- nepovinny priecinok meranie ide na plochu toho, kto instaluje (bez prav spravcu; nic z neho sa nespusta)
if exist "%BALIK%meranie\" if not defined TICHO if not defined PLOCHA "%SYS%\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$d = [Environment]::GetFolderPath('Desktop'); $c = Join-Path $d 'IRIS meranie'; if ($d -and -not (Test-Path -LiteralPath $c)) { Copy-Item -Recurse -LiteralPath (Join-Path $env:BALIK 'meranie') -Destination $c; 'Meranie je na ploche v priecinku IRIS meranie.' }"

"%SYS%\fltmc.exe" >nul 2>&1
if not errorlevel 1 goto spravca
if defined TICHO echo CHYBA: spustite ako spravca.& exit /b 5
rem po potvrdeni spravcu sietovy disk ani disk zo vzdialenej spravy nevidno: balik musi lezat na tomto pocitaci
if "%BALIK:~0,2%"=="\\" set "CHYBA=Skopirujte cely priecinok na disk tohto pocitaca (napr. na Plochu) a spustite ho odtial." & goto chyba
"%SYS%\net.exe" use %~d0 >nul 2>&1
if not errorlevel 1 set "CHYBA=Skopirujte cely priecinok na disk tohto pocitaca (napr. na Plochu) a spustite ho odtial." & goto chyba
echo Potvrdte okno Windows tlacidlom Ano...
"%SYS%\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "Start-Process -FilePath $env:JA -ArgumentList '/plocha-hotova' -Verb RunAs"
exit /b

:spravca
echo.
echo  IRIS - instalacia na pocitac vypoctovej siete
echo  ===========================================
echo.
if not exist "%BALIK%iris-agent.exe" set "CHYBA=Chyba subor iris-agent.exe. Skopirujte cely priecinok." & goto chyba
if not exist "%BALIK%iris-agent.sha256" set "CHYBA=Chyba subor iris-agent.sha256. Skopirujte cely priecinok." & goto chyba

rem --- program sa kontroluje az v priecinku, kam pise len spravca, a odtial sa aj spusti
set "PRIPRAVA=%ProgramFiles%\IRIS Lab instalacia"
call :uprac
if exist "%PRIPRAVA%" set "CHYBA=Ina instalacia IRIS prave bezi. Pockajte, kym skonci." & goto chyba
md "%PRIPRAVA%" >nul 2>&1
copy /b /y "%BALIK%iris-agent.exe" "%PRIPRAVA%\iris-agent.exe" >nul
if errorlevel 1 set "CHYBA=Program sa nedal skopirovat (plny disk alebo antivirus)." & goto chyba
set "SUM="
for /f "usebackq tokens=1" %%s in ("%BALIK%iris-agent.sha256") do if not defined SUM set "SUM=%%s"
if not defined SUM set "CHYBA=Subor iris-agent.sha256 je prazdny. Skopirujte cely priecinok." & goto chyba
"%SYS%\certutil.exe" -hashfile "%PRIPRAVA%\iris-agent.exe" SHA256 | "%SYS%\findstr.exe" /i /x /c:"%SUM%" >nul
if errorlevel 1 set "CHYBA=Subor iris-agent.exe je poskodeny alebo iny. Skopirujte cely priecinok znova." & goto chyba

set "OTAZKY=no"
if defined TICHO set "OTAZKY=yes"
"%PRIPRAVA%\iris-agent.exe" install --package "%BALIK%." --quiet %OTAZKY%
set "KOD=%ERRORLEVEL%"
call :uprac
if not "%KOD%"=="0" goto koniec_chyba
if defined TICHO exit /b 0
color 2F
echo.
pause
exit /b 0

:chyba
echo.
echo CHYBA: %CHYBA%
call :uprac
:koniec_chyba
if defined TICHO exit /b 1
color 4F
echo.
pause
exit /b 1

rem --- priecinok instalacie prec; program v nom este chvilu moze drzat antivirus, preto do desat pokusov
:uprac
if not defined PRIPRAVA exit /b 0
for /l %%i in (1,1,10) do if exist "%PRIPRAVA%" (
  rd /s /q "%PRIPRAVA%" >nul 2>&1
  if exist "%PRIPRAVA%" "%SYS%\ping.exe" -n 2 127.0.0.1 >nul
)
exit /b 0
