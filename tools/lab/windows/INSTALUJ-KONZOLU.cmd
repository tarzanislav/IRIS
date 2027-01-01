@echo off
setlocal EnableExtensions DisableDelayedExpansion
title IRIS - instalacia konzoly
rem IRIS 0.7.0: polozi konzolu na miesto starej (nastavenia ostanu) a vypyta si novy kluc konzoly zo servera
set "BALIK=%~dp0"
set "SYS=%SystemRoot%\System32"
cd /d "%SYS%"
echo.
echo  IRIS - instalacia konzoly
echo  ===========================================
echo.
if not exist "%BALIK%iris-console.exe" set "CHYBA=Chyba subor iris-console.exe. Skopirujte cely priecinok." & goto chyba
if not exist "%BALIK%iris-console.sha256" set "CHYBA=Chyba subor iris-console.sha256. Skopirujte cely priecinok." & goto chyba
set "SUM="
for /f "usebackq tokens=1" %%s in ("%BALIK%iris-console.sha256") do if not defined SUM set "SUM=%%s"
if not defined SUM set "CHYBA=Subor iris-console.sha256 je prazdny. Skopirujte cely priecinok." & goto chyba
"%SYS%\certutil.exe" -hashfile "%BALIK%iris-console.exe" SHA256 | "%SYS%\findstr.exe" /i /x /c:"%SUM%" >nul
if errorlevel 1 set "CHYBA=Subor iris-console.exe je poskodeny alebo iny. Skopirujte cely priecinok znova." & goto chyba
echo Vyberte kluc konzoly v okne, ktore sa otvorilo...
start "" /wait "%BALIK%iris-console.exe" --install %*
if errorlevel 1 exit /b 1
echo HOTOVO.
exit /b 0

:chyba
color 4F
echo CHYBA: %CHYBA%
echo.
pause
exit /b 1
