@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
rem Brings the main pair from its backup to this computer; never writes over a valid one.
rem The program and this file lie together in the folder KLUCE-IRIS. Options of a trial go through: --skuska --usb FOLDER
title IRIS - obnova hlavného páru
set "KOD=1"
if not exist "%~dp0iris-podpis.exe" goto nieje
"%~dp0iris-podpis.exe" obnova "%~dp0." %*
set "KOD=%ERRORLEVEL%"
echo.
if not "%KOD%"=="0" goto chyba
echo  HOTOVO – hlavný pár v počítači je v poriadku.
goto koniec

:nieje
echo.
echo  CHYBA: vedľa tohto súboru chýba program iris-podpis.exe.
echo  Skopíruj všetky súbory z balíka do priečinka KLUCE-IRIS a spusti ho odtiaľ.
goto koniec

:chyba
echo  CHYBA – nič som neobnovil. Prečítaj si text vyššie.

:koniec
echo.
pause
exit /b %KOD%
