@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
rem Makes the two pairs of signing keys of the IRIS releases; never writes over existing ones.
rem The program and this file lie together in the folder KLUCE-IRIS. Options of a trial go through: --skuska --usb FOLDER
title IRIS - nové podpisové kľúče
set "KOD=1"
if not exist "%~dp0iris-podpis.exe" goto nieje
"%~dp0iris-podpis.exe" vytvorit "%~dp0." %*
set "KOD=%ERRORLEVEL%"
echo.
if not "%KOD%"=="0" goto chyba
echo  HOTOVO – kľúče sú vytvorené a vyskúšané.
goto koniec

:nieje
echo.
echo  CHYBA: vedľa tohto súboru chýba program iris-podpis.exe.
echo  Skopíruj všetky súbory z balíka do priečinka KLUCE-IRIS a spusti ho odtiaľ.
goto koniec

:chyba
echo  CHYBA – kľúče nevznikli. Prečítaj si text vyššie.

:koniec
echo.
pause
exit /b %KOD%
