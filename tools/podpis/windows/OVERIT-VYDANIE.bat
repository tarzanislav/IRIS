@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
rem Checks files downloaded from a release: both signatures and the sum of every file. Drag their folder onto this file.
title IRIS - overenie vydania
set "KOD=1"
if not exist "%~dp0iris-podpis.exe" goto nieje
if "%~1"=="" goto bez
"%~dp0iris-podpis.exe" overit "%~1" --len-stiahnute
set "KOD=%ERRORLEVEL%"
echo.
if not "%KOD%"=="0" goto chyba
echo  HOTOVO – podpis platí a stiahnuté súbory sú v poriadku.
goto koniec

:bez
echo.
echo  Chyť myšou priečinok so stiahnutými súbormi a pusti ho na tento súbor.
goto koniec

:nieje
echo.
echo  CHYBA: vedľa tohto súboru chýba program iris-podpis.exe.
goto koniec

:chyba
echo  CHYBA – tieto súbory nepoužívaj. Prečítaj si text vyššie a napíš to vláknu IRIS.

:koniec
echo.
pause
exit /b %KOD%
