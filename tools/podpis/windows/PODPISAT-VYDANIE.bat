@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
rem Signs iris-network-manifest.json, which lies beside this file.
rem The program and this file lie together in the folder KLUCE-IRIS. Options of a trial go through: --skuska --usb FOLDER
title IRIS - podpis vydania
set "KOD=1"
if not exist "%~dp0iris-podpis.exe" goto nieje
set "PAR="
set "ODPOVED="
rem a trial names its pair itself
if not "%~1"=="" goto podpis
echo.
echo  Ktorým párom podpísať?
echo    Enter = hlavný pár (bežné vydanie)
echo    Z     = záložný pár z USB kľúča
set /p "ODPOVED=Tvoja voľba: "
if not defined ODPOVED goto podpis
rem a quotation mark would break the comparing
set "ODPOVED=%ODPOVED:"=%"
if not defined ODPOVED goto volba
if /i "%ODPOVED:~0,1%"=="Z" set "PAR=--zalozny"
if not defined PAR goto volba
:podpis
"%~dp0iris-podpis.exe" podpisat "%~dp0." %PAR% %*
set "KOD=%ERRORLEVEL%"
echo.
if not "%KOD%"=="0" goto chyba
echo  HOTOVO – vydanie je podpísané.
goto koniec

:nieje
echo.
echo  CHYBA: vedľa tohto súboru chýba program iris-podpis.exe.
echo  Skopíruj všetky súbory z balíka do priečinka KLUCE-IRIS a spusti ho odtiaľ.
goto koniec

:chyba
echo  CHYBA – vydanie nie je podpísané. Prečítaj si text vyššie.
goto koniec

:volba
echo.
echo  CHYBA – stlač len Enter, alebo napíš Z. Nič som nepodpísal.

:koniec
echo.
pause
exit /b %KOD%
