@echo off
rem Compares the drawing of learning lines in C# and in Rust on this computer. Nothing is installed, nothing leaves the
rem computer; the result is a new text file beside this one.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set n=1
:next
if exist "vysledok-%n%.txt" (
  set /a n+=1
  goto next
)
set out=vysledok-%n%.txt
set fonts=%SystemRoot%\Fonts
set all=%NUMBER_OF_PROCESSORS%
echo Meranie kreslenia riadkov, C# a Rust. Potrvá asi 2 minúty.
echo Kým beží, nechajte počítač na pokoji.
echo.
> "%out%" echo Kreslenie riadkov na učenie OCR, cas na 1 riadok (menej = lepsie)
call :measure "C#,   1 vlakno" "" draw-cs.exe 1
call :measure "Rust, 1 vlakno" "" draw-rust.exe 1
call :measure "C#,   1 vlakno, ako stare PC bez AVX2" old draw-cs.exe 1
call :measure "Rust, 1 vlakno, ako stare PC bez AVX2" old draw-rust.exe 1
call :measure "C#,   vsetky vlakna" "" draw-cs.exe %all%
call :measure "Rust, vsetky vlakna" "" draw-rust.exe %all%
.\draw-cs.exe dump --fonts "%fonts%" --lines 2000 > "%TEMP%\iris-draw-cs.txt"
.\draw-rust.exe dump --fonts "%fonts%" --lines 2000 > "%TEMP%\iris-draw-rust.txt"
fc /b "%TEMP%\iris-draw-cs.txt" "%TEMP%\iris-draw-rust.txt" >nul
if errorlevel 1 (
  >> "%out%" echo Porovnanie 2000 riadkov: ROZDIEL
  copy /y "%TEMP%\iris-draw-cs.txt" "riadky-%n%-cs.txt" >nul
  copy /y "%TEMP%\iris-draw-rust.txt" "riadky-%n%-rust.txt" >nul
) else (
  >> "%out%" echo Porovnanie 2000 riadkov: rovnake na bit
)
del "%TEMP%\iris-draw-cs.txt" "%TEMP%\iris-draw-rust.txt" 2>nul
echo.
type "%out%"
echo.
echo Hotovo. Výsledok je v súbore %out%.
pause
exit /b

:measure
echo %~1 ...
>> "%out%" echo %~1
setlocal
if "%~2"=="old" (
  set DOTNET_EnableAVX2=0
  set IRIS_CORE_KERNELS=b
)
>> "%out%" .\%3 time --fonts "%fonts%" --lines 1000 --threads %4
endlocal
exit /b
