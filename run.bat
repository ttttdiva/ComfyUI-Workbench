@echo off
setlocal
cd /d "%~dp0"
set "PS_EXE=pwsh.exe"
where "%PS_EXE%" >nul 2>nul
if errorlevel 1 set "PS_EXE=powershell.exe"
REM Forward only the explicit launcher switches.  Do not splice arbitrary
REM command text into a PowerShell -File invocation: metacharacters and an
REM accidental second -Action must never change the orchestrator contract.
set "FORWARDED_ARGS="
:parse_args
if "%~1"=="" goto invoke
if /I "%~1"=="-NoBrowser" goto no_browser
if /I "%~1"=="-NonInteractive" goto non_interactive
if /I "%~1"=="-Verbose" goto verbose
echo Unsupported run.bat option. Allowed: -NoBrowser -NonInteractive -Verbose
endlocal & exit /b 2
:no_browser
set "FORWARDED_ARGS=%FORWARDED_ARGS% -NoBrowser"
shift
goto parse_args
:non_interactive
set "FORWARDED_ARGS=%FORWARDED_ARGS% -NonInteractive"
shift
goto parse_args
:verbose
set "FORWARDED_ARGS=%FORWARDED_ARGS% -Verbose"
shift
goto parse_args
:invoke
REM The PowerShell start action is intentionally bounded.  After services are
REM ready it spawns its own visible ``-Action supervise`` child and exits;
REM only that child owns the Read-Host control loop.  -NonInteractive remains
REM the explicit snapshot/CI path and does not spawn a terminal.
"%PS_EXE%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\generation-studio.ps1" -Action start %FORWARDED_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
:finish
endlocal & exit /b %EXIT_CODE%
