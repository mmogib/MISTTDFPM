@echo off
REM Run Experiment 1 tiers sequentially (mid -> large -> post-processing)
REM Small tier already complete (2,700 rows in CSV).
REM
REM Usage: cd jcode && run_experiment1.bat

echo ============================================
echo Experiment 1 -- Mid tier (dims 20k, 30k, 50k)
echo Started: %date% %time%
echo ============================================
julia --project=. scripts/50_experiment1.jl mid
if %errorlevel% neq 0 (
    echo ERROR: Mid tier failed with exit code %errorlevel%
    pause
    exit /b %errorlevel%
)
echo Mid tier finished: %date% %time%

echo.
echo ============================================
echo Experiment 1 -- Large tier (dims 80k, 100k, 120k)
echo Started: %date% %time%
echo ============================================
julia --project=. scripts/50_experiment1.jl large
if %errorlevel% neq 0 (
    echo ERROR: Large tier failed with exit code %errorlevel%
    pause
    exit /b %errorlevel%
)
echo Large tier finished: %date% %time%

echo.
echo ============================================
echo Experiment 1 -- Post-processing
echo Started: %date% %time%
echo ============================================
julia --project=. scripts/50_experiment1.jl latex summary profiles plots
echo Post-processing finished: %date% %time%

echo.
echo ============================================
echo All done: %date% %time%
echo ============================================
pause
