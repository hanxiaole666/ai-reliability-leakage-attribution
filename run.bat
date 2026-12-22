@echo off
set PY=C:\Users\apple\anaconda3\python.exe
cd /d "%~dp0"

echo [1/3] Leakage unit tests
"%PY%" -m pytest tests\test_leakage.py -q
if errorlevel 1 goto :fail

echo [2/3] Data setup (skip if present, auto-download if missing)
"%PY%" download_data.py --out data

echo [3/3] Full matrix with resume (toy fallback if no credentials)
"%PY%" run_experiments.py --suite full --data-mode auto --device cuda --seeds 0 1 2 3 4 5 6 --smoke --n-boot 2000
if errorlevel 1 goto :fail

echo ALL_OK
exit /b 0

:fail
echo PIPELINE_FAILED
exit /b 1
