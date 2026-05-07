@echo off
echo ===========================================
echo    DEEP PLANT DISEASE DETECTION RUNNER     
echo ===========================================

:: 1) Baseline
echo.
echo --- [1/4] Running Baseline ---
python scripts\train.py --config configs\baseline.yaml
if %errorlevel% neq 0 exit /b %errorlevel%
python scripts\evaluate.py --config configs\baseline.yaml --checkpoint checkpoints\baseline_resnet18\best_checkpoint.pth --dataset all
if %errorlevel% neq 0 exit /b %errorlevel%

:: 2) Segmentation + severity
echo.
echo --- [2/4] Running Segmentation + Severity ---
python scripts\train.py --config configs\segmentation.yaml
if %errorlevel% neq 0 exit /b %errorlevel%
python scripts\evaluate.py --config configs\segmentation.yaml --checkpoint checkpoints\segmentation_resnet18\best_checkpoint.pth --dataset all
if %errorlevel% neq 0 exit /b %errorlevel%

:: 3) Domain adaptation (DANN)
echo.
echo --- [3/4] Running Domain Adaptation (DANN) ---
python scripts\train.py --config configs\domain_adaptation.yaml
if %errorlevel% neq 0 exit /b %errorlevel%
python scripts\evaluate.py --config configs\domain_adaptation.yaml --checkpoint checkpoints\dann_resnet18\best_checkpoint.pth --dataset all
if %errorlevel% neq 0 exit /b %errorlevel%

:: 4) Lightweight hybrid
echo.
echo --- [4/4] Running Lightweight Hybrid ---
python scripts\train.py --config configs\hybrid.yaml
if %errorlevel% neq 0 exit /b %errorlevel%
python scripts\evaluate.py --config configs\hybrid.yaml --checkpoint checkpoints\hybrid_full\best_checkpoint.pth --dataset all
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ✅ All experiments completed! Check results\last_run_summary.txt and outputs.
pause
