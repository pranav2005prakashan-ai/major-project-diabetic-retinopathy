@echo off
echo ============================================
echo  DR Detection Project - Run Script
echo ============================================
set PYTHON=C:\Users\prana\Miniconda3\envs\dr_project\python.exe
set STREAMLIT=C:\Users\prana\Miniconda3\envs\dr_project\Scripts\streamlit.exe

if "%1"=="train" (
    echo Starting Training...
    %PYTHON% src/train.py --model efficientnet --phase1_epochs 20 --phase2_epochs 15
) else if "%1"=="app" (
    echo Launching Web App...
    %STREAMLIT% run app/app.py
) else if "%1"=="evaluate" (
    echo Running Evaluation...
    %PYTHON% src/evaluate.py
) else (
    echo Usage:
    echo   run.bat train     - Train the DR model
    echo   run.bat app       - Launch Streamlit web app
    echo   run.bat evaluate  - Run evaluation
)
