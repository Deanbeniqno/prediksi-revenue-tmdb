@echo off
echo ========================================
echo Film Revenue Predictor - Run All Scripts
echo ========================================
echo.

echo Step 1/4: Feature Engineering...
python 1_feature_engineering.py
if errorlevel 1 (
    echo ERROR in Step 1!
    pause
    exit /b 1
)
echo.

echo Step 2/4: Training Model...
python 2_train_xgboost.py
if errorlevel 1 (
    echo ERROR in Step 2!
    pause
    exit /b 1
)
echo.

echo Step 3/4: Running Experiments...
python 3_run_experiments.py
if errorlevel 1 (
    echo ERROR in Step 3!
    pause
    exit /b 1
)
echo.

echo Step 4/4: Generating Visualizations...
python 4_generate_visualizations.py
if errorlevel 1 (
    echo ERROR in Step 4!
    pause
    exit /b 1
)
echo.

echo ========================================
echo All scripts completed successfully!
echo ========================================
echo.
echo To launch Streamlit app, run:
echo   streamlit run 5_streamlit_app.py
echo.
pause
