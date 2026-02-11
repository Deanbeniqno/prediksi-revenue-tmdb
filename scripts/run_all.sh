#!/bin/bash

echo "========================================"
echo "Film Revenue Predictor - Run All Scripts"
echo "========================================"
echo ""

echo "Step 1/4: Feature Engineering..."
python3 1_feature_engineering.py
if [ $? -ne 0 ]; then
    echo "ERROR in Step 1!"
    exit 1
fi
echo ""

echo "Step 2/4: Training Model..."
python3 2_train_xgboost.py
if [ $? -ne 0 ]; then
    echo "ERROR in Step 2!"
    exit 1
fi
echo ""

echo "Step 3/4: Running Experiments..."
python3 3_run_experiments.py
if [ $? -ne 0 ]; then
    echo "ERROR in Step 3!"
    exit 1
fi
echo ""

echo "Step 4/4: Generating Visualizations..."
python3 4_generate_visualizations.py
if [ $? -ne 0 ]; then
    echo "ERROR in Step 4!"
    exit 1
fi
echo ""

echo "========================================"
echo "All scripts completed successfully!"
echo "========================================"
echo ""
echo "To launch Streamlit app, run:"
echo "  streamlit run 5_streamlit_app.py"
echo ""
