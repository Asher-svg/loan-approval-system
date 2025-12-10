# Quick Start Guide

Get up and running with the Loan Approval System in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Download Dataset

1. Download the loan prediction dataset from [Kaggle](https://www.kaggle.com/datasets/altavish/loan-eligibility-prediction-dataset)
2. Place the CSV file in the `data/` folder as `loan_data.csv`

## Step 3: Run the Complete Pipeline

Run the entire pipeline (preprocessing, training, explainability, fairness):

```bash
python run_pipeline.py --data data/loan_data.csv
```

This will:
- ✅ Preprocess the data
- ✅ Train 4 ML models (Logistic Regression, Random Forest, Gradient Boosting, XGBoost)
- ✅ Generate SHAP explanations
- ✅ Perform fairness analysis

**Expected time:** 5-10 minutes depending on your system

## Step 4: Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Alternative: Run Steps Individually

### Preprocess Only
```bash
python -m src.preprocess
```

### Train Models Only
```bash
python -m src.train
```

### Generate SHAP Explanations
```bash
python -m src.explainability
```

### Run Fairness Analysis
```bash
python -m src.fairness
```

## View Results

After running the pipeline, check:

- **Model Metrics:** `models/model_metrics.csv`
- **Model Comparison:** `models/model_comparison.png`
- **SHAP Plots:** `models/shap_plots/`
- **Fairness Report:** `models/fairness_report.txt`
- **Fairness Visualization:** `models/fairness_analysis.png`

## Troubleshooting

### Dataset Not Found
- Ensure `data/loan_data.csv` exists
- Check the file path in your command

### Import Errors
- Make sure you're in the project root directory
- Verify all dependencies are installed: `pip install -r requirements.txt`

### Model Files Missing
- Run the training script first: `python -m src.train`
- Or run the full pipeline: `python run_pipeline.py`

### SHAP Errors
- Some models may take time to explain
- Try reducing sample size in `explainability.py`

## Next Steps

1. Explore the Jupyter notebook: `notebooks/exploration.ipynb`
2. Customize models in `src/train.py`
3. Modify preprocessing in `src/preprocess.py`
4. Adjust dashboard in `dashboard/app.py`

Happy Learning! 🚀

