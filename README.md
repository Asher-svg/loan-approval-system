# Explainable Loan Approval System Using SHAP-Based Credit Risk Interpretation

A comprehensive machine learning project that predicts loan approval decisions and provides explainable AI insights using SHAP (SHapley Additive exPlanations) values. The system includes fairness analysis, model comparison, and an interactive Streamlit dashboard.

## 📋 Project Overview

This project implements a complete ML pipeline for loan approval prediction with:
- **Data Preprocessing**: Handles missing values, encoding, and normalization
- **Model Training**: Compares Logistic Regression, Random Forest, Gradient Boosting, and XGBoost
- **SHAP Explainability**: Global and local feature importance explanations
- **Fairness Analysis**: Bias detection across demographic groups
- **Interactive Dashboard**: Streamlit-based web interface for predictions and explanations

## 🗂️ Project Structure

```
project/
│── data/                    # Raw dataset directory
│   └── loan_data.csv        # Loan dataset (download from Kaggle)
│── notebooks/               # Jupyter notebooks for exploration
│── src/                     # Source code modules
│   ├── preprocess.py        # Data preprocessing pipeline
│   ├── train.py             # Model training and comparison
│   ├── model_utils.py       # Model evaluation utilities
│   ├── explainability.py    # SHAP explainability module
│   └── fairness.py          # Fairness and bias analysis
│── dashboard/               # Streamlit dashboard
│   └── app.py              # Main dashboard application
│── models/                  # Saved models and artifacts (generated)
│── requirements.txt        # Python dependencies
│── README.md               # This file
```

## 🚀 Getting Started

**👉 For a quick start, see [QUICKSTART.md](QUICKSTART.md)**

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**:
   - Download the Loan Prediction dataset from [Kaggle](https://www.kaggle.com/datasets/altavish/loan-eligibility-prediction-dataset)
   - Place the CSV file in the `data/` folder as `loan_data.csv`
   - Alternatively, use any loan dataset with similar features:
     - ApplicantIncome, CoapplicantIncome
     - LoanAmount, Loan_Amount_Term
     - Credit_History
     - Gender, Married, Dependents, Education, Self_Employed
     - Property_Area
     - Loan_Status (target variable)

### Quick Run

Run the complete pipeline:
```bash
python run_pipeline.py --data data/loan_data.csv
```

Launch the dashboard:
```bash
streamlit run dashboard/app.py
```

### Usage

#### 1. Data Preprocessing

Preprocess the raw dataset:

```python
from src.preprocess import LoanDataPreprocessor

preprocessor = LoanDataPreprocessor(data_path='data/loan_data.csv')
X_train, X_test, y_train, y_test, features = preprocessor.preprocess(
    save_path='models'
)
```

Or run directly:
```bash
python -m src.preprocess
```

#### 2. Model Training

Train and compare multiple models:

```python
from src.train import LoanModelTrainer
import pandas as pd

# Load preprocessed data
X_train = pd.read_csv('models/X_train.csv').values
X_test = pd.read_csv('models/X_test.csv').values
y_train = pd.read_csv('models/y_train.csv').values.ravel()
y_test = pd.read_csv('models/y_test.csv').values.ravel()

# Train models
trainer = LoanModelTrainer()
trainer.train_models(X_train, y_train, X_test, y_test)
trainer.save_models('models')
```

Or run directly:
```bash
python -m src.train
```

#### 3. SHAP Explainability

Generate SHAP explanations:

```python
from src.explainability import SHAPExplainer
import joblib
import pandas as pd

# Load model and data
model = joblib.load('models/best_model.joblib')
X_train = pd.read_csv('models/X_train.csv').values
feature_names = joblib.load('models/feature_columns.joblib')

# Create explainer
explainer = SHAPExplainer(model, X_train, feature_names)

# Generate plots
X_test = pd.read_csv('models/X_test.csv')
explainer.generate_all_plots(X_test.values[:100], save_dir='models/shap_plots')
```

Or run directly:
```bash
python -m src.explainability
```

#### 4. Fairness Analysis

Analyze model fairness:

```python
from src.fairness import FairnessAnalyzer
import pandas as pd
import joblib

# Load model and data
model = joblib.load('models/best_model.joblib')
original_data = pd.read_csv('data/loan_data.csv')
X_test = pd.read_csv('models/X_test.csv').values
y_test = pd.read_csv('models/y_test.csv').values.ravel()

# Analyze fairness
analyzer = FairnessAnalyzer(model, None, original_data)
results = analyzer.analyze_fairness(X_test, y_test)
analyzer.plot_fairness_metrics(save_path='models/fairness_analysis.png')
analyzer.generate_fairness_report()
```

Or run directly:
```bash
python -m src.fairness
```

#### 5. Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📊 Features

### Model Comparison
- **Logistic Regression**: Baseline linear model
- **Random Forest**: Ensemble tree-based model
- **Gradient Boosting**: Sequential ensemble model
- **XGBoost**: Optimized gradient boosting

All models are evaluated on:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

### SHAP Explainability

1. **Global Feature Importance**: Bar plot showing overall feature importance
2. **SHAP Summary Plot**: Shows feature impact distribution
3. **Force Plot**: Individual prediction explanation
4. **Decision Plot**: Decision path visualization

### Fairness Metrics

- **Disparate Impact (DI)**: Ratio of approval rates between groups
  - DI < 0.8 indicates potential discrimination
- **Demographic Parity Difference (DPD)**: Difference in approval rates
- **Equal Opportunity Difference (EOD)**: Difference in true positive rates

### Dashboard Features

- Interactive loan application form
- Real-time prediction
- SHAP-based explanations
- Feature contribution visualization
- Decision path analysis

## 🔧 Configuration

### Dataset Requirements

Your dataset should include the following columns (or similar):

**Numerical Features:**
- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Loan_Amount_Term

**Categorical Features:**
- Gender (Male/Female)
- Married (Yes/No)
- Dependents (0/1/2/3+)
- Education (Graduate/Not Graduate)
- Self_Employed (Yes/No)
- Property_Area (Urban/Semiurban/Rural)
- Credit_History (1/0)

**Target Variable:**
- Loan_Status (Y/N or 1/0)

### Customization

You can customize the preprocessing and training by modifying:
- `src/preprocess.py`: Adjust preprocessing steps
- `src/train.py`: Add or modify models
- `dashboard/app.py`: Customize the UI

## 📈 Results

After running the training script, you'll find:

- `models/best_model.joblib`: Best performing model
- `models/model_metrics.csv`: Comparison of all models
- `models/model_comparison.png`: Visual comparison
- `models/shap_plots/`: SHAP visualization plots
- `models/fairness_analysis.png`: Fairness metrics visualization
- `models/fairness_report.txt`: Detailed fairness report

## 🛠️ Troubleshooting

### Common Issues

1. **Dataset not found**:
   - Ensure `data/loan_data.csv` exists
   - Check the file path in your code

2. **SHAP errors**:
   - Some models may require different explainers
   - Try reducing the sample size for KernelExplainer

3. **Memory issues**:
   - Reduce dataset size for SHAP calculations
   - Use TreeExplainer for tree-based models (faster)

4. **Streamlit errors**:
   - Ensure all models are trained first
   - Check that model files exist in `models/` directory

## 📚 Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning models
- **xgboost**: Gradient boosting model
- **shap**: Explainability framework
- **matplotlib/seaborn**: Visualization
- **streamlit**: Web dashboard
- **joblib**: Model serialization

## 🤝 Contributing

Feel free to extend this project with:
- Additional models
- More fairness metrics
- Enhanced visualizations
- API endpoints (FastAPI)
- Model deployment options

## 📝 License

This project is for educational purposes. Please ensure compliance with data usage policies when using public datasets.

## 🙏 Acknowledgments

- SHAP library by Scott Lundberg
- Kaggle for the loan prediction dataset
- Streamlit for the dashboard framework

## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Happy Learning! 🚀**

