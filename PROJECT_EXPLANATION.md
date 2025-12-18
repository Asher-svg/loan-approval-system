# Project Explanation: Loan Approval System with Explainable AI

This document provides a comprehensive overview of the Loan Approval System project, explaining its structure, how it works, and the role of each file.

## 1. Project Overview

The **Loan Approval System** is a machine learning application designed to predict whether a loan applicant should be approved or rejected. Unlike a "black box" model, this system focuses on **Explainable AI (XAI)** using SHAP (SHapley Additive exPlanations) to tell users *why* a decision was made.

**Key Features:**
*   **Machine Learning Pipeline**: Automates data cleaning, preprocessing, and model training.
*   **Multiple Models**: Trains and compares Logistic Regression, Random Forest, Gradient Boosting, and XGBoost.
*   **Explainability**: Uses SHAP values to show which features (e.g., Credit History, Income) influenced the decision.
*   **Fairness Analysis**: Checks if the model is biased against specific demographic groups (e.g., Gender, Marital Status).
*   **Interactive Dashboard**: A user-friendly web interface built with Streamlit for real-time predictions.

## 2. System Architecture

The project follows a standard Data Science lifecycle:

1.  **Data Ingestion**: Raw data (`data/loan_data.csv`) is loaded.
2.  **Preprocessing** (`src/preprocess.py`): Missing values are filled, text is converted to numbers (encoding), and data is scaled.
3.  **Training** (`src/train.py`): Multiple models are trained, and the best one is selected based on accuracy.
4.  **Evaluation**: Models are tested, and metrics are saved.
5.  **Deployment** (`dashboard/app.py`): The best model is loaded into a web app for end-users.

## 3. File Descriptions

Here is a breakdown of every file and directory in the project:

### Root Directory
*   **`run_pipeline.py`**: The **master script**. It orchestrates the entire process: preprocessing -> training -> explainability -> fairness analysis. You run this once to build your models.
*   **`requirements.txt`**: Lists all the Python libraries needed (pandas, scikit-learn, streamlit, shap, etc.).
*   **`DEPLOYMENT.md`**: Instructions for deploying the app to the cloud.
*   **`.gitignore`**: Tells Git which files to ignore (like temporary files or large datasets).
*   **`README.md`**: General introduction to the project.

### `src/` (Source Code)
This folder contains the core logic modules:
*   **`preprocess.py`**: Handles data cleaning. It fills missing values (imputation), converts categories like "Male/Female" to numbers (0/1), and scales numerical values.
*   **`train.py`**: Contains the `LoanModelTrainer` class. It trains multiple models, evaluates them using metrics like Accuracy and F1-Score, and saves the best one.
*   **`explainability.py`**: Uses the SHAP library to generate explanations. It calculates how much each feature contributed to a specific prediction.
*   **`fairness.py`**: Analyzes the model for bias. It calculates metrics like **Disparate Impact**, **Demographic Parity Difference**, and **Equal Opportunity Difference** to ensure the model treats different groups (e.g., Gender, Marital Status) fairly.
*   **`model_utils.py`**: Helper functions for saving/loading models and metrics.

### `dashboard/` (Web Application)
*   **`app.py`**: The code for the Streamlit web application.
    *   Loads the saved model and preprocessor.
    *   Creates a sidebar form for users to input loan details.
    *   Displays the prediction (Approved/Rejected).
    *   Shows SHAP plots (bar charts, force plots) to explain the decision.

### `data/`
*   **`loan_data.csv`**: The historical dataset used for training the model.

### `models/` (Generated Artifacts)
This folder is populated *after* you run `run_pipeline.py`. It contains the "brains" of the system:
*   **`best_model.joblib`**: The final, trained machine learning model ready for use.
*   **`preprocessor.joblib`**: The saved logic for transforming new data exactly like the training data.
*   **`feature_columns.joblib`**: A list of the column names used by the model.
*   **`model_metrics.csv`**: A spreadsheet comparing the performance of all trained models.
*   **`shap_plots/`**: Static images of global model explanations.

### `notebooks/`
*   **`exploration.ipynb`**: A Jupyter notebook used for initial data analysis and experimentation before writing the final code.

## 4. How It Works (The Workflow)

### Phase 1: Training (The Developer's Job)
You run `python run_pipeline.py`.
1.  **Preprocessing**: The script reads `loan_data.csv`. It learns that "Male" = 1, "Female" = 0, and that the average income is $5000 (for filling missing values). It saves these rules in `preprocessor.joblib`.
2.  **Training**: It trains a Random Forest, XGBoost, etc. It finds that Random Forest has the highest accuracy (e.g., 85%). It saves this model as `best_model.joblib`.
3.  **Analysis**: It generates SHAP plots to show that "Credit History" is the most important feature globally. It checks fairness and saves a report.

### Phase 2: Inference (The User's Job)
You run `streamlit run dashboard/app.py`.
1.  **Startup**: The app loads `best_model.joblib` and `preprocessor.joblib`.
2.  **Input**: The user enters their data (Income: 5000, Credit History: Good).
3.  **Process**: The app uses `preprocessor.joblib` to transform this input into the format the model expects.
4.  **Predict**: The `best_model.joblib` predicts "Approved".
5.  **Explain**: The app calculates SHAP values for *this specific user*. It might say: "Approved because Credit History is Good (+20% chance) and Income is High (+10% chance)."

## 5. Key Technologies
*   **Streamlit**: Turns Python scripts into shareable web apps in minutes.
*   **Scikit-Learn**: The industry-standard library for machine learning in Python.
*   **SHAP**: A game-theoretic approach to explain the output of any machine learning model.
*   **Joblib**: Used for saving and loading Python objects (like models) efficiently.
