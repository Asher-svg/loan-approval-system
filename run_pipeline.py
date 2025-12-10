#!/usr/bin/env python3
"""
Complete Pipeline Runner
Runs the entire ML pipeline: preprocessing, training, explainability, and fairness analysis
"""

import os
import sys
import argparse

# Add src to path
sys.path.append('src')

from preprocess import LoanDataPreprocessor
from train import LoanModelTrainer
from explainability import SHAPExplainer
from fairness import FairnessAnalyzer
import pandas as pd
import joblib


def run_preprocessing(data_path, save_path='models'):
    """Run data preprocessing"""
    print("\n" + "="*60)
    print("STEP 1: DATA PREPROCESSING")
    print("="*60)
    
    preprocessor = LoanDataPreprocessor(data_path=data_path)
    X_train, X_test, y_train, y_test, features = preprocessor.preprocess(
        save_path=save_path
    )
    
    # Save preprocessor for later use
    joblib.dump(preprocessor, f'{save_path}/preprocessor.joblib')
    
    return preprocessor, X_train, X_test, y_train, y_test


def run_training(X_train, y_train, X_test, y_test, save_path='models'):
    """Run model training"""
    print("\n" + "="*60)
    print("STEP 2: MODEL TRAINING")
    print("="*60)
    
    trainer = LoanModelTrainer()
    trainer.train_models(X_train.values, y_train.values, X_test.values, y_test.values)
    trainer.save_models(save_path)
    
    return trainer


def run_explainability(model, X_train, feature_names, save_dir='models/shap_plots'):
    """Run SHAP explainability"""
    print("\n" + "="*60)
    print("STEP 3: SHAP EXPLAINABILITY")
    print("="*60)
    
    explainer = SHAPExplainer(model, X_train.values, feature_names)
    
    # Use sample of test data
    X_test = pd.read_csv('models/X_test.csv')
    X_sample = X_test.sample(min(100, len(X_test))).values
    
    explainer.generate_all_plots(X_sample, save_dir=save_dir)
    
    return explainer


def run_fairness_analysis(model, preprocessor, original_data_path, save_path='models'):
    """Run fairness analysis"""
    print("\n" + "="*60)
    print("STEP 4: FAIRNESS ANALYSIS")
    print("="*60)
    
    # Load original data
    original_data = pd.read_csv(original_data_path)
    
    # Load test data
    X_test = pd.read_csv('models/X_test.csv').values
    y_test = pd.read_csv('models/y_test.csv').values.ravel()
    
    # Initialize analyzer
    analyzer = FairnessAnalyzer(model, preprocessor, original_data)
    
    # Analyze fairness
    results = analyzer.analyze_fairness(X_test, y_test)
    print("\nFairness Results:")
    print(results)
    
    # Generate plots and report
    analyzer.plot_fairness_metrics(save_path=f'{save_path}/fairness_analysis.png')
    analyzer.generate_fairness_report(save_path=f'{save_path}/fairness_report.txt')
    
    return analyzer


def main():
    """Main pipeline function"""
    parser = argparse.ArgumentParser(description='Run complete ML pipeline')
    parser.add_argument('--data', type=str, default='data/loan_data.csv',
                       help='Path to loan dataset CSV file')
    parser.add_argument('--skip-preprocess', action='store_true',
                       help='Skip preprocessing if already done')
    parser.add_argument('--skip-train', action='store_true',
                       help='Skip training if already done')
    parser.add_argument('--skip-shap', action='store_true',
                       help='Skip SHAP explainability')
    parser.add_argument('--skip-fairness', action='store_true',
                       help='Skip fairness analysis')
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data):
        print(f"ERROR: Dataset not found at {args.data}")
        print("Please download the loan dataset and place it in the data/ folder")
        print("You can download it from: https://www.kaggle.com/datasets/altavish/loan-eligibility-prediction-dataset")
        return
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Step 1: Preprocessing
    if not args.skip_preprocess:
        preprocessor, X_train, X_test, y_train, y_test = run_preprocessing(args.data)
    else:
        print("Skipping preprocessing...")
        X_train = pd.read_csv('models/X_train.csv')
        X_test = pd.read_csv('models/X_test.csv')
        y_train = pd.read_csv('models/y_train.csv')
        y_test = pd.read_csv('models/y_test.csv')
        preprocessor = joblib.load('models/preprocessor.joblib')
    
    # Step 2: Training
    if not args.skip_train:
        trainer = run_training(X_train, y_train, X_test, y_test)
        model = trainer.best_model
    else:
        print("Skipping training...")
        model = joblib.load('models/best_model.joblib')
    
    # Step 3: SHAP Explainability
    if not args.skip_shap:
        feature_names = joblib.load('models/feature_columns.joblib')
        run_explainability(model, X_train, feature_names)
    else:
        print("Skipping SHAP explainability...")
    
    # Step 4: Fairness Analysis
    if not args.skip_fairness:
        run_fairness_analysis(model, preprocessor, args.data)
    else:
        print("Skipping fairness analysis...")
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review model metrics in models/model_metrics.csv")
    print("2. Check SHAP plots in models/shap_plots/")
    print("3. Review fairness report in models/fairness_report.txt")
    print("4. Launch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()

