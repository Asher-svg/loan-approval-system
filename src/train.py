"""
Model Training Module
Trains and compares multiple ML models for loan approval prediction
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Import model utilities
try:
    from .model_utils import evaluate_model, print_metrics, compare_models, plot_model_comparison
except ImportError:
    from model_utils import evaluate_model, print_metrics, compare_models, plot_model_comparison


class LoanModelTrainer:
    """Train and compare multiple ML models for loan approval"""
    
    def __init__(self):
        self.models = {}
        self.metrics = []
        self.best_model = None
        self.best_model_name = None
        
    def initialize_models(self):
        """Initialize all models to be trained"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42,
                learning_rate=0.1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            )
        }
        print(f"Initialized {len(self.models)} models")
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """
        Train all models and evaluate them
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        self.initialize_models()
        
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)
                
                # Evaluate model
                metrics = evaluate_model(y_test, y_pred, y_pred_proba, model_name)
                self.metrics.append(metrics)
                print_metrics(metrics)
                
                # Store trained model
                self.models[model_name] = model
                
            except Exception as e:
                print(f"Error training {model_name}: {e}")
                continue
        
        # Find best model based on F1-Score
        if self.metrics:
            metrics_df = compare_models(self.metrics)
            best_idx = metrics_df['F1-Score'].idxmax()
            self.best_model_name = best_idx
            self.best_model = self.models[best_idx]
            
            print(f"\n{'='*60}")
            print(f"BEST MODEL: {self.best_model_name}")
            print(f"{'='*60}")
            # Convert Series to dict and ensure 'Model' key exists
            best_metrics = metrics_df.loc[best_idx].to_dict()
            best_metrics['Model'] = best_idx
            print_metrics(best_metrics)
    
    def save_models(self, save_path='models'):
        """
        Save all trained models
        
        Args:
            save_path: Directory to save models
        """
        os.makedirs(save_path, exist_ok=True)
        
        # Save all models
        for model_name, model in self.models.items():
            # Clean model name for filename
            filename = model_name.lower().replace(' ', '_')
            filepath = f'{save_path}/{filename}_model.joblib'
            joblib.dump(model, filepath)
            print(f"Saved {model_name} to {filepath}")
        
        # Save best model separately
        if self.best_model:
            joblib.dump(self.best_model, f'{save_path}/best_model.joblib')
            joblib.dump(self.best_model_name, f'{save_path}/best_model_name.joblib')
            print(f"\nBest model ({self.best_model_name}) saved to {save_path}/best_model.joblib")
        
        # Save metrics
        if self.metrics:
            metrics_df = compare_models(self.metrics)
            metrics_df.to_csv(f'{save_path}/model_metrics.csv')
            print(f"Model metrics saved to {save_path}/model_metrics.csv")
    
    def load_best_model(self, load_path='models'):
        """
        Load the best model
        
        Args:
            load_path: Directory to load model from
        """
        self.best_model = joblib.load(f'{load_path}/best_model.joblib')
        self.best_model_name = joblib.load(f'{load_path}/best_model_name.joblib')
        print(f"Loaded best model: {self.best_model_name}")
        return self.best_model
    
    def predict(self, X, use_best=True):
        """
        Make predictions using trained model
        
        Args:
            X: Features to predict
            use_best: Whether to use best model or all models
            
        Returns:
            Predictions and probabilities
        """
        if use_best and self.best_model:
            y_pred = self.best_model.predict(X)
            y_pred_proba = self.best_model.predict_proba(X)
            return y_pred, y_pred_proba
        else:
            predictions = {}
            for model_name, model in self.models.items():
                predictions[model_name] = {
                    'pred': model.predict(X),
                    'proba': model.predict_proba(X)
                }
            return predictions


def main():
    """Main training pipeline"""
    try:
        from .preprocess import LoanDataPreprocessor
    except ImportError:
        from preprocess import LoanDataPreprocessor
    
    # Initialize preprocessor
    preprocessor = LoanDataPreprocessor()
    
    # Check if processed data exists
    if os.path.exists('models/X_train.csv'):
        print("Loading preprocessed data...")
        X_train = pd.read_csv('models/X_train.csv')
        X_test = pd.read_csv('models/X_test.csv')
        y_train = pd.read_csv('models/y_train.csv').values.ravel()
        y_test = pd.read_csv('models/y_test.csv').values.ravel()
        
        # Load preprocessor artifacts
        preprocessor.load_preprocessor('models')
    else:
        # Preprocess data
        print("Preprocessing data...")
        data_path = 'data/loan_data.csv'  # Update with your dataset path
        if not os.path.exists(data_path):
            print(f"ERROR: Dataset not found at {data_path}")
            print("Please download the loan dataset and place it in the data/ folder")
            return
        
        X_train, X_test, y_train, y_test, features = preprocessor.preprocess(
            data_path=data_path,
            save_path='models'
        )
        X_train = X_train.values
        X_test = X_test.values
    
    # Train models
    trainer = LoanModelTrainer()
    trainer.train_models(X_train, y_train, X_test, y_test)
    
    # Save models
    trainer.save_models('models')
    
    # Create comparison plot
    plot_model_comparison(trainer.metrics, save_path='models/model_comparison.png')
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

