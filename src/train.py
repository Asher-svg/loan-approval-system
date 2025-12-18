"""
Model Training Module
Trains and compares multiple ML models for loan approval prediction
"""

import pandas as pd  # Import pandas library for data manipulation and analysis
import numpy as np  # Import numpy library for numerical operations
from sklearn.linear_model import LogisticRegression  # Import Logistic Regression classifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # Import Random Forest and Gradient Boosting classifiers
import xgboost as xgb  # Import XGBoost library for gradient boosting
import joblib  # Import joblib for saving and loading models
import os  # Import os module for operating system dependent functionality
import warnings  # Import warnings module to handle warning messages
warnings.filterwarnings('ignore')  # Filter out warnings to keep the output clean

# Import model utilities
try:
    # Attempt to import utility functions from the local .model_utils module
    from .model_utils import evaluate_model, print_metrics, compare_models, plot_model_comparison
except ImportError:
    # If relative import fails (e.g., running as script), import from model_utils directly
    from model_utils import evaluate_model, print_metrics, compare_models, plot_model_comparison


class LoanModelTrainer:
    """Train and compare multiple ML models for loan approval"""
    
    def __init__(self):
        # Initialize the LoanModelTrainer class
        self.models = {}  # Dictionary to store initialized models
        self.metrics = []  # List to store evaluation metrics for each model
        self.best_model = None  # Variable to store the best performing model instance
        self.best_model_name = None  # Variable to store the name of the best performing model
        
    def initialize_models(self):
        """Initialize all models to be trained"""
        # Define the dictionary of models to be trained with their specific hyperparameters
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=42,  # Set random state for reproducibility
                max_iter=1000,  # Set maximum number of iterations for convergence
                class_weight='balanced'  # Handle imbalanced classes by adjusting weights
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,  # Number of trees in the forest
                random_state=42,  # Set random state for reproducibility
                class_weight='balanced',  # Handle imbalanced classes
                n_jobs=-1  # Use all available processors for training
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,  # Number of boosting stages to perform
                random_state=42,  # Set random state for reproducibility
                learning_rate=0.1  # Step size shrinkage used in update to prevents overfitting
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,  # Number of gradient boosted trees
                random_state=42,  # Set random state for reproducibility
                eval_metric='logloss',  # Evaluation metric for validation data
                use_label_encoder=False  # Disable label encoder usage to avoid warnings
            )
        }
        print(f"Initialized {len(self.models)} models")  # Print the number of initialized models
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """
        Train all models and evaluate them
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        print("\n" + "="*60)  # Print a separator line
        print("TRAINING MODELS")  # Print header for training section
        print("="*60)  # Print a separator line
        
        self.initialize_models()  # Call method to initialize the models
        
        # Iterate through each model in the models dictionary
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")  # Print which model is currently being trained
            
            try:
                # Train model
                model.fit(X_train, y_train)  # Fit the model to the training data
                
                # Make predictions
                y_pred = model.predict(X_test)  # Predict class labels for the test set
                y_pred_proba = model.predict_proba(X_test)  # Predict class probabilities for the test set
                
                # Evaluate model
                # Calculate evaluation metrics using the utility function
                metrics = evaluate_model(y_test, y_pred, y_pred_proba, model_name)
                self.metrics.append(metrics)  # Append the metrics to the metrics list
                print_metrics(metrics)  # Print the calculated metrics
                
                # Store trained model
                self.models[model_name] = model  # Update the model in the dictionary with the trained version
                
            except Exception as e:
                # Handle any exceptions during training
                print(f"Error training {model_name}: {e}")  # Print error message
                continue  # Continue to the next model
        
        # Find best model based on F1-Score
        if self.metrics:
            # Create a DataFrame from the metrics list for comparison
            metrics_df = compare_models(self.metrics)
            # Find the index (model name) with the highest F1-Score
            best_idx = metrics_df['F1-Score'].idxmax()
            self.best_model_name = best_idx  # Store the name of the best model
            self.best_model = self.models[best_idx]  # Store the best model instance
            
            print(f"\n{'='*60}")  # Print a separator line
            print(f"BEST MODEL: {self.best_model_name}")  # Print the name of the best model
            print(f"{'='*60}")  # Print a separator line
            # Convert Series to dict and ensure 'Model' key exists
            best_metrics = metrics_df.loc[best_idx].to_dict()  # Get metrics for the best model as a dictionary
            best_metrics['Model'] = best_idx  # Ensure the model name is included in the dictionary
            print_metrics(best_metrics)  # Print the metrics of the best model
    
    def save_models(self, save_path='models'):
        """
        Save all trained models
        
        Args:
            save_path: Directory to save models
        """
        os.makedirs(save_path, exist_ok=True)  # Create the directory if it doesn't exist
        
        # Save all models
        for model_name, model in self.models.items():
            # Clean model name for filename
            filename = model_name.lower().replace(' ', '_')  # Convert name to lowercase and replace spaces with underscores
            filepath = f'{save_path}/{filename}_model.joblib'  # Construct the full file path
            joblib.dump(model, filepath)  # Serialize and save the model to the file
            print(f"Saved {model_name} to {filepath}")  # Print confirmation of saving
        
        # Save best model separately
        if self.best_model:
            # Save the best model instance
            joblib.dump(self.best_model, f'{save_path}/best_model.joblib')
            # Save the name of the best model
            joblib.dump(self.best_model_name, f'{save_path}/best_model_name.joblib')
            print(f"\nBest model ({self.best_model_name}) saved to {save_path}/best_model.joblib")  # Print confirmation
        
        # Save metrics
        if self.metrics:
            metrics_df = compare_models(self.metrics)  # Create a DataFrame of metrics
            metrics_df.to_csv(f'{save_path}/model_metrics.csv')  # Save metrics to a CSV file
            print(f"Model metrics saved to {save_path}/model_metrics.csv")  # Print confirmation
    
    def load_best_model(self, load_path='models'):
        """
        Load the best model
        
        Args:
            load_path: Directory to load model from
        """
        self.best_model = joblib.load(f'{load_path}/best_model.joblib')  # Load the best model from file
        self.best_model_name = joblib.load(f'{load_path}/best_model_name.joblib')  # Load the best model name
        print(f"Loaded best model: {self.best_model_name}")  # Print confirmation
        return self.best_model  # Return the loaded model
    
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
            # If use_best is True and a best model exists
            y_pred = self.best_model.predict(X)  # Generate predictions using the best model
            y_pred_proba = self.best_model.predict_proba(X)  # Generate prediction probabilities
            return y_pred, y_pred_proba  # Return predictions and probabilities
        else:
            predictions = {}  # Initialize dictionary to store predictions from all models
            for model_name, model in self.models.items():
                # Iterate through all available models
                predictions[model_name] = {
                    'pred': model.predict(X),  # Store prediction
                    'proba': model.predict_proba(X)  # Store probability
                }
            return predictions  # Return dictionary of predictions


def main():
    """Main training pipeline"""
    try:
        # Attempt to import LoanDataPreprocessor from local .preprocess module
        from .preprocess import LoanDataPreprocessor
    except ImportError:
        # If relative import fails, import from preprocess directly
        from preprocess import LoanDataPreprocessor
    
    # Initialize preprocessor
    preprocessor = LoanDataPreprocessor()  # Create an instance of the data preprocessor
    
    # Check if processed data exists
    if os.path.exists('models/X_train.csv'):
        print("Loading preprocessed data...")  # Inform user that data is being loaded
        X_train = pd.read_csv('models/X_train.csv')  # Load training features
        X_test = pd.read_csv('models/X_test.csv')  # Load testing features
        y_train = pd.read_csv('models/y_train.csv').values.ravel()  # Load training labels and flatten
        y_test = pd.read_csv('models/y_test.csv').values.ravel()  # Load testing labels and flatten
        
        # Load preprocessor artifacts
        preprocessor.load_preprocessor('models')  # Load saved preprocessor state
    else:
        # Preprocess data
        print("Preprocessing data...")  # Inform user that preprocessing is starting
        data_path = 'data/loan_data.csv'  # Define path to the raw dataset
        if not os.path.exists(data_path):
            # Check if the dataset file exists
            print(f"ERROR: Dataset not found at {data_path}")  # Print error if not found
            print("Please download the loan dataset and place it in the data/ folder")  # Print instructions
            return  # Exit the function
        
        # Run preprocessing pipeline
        X_train, X_test, y_train, y_test, features = preprocessor.preprocess(
            data_path=data_path,
            save_path='models'
        )
        X_train = X_train.values  # Convert training features to numpy array
        X_test = X_test.values  # Convert testing features to numpy array
    
    # Train models
    trainer = LoanModelTrainer()  # Initialize the model trainer
    trainer.train_models(X_train, y_train, X_test, y_test)  # Train and evaluate models
    
    # Save models
    trainer.save_models('models')  # Save the trained models to disk
    
    # Create comparison plot
    plot_model_comparison(trainer.metrics, save_path='models/model_comparison.png')  # Generate and save comparison plot
    
    print("\nTraining complete!")  # Print final completion message


if __name__ == "__main__":
    # Check if the script is being run directly (not imported)
    main()  # Execute the main function
