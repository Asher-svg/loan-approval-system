"""
Data Preprocessing Module
Handles data loading, cleaning, encoding, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os


class LoanDataPreprocessor:
    """Preprocess loan dataset for machine learning"""
    
    def __init__(self, data_path=None):
        """
        Initialize preprocessor
        
        Args:
            data_path: Path to the raw dataset CSV file
        """
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputers = {}
        self.feature_columns = None
        self.categorical_columns = None
        self.numerical_columns = None
        
    def load_data(self, data_path=None):
        """
        Load dataset from CSV file
        
        Args:
            data_path: Path to CSV file (if not provided in init)
            
        Returns:
            DataFrame with loaded data
        """
        if data_path:
            self.data_path = data_path
        elif not self.data_path:
            raise ValueError("No data path provided")
            
        print(f"Loading data from {self.data_path}...")
        df = pd.read_csv(self.data_path)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def handle_missing_values(self, df, strategy='most_frequent'):
        """
        Handle missing values in the dataset
        
        Args:
            df: Input DataFrame
            strategy: Imputation strategy ('mean', 'median', 'most_frequent')
            
        Returns:
            DataFrame with imputed values
        """
        print("Handling missing values...")
        df = df.copy()
        
        # Identify numerical and categorical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target variable if present
        if 'Loan_Status' in numerical_cols:
            numerical_cols.remove('Loan_Status')
        if 'Loan_Status' in categorical_cols:
            categorical_cols.remove('Loan_Status')
        
        # Impute numerical columns
        if numerical_cols:
            num_imputer = SimpleImputer(strategy='median')
            df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])
            self.imputers['numerical'] = num_imputer
        
        # Impute categorical columns
        if categorical_cols:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
            self.imputers['categorical'] = cat_imputer
        
        print(f"Missing values handled. Remaining nulls: {df.isnull().sum().sum()}")
        return df
    
    def encode_categorical_features(self, df, target_col='Loan_Status'):
        """
        Encode categorical features using Label Encoding
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            
        Returns:
            DataFrame with encoded categorical features
        """
        print("Encoding categorical features...")
        df = df.copy()
        
        # Identify categorical columns (exclude target)
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)
        
        self.categorical_columns = categorical_cols
        
        # Encode each categorical column
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            print(f"  Encoded {col}: {len(le.classes_)} unique values")
        
        return df
    
    def normalize_numerical_features(self, df, target_col='Loan_Status'):
        """
        Normalize/standardize numerical features
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            
        Returns:
            DataFrame with normalized numerical features
        """
        print("Normalizing numerical features...")
        df = df.copy()
        
        # Identify numerical columns (exclude target)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        
        self.numerical_columns = numerical_cols
        
        # Standardize numerical features
        if numerical_cols:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            print(f"  Normalized {len(numerical_cols)} numerical features")
        
        return df
    
    def encode_target(self, df, target_col='Loan_Status'):
        """
        Encode target variable (binary classification)
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            
        Returns:
            DataFrame with encoded target
        """
        if target_col in df.columns:
            if df[target_col].dtype == 'object':
                # Clean target variable - handle inconsistent values
                df[target_col] = df[target_col].astype(str).str.strip()
                # Normalize to Y/N or Approved/Rejected
                df[target_col] = df[target_col].str.replace('Approved', 'Y', case=False, regex=False)
                df[target_col] = df[target_col].str.replace('Rejected', 'N', case=False, regex=False)
                # Map to binary
                df[target_col] = df[target_col].map({'Y': 1, 'N': 0, '1': 1, '0': 0})
                # Handle any remaining NaN values
                if df[target_col].isna().any():
                    print(f"Warning: Found {df[target_col].isna().sum()} NaN values in target, filling with mode")
                    df[target_col] = df[target_col].fillna(df[target_col].mode()[0] if len(df[target_col].mode()) > 0 else 0)
                df[target_col] = df[target_col].astype(int)
                print(f"Encoded target variable: {df[target_col].value_counts().to_dict()}")
        return df
    
    def preprocess(self, data_path=None, target_col='Loan_Status', 
                   test_size=0.2, random_state=42, save_path='models'):
        """
        Complete preprocessing pipeline
        
        Args:
            data_path: Path to raw data CSV
            target_col: Name of target column
            test_size: Proportion of test set
            random_state: Random seed
            save_path: Directory to save preprocessing artifacts
            
        Returns:
            X_train, X_test, y_train, y_test, feature_columns
        """
        # Load data
        df = self.load_data(data_path)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode target variable
        df = self.encode_target(df, target_col)
        
        # Separate features and target
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Remove Loan_ID if present (it's just an identifier, not a predictive feature)
        if 'Loan_ID' in X.columns:
            X = X.drop(columns=['Loan_ID'])
            print("Removed Loan_ID from features (identifier only, not used for prediction)")
        
        # Encode categorical features
        X = self.encode_categorical_features(X, target_col)
        
        # Normalize numerical features
        X = self.normalize_numerical_features(X, target_col)
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Train-test split
        # Check if stratification is possible
        unique_classes = np.unique(y)
        min_class_count = min([np.sum(y == cls) for cls in unique_classes])
        
        if min_class_count >= 2 and len(unique_classes) > 1:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            print(f"Warning: Cannot stratify (min class count: {min_class_count}). Using random split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        print(f"\nTrain set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        print(f"Features: {len(self.feature_columns)}")
        
        # Save preprocessing artifacts
        os.makedirs(save_path, exist_ok=True)
        self.save_preprocessor(save_path)
        
        # Save processed datasets
        X_train.to_csv(f'{save_path}/X_train.csv', index=False)
        X_test.to_csv(f'{save_path}/X_test.csv', index=False)
        y_train.to_csv(f'{save_path}/y_train.csv', index=False)
        y_test.to_csv(f'{save_path}/y_test.csv', index=False)
        
        print(f"\nPreprocessed data saved to {save_path}/")
        
        return X_train, X_test, y_train, y_test, self.feature_columns
    
    def save_preprocessor(self, save_path='models'):
        """Save preprocessing artifacts (scaler, encoders, imputers)"""
        os.makedirs(save_path, exist_ok=True)
        joblib.dump(self.scaler, f'{save_path}/scaler.joblib')
        joblib.dump(self.label_encoders, f'{save_path}/label_encoders.joblib')
        joblib.dump(self.imputers, f'{save_path}/imputers.joblib')
        joblib.dump(self.feature_columns, f'{save_path}/feature_columns.joblib')
        print(f"Preprocessor artifacts saved to {save_path}/")
    
    def load_preprocessor(self, load_path='models'):
        """Load preprocessing artifacts"""
        self.scaler = joblib.load(f'{load_path}/scaler.joblib')
        self.label_encoders = joblib.load(f'{load_path}/label_encoders.joblib')
        self.imputers = joblib.load(f'{load_path}/imputers.joblib')
        self.feature_columns = joblib.load(f'{load_path}/feature_columns.joblib')
        
        # Infer numerical and categorical columns from feature_columns and label_encoders
        self.categorical_columns = list(self.label_encoders.keys())
        # Numerical columns are those not in categorical and not Loan_ID
        all_cols = set(self.feature_columns)
        cat_cols = set(self.categorical_columns)
        self.numerical_columns = [col for col in all_cols if col not in cat_cols and col != 'Loan_ID']
        # Add Loan_ID to numerical if it's in feature_columns
        if 'Loan_ID' in self.feature_columns:
            self.numerical_columns.append('Loan_ID')
        
        print(f"Preprocessor artifacts loaded from {load_path}/")
    
    def transform_new_data(self, df):
        """
        Transform new data using fitted preprocessor
        
        Args:
            df: New DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        df = df.copy()
        
        # Don't remove Loan_ID - it's needed if it was in the training data
        # (The imputer and other transformers expect it)
        
        # Ensure all required feature columns exist in input
        missing_cols = [col for col in self.feature_columns if col not in df.columns]
        if missing_cols:
            # Add missing columns with default values based on their type
            for col in missing_cols:
                if col == 'Loan_ID':
                    # Skip Loan_ID - it shouldn't be in features
                    continue
                elif col in self.numerical_columns if hasattr(self, 'numerical_columns') and self.numerical_columns else []:
                    df[col] = 0  # Default numerical value
                elif col in self.categorical_columns if hasattr(self, 'categorical_columns') and self.categorical_columns else []:
                    # Use a default categorical value
                    if col == 'Education':
                        df[col] = 'Graduate'
                    elif col == 'Property_Area':
                        df[col] = 'Urban'
                    elif col == 'Self_Employed':
                        df[col] = 'No'
                    else:
                        df[col] = 'Unknown'
                else:
                    df[col] = 0
        
        # Handle missing values - use exact feature names and order from fitted imputers
        # NOTE: Education, Self_Employed, Property_Area are in numerical imputer but are categorical
        # They need to be encoded first if they're strings
        if 'numerical' in self.imputers and self.imputers['numerical'] is not None:
            num_imputer = self.imputers['numerical']
            if hasattr(num_imputer, 'feature_names_in_'):
                # Get exact features in exact order
                required_num_cols = list(num_imputer.feature_names_in_)
                
                # First, encode categorical features that are in the numerical imputer
                # (This is a workaround for a preprocessing bug where they were treated as numerical)
                for col in required_num_cols:
                    if col in ['Education', 'Self_Employed', 'Property_Area']:
                        if col in df.columns and col in self.label_encoders:
                            # Encode if it's a string
                            if df[col].dtype == 'object':
                                try:
                                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
                                except (ValueError, KeyError):
                                    df[col] = 0
                        elif col not in df.columns:
                            # Add missing with default encoded value
                            df[col] = 0
                
                # Ensure all required columns exist (for truly numerical ones)
                for col in required_num_cols:
                    if col not in df.columns:
                        if col == 'Loan_ID':
                            df[col] = 1
                        else:
                            df[col] = 0
                
                # Ensure all columns are numeric
                for col in required_num_cols:
                    if df[col].dtype == 'object':
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                
                # Transform in exact order
                df[required_num_cols] = num_imputer.transform(df[required_num_cols])
        
        if 'categorical' in self.imputers and self.imputers['categorical'] is not None:
            cat_imputer = self.imputers['categorical']
            if hasattr(cat_imputer, 'feature_names_in_'):
                # Get exact features in exact order
                required_cat_cols = list(cat_imputer.feature_names_in_)
                # Ensure all required columns exist
                for col in required_cat_cols:
                    if col not in df.columns:
                        if col == 'Gender':
                            df[col] = 'Male'
                        elif col == 'Dependents':
                            df[col] = '0'
                        else:
                            df[col] = 'Unknown'
                # Transform in exact order
                df[required_cat_cols] = cat_imputer.transform(df[required_cat_cols])
        
        # Encode categorical features
        if hasattr(self, 'categorical_columns') and self.categorical_columns:
            for col in self.categorical_columns:
                if col in df.columns and col in self.label_encoders:
                    # Handle unseen values
                    try:
                        df[col] = self.label_encoders[col].transform(df[col].astype(str))
                    except (ValueError, KeyError):
                        # If unseen value, use the first encoded value (usually 0)
                        df[col] = 0
        
        # Normalize numerical features - use exact features from scaler
        if hasattr(self.scaler, 'feature_names_in_'):
            # Use exact features the scaler was fitted with
            required_scaler_cols = list(self.scaler.feature_names_in_)
            # Ensure all required columns exist and are numeric
            for col in required_scaler_cols:
                if col not in df.columns:
                    df[col] = 0
                # Ensure numeric
                if df[col].dtype == 'object':
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            # Transform in exact order
            df[required_scaler_cols] = self.scaler.transform(df[required_scaler_cols])
        elif hasattr(self, 'numerical_columns') and self.numerical_columns:
            num_cols = [col for col in self.numerical_columns if col in df.columns]
            if num_cols:
                df[num_cols] = self.scaler.transform(df[num_cols])
        
        # Ensure all feature columns are present (including Loan_ID if it's in feature_columns)
        for col in self.feature_columns:
            if col not in df.columns:
                if col == 'Loan_ID':
                    # Loan_ID is treated as numerical, use a numeric dummy value
                    df[col] = 1  # Dummy numeric ID for compatibility with existing models
                elif hasattr(self, 'numerical_columns') and self.numerical_columns and col in self.numerical_columns:
                    df[col] = 0  # Default numerical value
                elif hasattr(self, 'categorical_columns') and self.categorical_columns and col in self.categorical_columns:
                    # Default categorical values
                    if col == 'Education':
                        df[col] = 'Graduate'
                    elif col == 'Property_Area':
                        df[col] = 'Urban'
                    elif col == 'Self_Employed':
                        df[col] = 'No'
                    elif col == 'Gender':
                        df[col] = 'Male'
                    elif col == 'Married':
                        df[col] = 'Yes'
                    elif col == 'Dependents':
                        df[col] = '0'
                    else:
                        df[col] = 'Unknown'
                else:
                    df[col] = 0  # Default fallback
        
        # Handle Loan_ID - ensure it's numeric if present
        if 'Loan_ID' in self.feature_columns and 'Loan_ID' in df.columns:
            # Convert Loan_ID to numeric if it's a string
            if df['Loan_ID'].dtype == 'object':
                # Try to extract numeric part or use default
                try:
                    df['Loan_ID'] = pd.to_numeric(df['Loan_ID'], errors='coerce').fillna(1)
                except:
                    df['Loan_ID'] = 1
            # Ensure it's numeric
            df['Loan_ID'] = pd.to_numeric(df['Loan_ID'], errors='coerce').fillna(1)
        
        # Return feature columns in correct order
        return df[self.feature_columns]


if __name__ == "__main__":
    # Example usage
    preprocessor = LoanDataPreprocessor()
    
    # You can download the dataset from Kaggle or use a local file
    # For now, this is a template - update data_path with your dataset location
    print("Preprocessing pipeline ready!")
    print("Usage:")
    print("  preprocessor = LoanDataPreprocessor(data_path='data/loan_data.csv')")
    print("  X_train, X_test, y_train, y_test, features = preprocessor.preprocess()")


