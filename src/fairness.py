"""
Fairness and Bias Detection Module
Analyzes model predictions for fairness across different demographic groups
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib
import os


class FairnessAnalyzer:
    """Analyze fairness and bias in loan approval predictions"""
    
    def __init__(self, model, preprocessor, original_data):
        """
        Initialize fairness analyzer
        
        Args:
            model: Trained model
            preprocessor: Fitted preprocessor
            original_data: Original dataset with demographic information
        """
        self.model = model
        self.preprocessor = preprocessor
        self.original_data = original_data.copy()
        self.results = {}
    
    def get_predictions(self, X, y_true=None):
        """
        Get model predictions
        
        Args:
            X: Features
            y_true: True labels (optional)
            
        Returns:
            Predictions and probabilities
        """
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)
        return y_pred, y_pred_proba
    
    def calculate_disparate_impact(self, y_pred, protected_attribute):
        """
        Calculate Disparate Impact (DI) ratio
        
        DI = P(Y=1 | A=protected) / P(Y=1 | A=unprotected)
        DI < 0.8 indicates potential discrimination
        
        Args:
            y_pred: Predictions
            protected_attribute: Binary array indicating protected group
            
        Returns:
            Disparate Impact ratio
        """
        protected_approval_rate = np.mean(y_pred[protected_attribute == 1])
        unprotected_approval_rate = np.mean(y_pred[protected_attribute == 0])
        
        if unprotected_approval_rate == 0:
            return np.nan
        
        di = protected_approval_rate / unprotected_approval_rate
        return di
    
    def calculate_demographic_parity_difference(self, y_pred, protected_attribute):
        """
        Calculate Demographic Parity Difference (DPD)
        
        DPD = P(Y=1 | A=unprotected) - P(Y=1 | A=protected)
        DPD close to 0 indicates fairness
        
        Args:
            y_pred: Predictions
            protected_attribute: Binary array indicating protected group
            
        Returns:
            Demographic Parity Difference
        """
        protected_approval_rate = np.mean(y_pred[protected_attribute == 1])
        unprotected_approval_rate = np.mean(y_pred[protected_attribute == 0])
        
        dpd = unprotected_approval_rate - protected_approval_rate
        return dpd
    
    def calculate_equal_opportunity_difference(self, y_pred, y_true, protected_attribute):
        """
        Calculate Equal Opportunity Difference (EOD)
        
        EOD = TPR_unprotected - TPR_protected
        EOD close to 0 indicates fairness
        
        Args:
            y_pred: Predictions
            y_true: True labels
            protected_attribute: Binary array indicating protected group
            
        Returns:
            Equal Opportunity Difference
        """
        # True Positive Rate for protected group
        protected_tp = np.sum((y_pred == 1) & (y_true == 1) & (protected_attribute == 1))
        protected_fn = np.sum((y_pred == 0) & (y_true == 1) & (protected_attribute == 1))
        protected_tpr = protected_tp / (protected_tp + protected_fn) if (protected_tp + protected_fn) > 0 else 0
        
        # True Positive Rate for unprotected group
        unprotected_tp = np.sum((y_pred == 1) & (y_true == 1) & (protected_attribute == 0))
        unprotected_fn = np.sum((y_pred == 0) & (y_true == 1) & (protected_attribute == 0))
        unprotected_tpr = unprotected_tp / (unprotected_tp + unprotected_fn) if (unprotected_tp + unprotected_fn) > 0 else 0
        
        eod = unprotected_tpr - protected_tpr
        return eod
    
    def analyze_group(self, group_name, protected_attribute, y_pred, y_true=None):
        """
        Analyze fairness metrics for a specific group
        
        Args:
            group_name: Name of the group being analyzed
            protected_attribute: Binary array indicating protected group
            y_pred: Predictions
            y_true: True labels (optional)
            
        Returns:
            Dictionary with fairness metrics
        """
        metrics = {
            'group': group_name,
            'protected_approval_rate': np.mean(y_pred[protected_attribute == 1]),
            'unprotected_approval_rate': np.mean(y_pred[protected_attribute == 0]),
            'disparate_impact': self.calculate_disparate_impact(y_pred, protected_attribute),
            'demographic_parity_difference': self.calculate_demographic_parity_difference(y_pred, protected_attribute)
        }
        
        if y_true is not None:
            metrics['equal_opportunity_difference'] = self.calculate_equal_opportunity_difference(
                y_pred, y_true, protected_attribute
            )
        
        return metrics
    
    def analyze_fairness(self, X, y_true=None, demographic_cols=None):
        """
        Analyze fairness across multiple demographic groups
        
        Args:
            X: Features (processed)
            y_true: True labels (optional)
            demographic_cols: List of demographic column names in original data
            
        Returns:
            DataFrame with fairness metrics
        """
        if demographic_cols is None:
            # Try to identify common demographic columns
            possible_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 
                           'ApplicantIncome', 'CoapplicantIncome']
            demographic_cols = [col for col in possible_cols if col in self.original_data.columns]
        
        # Get predictions
        y_pred, _ = self.get_predictions(X)
        
        # Align original data with predictions
        # This assumes X and original_data are in the same order
        original_subset = self.original_data.iloc[:len(X)].copy()
        
        fairness_results = []
        
        # Analyze gender (if available)
        if 'Gender' in original_subset.columns:
            # Map gender to binary (assuming Male=1, Female=0 as protected)
            gender_map = {'Male': 1, 'Female': 0, 'male': 1, 'female': 0}
            gender_binary = original_subset['Gender'].map(gender_map).fillna(0).astype(int)
            if len(gender_binary.unique()) > 1:
                metrics = self.analyze_group('Gender', gender_binary.values, y_pred, y_true)
                fairness_results.append(metrics)
        
        # Analyze marital status
        if 'Married' in original_subset.columns:
            married_map = {'Yes': 1, 'No': 0, 'yes': 1, 'no': 0, 'Y': 1, 'N': 0}
            married_binary = original_subset['Married'].map(married_map).fillna(0).astype(int)
            if len(married_binary.unique()) > 1:
                metrics = self.analyze_group('Marital Status', married_binary.values, y_pred, y_true)
                fairness_results.append(metrics)
        
        # Analyze income groups
        if 'ApplicantIncome' in original_subset.columns:
            income_median = original_subset['ApplicantIncome'].median()
            income_binary = (original_subset['ApplicantIncome'] < income_median).astype(int)
            if len(income_binary.unique()) > 1:
                metrics = self.analyze_group('Income Group', income_binary.values, y_pred, y_true)
                fairness_results.append(metrics)
        
        # Analyze education
        if 'Education' in original_subset.columns:
            # Assuming Graduate=0 (unprotected), Not Graduate=1 (protected)
            edu_map = {'Graduate': 0, 'Not Graduate': 1, 'graduate': 0, 'not graduate': 1}
            edu_binary = original_subset['Education'].map(edu_map).fillna(0).astype(int)
            if len(edu_binary.unique()) > 1:
                metrics = self.analyze_group('Education', edu_binary.values, y_pred, y_true)
                fairness_results.append(metrics)
        
        self.results = pd.DataFrame(fairness_results)
        return self.results
    
    def plot_fairness_metrics(self, save_path=None):
        """
        Visualize fairness metrics
        
        Args:
            save_path: Path to save the plot
        """
        if self.results.empty:
            print("No fairness results to plot. Run analyze_fairness() first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Disparate Impact
        ax1 = axes[0, 0]
        groups = self.results['group'].values
        di_values = self.results['disparate_impact'].values
        ax1.barh(groups, di_values, color=['red' if di < 0.8 else 'green' for di in di_values])
        ax1.axvline(x=0.8, color='red', linestyle='--', label='Fairness Threshold (0.8)')
        ax1.set_xlabel('Disparate Impact')
        ax1.set_title('Disparate Impact by Group')
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)
        
        # Demographic Parity Difference
        ax2 = axes[0, 1]
        dpd_values = self.results['demographic_parity_difference'].values
        ax2.barh(groups, dpd_values, color=['red' if abs(dpd) > 0.1 else 'green' for dpd in dpd_values])
        ax2.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        ax2.set_xlabel('Demographic Parity Difference')
        ax2.set_title('Demographic Parity Difference by Group')
        ax2.grid(axis='x', alpha=0.3)
        
        # Approval Rates Comparison
        ax3 = axes[1, 0]
        x = np.arange(len(groups))
        width = 0.35
        ax3.bar(x - width/2, self.results['protected_approval_rate'].values, 
               width, label='Protected Group', color='orange')
        ax3.bar(x + width/2, self.results['unprotected_approval_rate'].values, 
               width, label='Unprotected Group', color='steelblue')
        ax3.set_xlabel('Group')
        ax3.set_ylabel('Approval Rate')
        ax3.set_title('Approval Rates Comparison')
        ax3.set_xticks(x)
        ax3.set_xticklabels(groups, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # Equal Opportunity Difference (if available)
        ax4 = axes[1, 1]
        if 'equal_opportunity_difference' in self.results.columns:
            eod_values = self.results['equal_opportunity_difference'].values
            ax4.barh(groups, eod_values, color=['red' if abs(eod) > 0.1 else 'green' for eod in eod_values])
            ax4.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            ax4.set_xlabel('Equal Opportunity Difference')
            ax4.set_title('Equal Opportunity Difference by Group')
        else:
            ax4.text(0.5, 0.5, 'Equal Opportunity Difference\nrequires true labels', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Equal Opportunity Difference')
        ax4.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Fairness plots saved to {save_path}")
        
        plt.show()
    
    def generate_fairness_report(self, save_path='models/fairness_report.txt'):
        """
        Generate a text report of fairness analysis
        
        Args:
            save_path: Path to save the report
        """
        if self.results.empty:
            print("No fairness results to report. Run analyze_fairness() first.")
            return
        
        report = []
        report.append("="*60)
        report.append("FAIRNESS ANALYSIS REPORT")
        report.append("="*60)
        report.append("")
        
        for _, row in self.results.iterrows():
            report.append(f"Group: {row['group']}")
            report.append("-" * 40)
            report.append(f"Protected Group Approval Rate: {row['protected_approval_rate']:.4f}")
            report.append(f"Unprotected Group Approval Rate: {row['unprotected_approval_rate']:.4f}")
            report.append(f"Disparate Impact: {row['disparate_impact']:.4f}")
            
            # Interpret Disparate Impact
            if row['disparate_impact'] < 0.8:
                report.append("  ⚠️  WARNING: Disparate Impact < 0.8 (potential discrimination)")
            elif row['disparate_impact'] > 1.25:
                report.append("  ⚠️  WARNING: Disparate Impact > 1.25 (reverse discrimination)")
            else:
                report.append("  ✓ Disparate Impact within acceptable range")
            
            report.append(f"Demographic Parity Difference: {row['demographic_parity_difference']:.4f}")
            if abs(row['demographic_parity_difference']) > 0.1:
                report.append("  ⚠️  WARNING: Large demographic parity difference")
            else:
                report.append("  ✓ Demographic parity difference acceptable")
            
            if 'equal_opportunity_difference' in row:
                report.append(f"Equal Opportunity Difference: {row['equal_opportunity_difference']:.4f}")
                if abs(row['equal_opportunity_difference']) > 0.1:
                    report.append("  ⚠️  WARNING: Large equal opportunity difference")
                else:
                    report.append("  ✓ Equal opportunity difference acceptable")
            
            report.append("")
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"\nFairness report saved to {save_path}")


def main():
    """Main function to run fairness analysis"""
    import sys
    import os
    # Add src to path if not already there
    if 'src' not in sys.path:
        sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
        sys.path.append('src')
    
    # Load model, preprocessor, and data
    model = joblib.load('models/best_model.joblib')
    preprocessor = joblib.load('models/preprocessor.joblib') if os.path.exists('models/preprocessor.joblib') else None
    
    # Load original data
    original_data = pd.read_csv('data/loan_data.csv')
    
    # Load processed test data
    X_test = pd.read_csv('models/X_test.csv').values
    y_test = pd.read_csv('models/y_test.csv').values.ravel()
    
    # Initialize analyzer
    analyzer = FairnessAnalyzer(model, preprocessor, original_data)
    
    # Analyze fairness
    results = analyzer.analyze_fairness(X_test, y_test)
    print("\nFairness Results:")
    print(results)
    
    # Generate plots and report
    analyzer.plot_fairness_metrics(save_path='models/fairness_analysis.png')
    analyzer.generate_fairness_report()


if __name__ == "__main__":
    main()

