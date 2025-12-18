"""
Streamlit Dashboard for Loan Approval System
Interactive interface for loan prediction and SHAP explanations
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import shap
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import LoanDataPreprocessor
from explainability import SHAPExplainer

# Page configuration
st.set_page_config(
    page_title="Loan Approval System",
    page_icon="💰",
    layout="wide"
)

# Custom CSS for beautiful design
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        padding: 1rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .prediction-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .approved {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
    }
    .rejected {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: bold;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(102, 126, 234, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.6);
    }
    /* Sidebar Styling - Make it more visible */
    .stSidebar {
        background: linear-gradient(180deg, #ffffff 0%, #f8f9fa 100%);
        border-right: 3px solid #667eea;
    }
    .stSidebar .sidebar-content {
        padding: 1rem;
    }
    /* Sidebar Header */
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0 0 10px 10px;
    }
    section[data-testid="stSidebar"] h2 {
        color: white !important;
        font-weight: bold;
        font-size: 1.5rem;
        margin-bottom: 1rem;
    }
    section[data-testid="stSidebar"] h3 {
        color: #333 !important;
        font-weight: bold;
        font-size: 1.2rem;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #667eea;
    }
    /* Input Fields - Make them more visible */
    .stSidebar .stNumberInput > div > div > input,
    .stSidebar .stSelectbox > div > div > select {
        background-color: white !important;
        border: 2px solid #667eea !important;
        border-radius: 8px !important;
        padding: 0.5rem !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
        color: #333 !important;
    }
    .stSidebar .stNumberInput > div > div > input:focus,
    .stSidebar .stSelectbox > div > div > select:focus {
        border-color: #764ba2 !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2) !important;
    }
    /* Labels - Make them more prominent */
    .stSidebar label {
        font-weight: bold !important;
        font-size: 1rem !important;
        color: #333 !important;
        margin-bottom: 0.5rem !important;
        display: block !important;
    }
    /* Info boxes in sidebar */
    .stSidebar .stInfo {
        background-color: #e3f2fd !important;
        border-left: 4px solid #667eea !important;
        padding: 1rem !important;
        border-radius: 5px !important;
    }
    /* Warning boxes in sidebar */
    .stSidebar .stWarning {
        background-color: #fff3cd !important;
        border-left: 4px solid #ffc107 !important;
        padding: 1rem !important;
        border-radius: 5px !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_preprocessor():
    """Load model and preprocessor (cached)"""
    try:
        # Get the project root directory
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_path = os.path.join(project_root, 'models')
        
        model = joblib.load(os.path.join(models_path, 'best_model.joblib'))
        preprocessor = LoanDataPreprocessor()
        preprocessor.load_preprocessor(models_path)
        feature_columns = joblib.load(os.path.join(models_path, 'feature_columns.joblib'))
        
        # Load training data for SHAP
        X_train = pd.read_csv(os.path.join(models_path, 'X_train.csv')).values
        
        return model, preprocessor, feature_columns, X_train
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please run the training script first to generate models.")
        st.info("Run: python run_pipeline.py --data data/loan_data.csv")
        return None, None, None, None


def create_input_form(feature_columns):
    """Create input form for loan application"""
    # Header with better styling
    st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; 
                border-radius: 10px; 
                margin-bottom: 1.5rem;
                text-align: center;'>
        <h2 style='color: white; margin: 0; font-size: 1.5rem;'>📝 Loan Application Form</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state for form inputs
    if 'form_data' not in st.session_state:
        st.session_state.form_data = {}
    
    # Common feature mappings (adjust based on your dataset)
    inputs = {}
    
    # Personal Information Section
    st.sidebar.markdown("### 👤 Personal Information")
    
    if 'Gender' in feature_columns:
        inputs['Gender'] = st.sidebar.selectbox(
            "**Gender**", 
            ["Male", "Female"],
            help="Select applicant's gender"
        )
    
    if 'Married' in feature_columns:
        inputs['Married'] = st.sidebar.selectbox(
            "**Marital Status**", 
            ["Yes", "No"],
            help="Are you married?"
        )
    
    if 'Dependents' in feature_columns:
        inputs['Dependents'] = st.sidebar.selectbox(
            "**Number of Dependents**", 
            ["0", "1", "2", "3+"],
            help="Number of dependents"
        )
    
    if 'Education' in feature_columns:
        inputs['Education'] = st.sidebar.selectbox(
            "**Education Level**", 
            ["Graduate", "Not Graduate"],
            help="Education qualification"
        )
    
    if 'Self_Employed' in feature_columns:
        inputs['Self_Employed'] = st.sidebar.selectbox(
            "**Employment Type**", 
            ["Yes", "No"],
            help="Are you self-employed?"
        )
    
    # Financial Information Section
    st.sidebar.markdown("### 💰 Financial Information")
    
    if 'ApplicantIncome' in feature_columns:
        inputs['ApplicantIncome'] = st.sidebar.number_input(
            "**Applicant Income (PKR)**", 
            min_value=0, 
            value=5000,
            step=1000,
            help="Monthly income of the applicant",
            format="%d"
        )
    
    if 'CoapplicantIncome' in feature_columns:
        inputs['CoapplicantIncome'] = st.sidebar.number_input(
            "**Coapplicant Income (PKR)**", 
            min_value=0, 
            value=0,
            step=1000,
            help="Monthly income of co-applicant (if any)",
            format="%d"
        )
    
    # Loan Details Section
    st.sidebar.markdown("### 🏦 Loan Details")
    
    if 'LoanAmount' in feature_columns:
        inputs['LoanAmount'] = st.sidebar.number_input(
            "**Loan Amount (PKR)**", 
            min_value=0, 
            value=100000,
            step=10000,
            help="Requested loan amount",
            format="%d"
        )
    
    if 'Loan_Amount_Term' in feature_columns:
        inputs['Loan_Amount_Term'] = st.sidebar.number_input(
            "**Loan Term (months)**", 
            min_value=0, 
            value=360,
            step=12,
            help="Loan repayment period in months",
            format="%d"
        )
    
    # Credit & Property Section
    st.sidebar.markdown("### 📋 Credit & Property")
    
    if 'Credit_History' in feature_columns:
        credit_options = {1: "Good Credit History", 0: "Poor Credit History"}
        credit_choice = st.sidebar.selectbox(
            "**Credit History**", 
            [1, 0],
            format_func=lambda x: credit_options[x],
            help="Credit history status (1 = Good, 0 = Poor)"
        )
        inputs['Credit_History'] = credit_choice
    
    if 'Property_Area' in feature_columns:
        inputs['Property_Area'] = st.sidebar.selectbox(
            "**Property Area**", 
            ["Urban", "Semiurban", "Rural"],
            help="Location of the property"
        )
    
    # Loan_ID - add dummy ID if required (not used for prediction but needed if in feature_columns)
    # Note: Loan_ID is treated as numerical in the model, so we use a numeric value
    if 'Loan_ID' in feature_columns:
        inputs['Loan_ID'] = 1  # Dummy numeric ID for compatibility
    
    # Ensure ALL required features are present
    missing_features = [col for col in feature_columns if col not in inputs]
    
    if missing_features:
        st.sidebar.markdown("---")
        st.sidebar.warning(f"⚠️ **Note:** Some features are using default values: {', '.join(missing_features)}")
        # Add missing features with sensible defaults
        for col in missing_features:
            if col == 'Loan_ID':
                inputs[col] = 1  # Dummy numeric ID
            elif col == 'Credit_History':
                inputs[col] = 1  # Good credit by default
            elif col == 'Education':
                inputs[col] = 'Graduate'
            elif col == 'Property_Area':
                inputs[col] = 'Urban'
            elif col == 'Self_Employed':
                inputs[col] = 'No'
            elif col in ['Gender', 'Married', 'Dependents']:
                # These should have been collected above, but if missing:
                if col == 'Gender':
                    inputs[col] = 'Male'
                elif col == 'Married':
                    inputs[col] = 'Yes'
                elif col == 'Dependents':
                    inputs[col] = '0'
            else:
                inputs[col] = 0  # Default for numerical features
    
    return inputs


def preprocess_input(inputs, preprocessor, feature_columns):
    """Preprocess user input for prediction"""
    # Create DataFrame from inputs
    df = pd.DataFrame([inputs])
    
    # Transform using preprocessor
    try:
        processed = preprocessor.transform_new_data(df)
        return processed.values
    except Exception as e:
        st.error(f"Error preprocessing input: {e}")
        return None


def main():
    """Main dashboard function"""
    st.markdown('<div class="main-header">💰 Loan Approval System</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; color: #666; margin-bottom: 2rem;'>
        <h3>Explainable AI for Credit Risk Assessment</h3>
        <p>Powered by SHAP (SHapley Additive exPlanations) | Machine Learning Model</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model and preprocessor
    model, preprocessor, feature_columns, X_train = load_model_and_preprocessor()
    
    if model is None:
        st.stop()
    
    # Create input form
    inputs = create_input_form(feature_columns)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📊 Prediction")
        
        if st.button("🔮 Predict Loan Approval", type="primary"):
            # Preprocess input
            X_input = preprocess_input(inputs, preprocessor, feature_columns)
            
            if X_input is not None:
                # Make prediction
                prediction = model.predict(X_input)[0]
                probability = model.predict_proba(X_input)[0]
                
                # Store in session state
                st.session_state.prediction = prediction
                st.session_state.probability = probability
                st.session_state.inputs = inputs
                st.session_state.X_input = X_input
                
                # Display prediction with beautiful styling
                pred_class = "Approved" if prediction == 1 else "Rejected"
                prob_value = probability[1] if prediction == 1 else probability[0]
                icon = "✅" if prediction == 1 else "❌"
                
                box_class = "approved" if prediction == 1 else "rejected"
                st.markdown(f"""
                    <div class="prediction-box {box_class}">
                        <h1 style='margin: 0; font-size: 2.5rem;'>{icon}</h1>
                        <h2 style='margin: 1rem 0; font-size: 2rem;'>Prediction: {pred_class}</h2>
                        <h3 style='margin: 0.5rem 0; font-size: 1.5rem; opacity: 0.9;'>Confidence: {prob_value:.1%}</h3>
                        <p style='margin-top: 1rem; opacity: 0.8;'>Based on applicant information and credit risk analysis</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Show probability breakdown
                prob_col1, prob_col2 = st.columns(2)
                with prob_col1:
                    st.metric("Approval Probability", f"{probability[1]:.1%}", 
                            delta=f"{(probability[1]-0.5)*100:.1f}%", 
                            delta_color="normal" if probability[1] > 0.5 else "inverse")
                with prob_col2:
                    st.metric("Rejection Probability", f"{probability[0]:.1%}", 
                            delta=f"{(probability[0]-0.5)*100:.1f}%",
                            delta_color="normal" if probability[0] > 0.5 else "inverse")
                
                # ISSUE 2 FIX: Dynamic SHAP-based explanation message
                try:
                    explainer = SHAPExplainer(model, X_train, feature_columns)
                    shap_values = explainer.get_shap_values(st.session_state.X_input, reduce_coapplicant_bias=True)
                    
                    # Ensure shap_values is properly formatted
                    if isinstance(shap_values, np.ndarray):
                        shap_vals = shap_values[0] if shap_values.ndim > 1 else shap_values
                    else:
                        shap_vals = shap_values[0] if isinstance(shap_values, list) else shap_values
                    shap_vals = np.array(shap_vals).flatten()
                    
                    # Get top contributing features
                    feature_contributions = list(zip(feature_columns, shap_vals))
                    
                    if prediction == 1:  # APPROVED
                        # Get top 3 positive features
                        positive_features = [(f, v) for f, v in feature_contributions if v > 0]
                        positive_features.sort(key=lambda x: x[1], reverse=True)
                        top_3_positive = positive_features[:3]
                        
                        if top_3_positive:
                            feature_names = [f.replace('_', ' ') for f, _ in top_3_positive]
                            explanation_text = f"✅ Your loan was approved mainly due to **{', '.join(feature_names)}**. Other factors had minimal impact."
                        else:
                            explanation_text = "✅ Your loan was approved based on overall positive factors."
                    else:  # REJECTED
                        # Get top 3 negative features
                        negative_features = [(f, v) for f, v in feature_contributions if v < 0]
                        negative_features.sort(key=lambda x: abs(x[1]), reverse=True)
                        top_3_negative = negative_features[:3]
                        
                        if top_3_negative:
                            feature_names = [f.replace('_', ' ') for f, _ in top_3_negative]
                            explanation_text = f"❌ Your loan was rejected mainly due to **{', '.join(feature_names)}**."
                        else:
                            explanation_text = "❌ Your loan was rejected based on overall risk factors."
                    
                    # Display explanation in highlighted container
                    st.markdown("---")
                    if prediction == 1:
                        st.success(explanation_text)
                    else:
                        st.error(explanation_text)
                        
                except Exception as e:
                    # Fallback if SHAP calculation fails
                    st.info("Explanation generation in progress...")
    
    with col2:
        st.header("📈 Model Information")
        
        # Load model metrics if available
        try:
            metrics_df = pd.read_csv('models/model_metrics.csv', index_col=0)
            best_model_name = joblib.load('models/best_model_name.joblib')
            
            st.success(f"**Current Model:** {best_model_name}")
            
            if best_model_name in metrics_df.index:
                metrics = metrics_df.loc[best_model_name]
                col2a, col2b = st.columns(2)
                with col2a:
                    st.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
                    st.metric("Precision", f"{metrics['Precision']:.1%}")
                with col2b:
                    st.metric("Recall", f"{metrics['Recall']:.1%}")
                    st.metric("F1-Score", f"{metrics['F1-Score']:.1%}")
        except:
            st.info("""
            **Model Type:** Best performing model from training
            
            **Features Used:**
            - Applicant demographics
            - Income information
            - Loan details
            - Credit history
            
            **Explainability:** SHAP values provide feature-level explanations
            """)
    
    # SHAP Explanation Section
    if 'prediction' in st.session_state:
        st.header("🔍 SHAP Explanation")
        
        tab1, tab2, tab3 = st.tabs(["Feature Importance", "Force Plot", "Decision Plot"])
        
        with tab1:
            st.subheader("Feature Contribution to Prediction")
            
            try:
                # Initialize SHAP explainer
                explainer = SHAPExplainer(model, X_train, feature_columns)
                # Use bias-reduced SHAP values for consistency
                shap_values = explainer.get_shap_values(st.session_state.X_input, reduce_coapplicant_bias=True)
                
                # Ensure shap_values is properly formatted
                if isinstance(shap_values, np.ndarray):
                    shap_vals = shap_values[0] if shap_values.ndim > 1 else shap_values
                else:
                    shap_vals = shap_values[0] if isinstance(shap_values, list) else shap_values
                
                # Convert to numpy array and ensure 1D
                shap_vals = np.array(shap_vals).flatten()
                
                # Create feature importance plot
                feature_importance = pd.DataFrame({
                    'Feature': feature_columns,
                    'SHAP Value': shap_vals
                }).sort_values('SHAP Value', key=abs, ascending=False)
                
                # Create beautiful visualization
                fig, ax = plt.subplots(figsize=(12, 10))
                y_pos = np.arange(len(feature_importance))
                colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in feature_importance['SHAP Value']]
                
                bars = ax.barh(y_pos, feature_importance['SHAP Value'], color=colors, 
                              alpha=0.8, edgecolor='white', linewidth=2)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(feature_importance['Feature'], fontsize=11, fontweight='500')
                ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12, fontweight='bold')
                ax.set_title('Feature Contributions to Loan Decision', fontsize=14, fontweight='bold', pad=20)
                ax.axvline(x=0, color='black', linestyle='-', linewidth=2, alpha=0.5)
                ax.grid(axis='x', alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                
                # Add value labels on bars
                for i, (idx, row) in enumerate(feature_importance.iterrows()):
                    value = row['SHAP Value']
                    ax.text(value + (0.01 if value > 0 else -0.01), i, f'{value:.3f}', 
                           va='center', ha='left' if value > 0 else 'right', 
                           fontsize=9, fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Display interactive table with styling
                st.subheader("📊 Detailed Feature Contributions")
                styled_df = feature_importance.copy()
                styled_df['SHAP Value'] = styled_df['SHAP Value'].apply(lambda x: f'{x:.4f}')
                styled_df['Impact'] = styled_df['SHAP Value'].apply(
                    lambda x: '🟢 Positive' if float(x) > 0 else '🔴 Negative'
                )
                st.dataframe(styled_df[['Feature', 'SHAP Value', 'Impact']], 
                           use_container_width=True, hide_index=True)
                
            except Exception as e:
                st.error(f"Error generating SHAP explanation: {e}")
        
        with tab2:
            st.subheader("SHAP Force Plot")
            st.info("This shows how each feature pushes the prediction from the base value")
            
            try:
                explainer = SHAPExplainer(model, X_train, feature_columns)
                shap_values = explainer.get_shap_values(st.session_state.X_input, reduce_coapplicant_bias=True)
                
                # Create force plot visualization
                base_value = explainer.explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)):
                    base_value = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])
                else:
                    base_value = float(base_value)
                
                # Ensure shap_values is properly formatted
                if isinstance(shap_values, np.ndarray):
                    shap_vals = shap_values[0] if shap_values.ndim > 1 else shap_values
                else:
                    shap_vals = shap_values[0] if isinstance(shap_values, list) else shap_values
                
                # Convert to numpy array and ensure 1D
                shap_vals = np.array(shap_vals).flatten()
                
                # Create a beautiful force plot visualization
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Sort features by absolute SHAP value
                sorted_idx = np.argsort(np.abs(shap_vals))[::-1]
                sorted_features = [feature_columns[i] for i in sorted_idx]
                sorted_values = shap_vals[sorted_idx]
                
                # Create horizontal bar chart with gradient colors
                y_pos = np.arange(len(sorted_features))
                colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in sorted_values]
                
                bars = ax.barh(y_pos, sorted_values, color=colors, alpha=0.8, edgecolor='white', linewidth=1.5)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_features, fontsize=11)
                ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=12, fontweight='bold')
                ax.set_title('SHAP Force Plot - Feature Contributions', fontsize=14, fontweight='bold', pad=20)
                ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
                ax.axvline(x=base_value, color='#3498db', linestyle='--', linewidth=2, 
                          label=f'Base Value: {base_value:.3f}', alpha=0.8)
                ax.grid(axis='x', alpha=0.3, linestyle='--')
                ax.legend(loc='best', fontsize=10)
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Show prediction summary
                prediction = model.predict(st.session_state.X_input)[0]
                proba = model.predict_proba(st.session_state.X_input)[0]
                st.info(f"**Prediction:** {'✅ Approved' if prediction == 1 else '❌ Rejected'} | "
                       f"**Confidence:** {proba[1]:.1%}" if prediction == 1 else f"**Confidence:** {proba[0]:.1%}")
                
            except Exception as e:
                st.error(f"Error generating force plot: {e}")
        
        with tab3:
            st.subheader("SHAP Decision Plot")
            st.info("This shows the decision path from base value to final prediction")
            
            try:
                explainer = SHAPExplainer(model, X_train, feature_columns)
                shap_values = explainer.get_shap_values(st.session_state.X_input, reduce_coapplicant_bias=True)
                
                base_value = explainer.explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)):
                    base_value = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])
                else:
                    base_value = float(base_value)
                
                # Ensure shap_values is properly formatted
                if isinstance(shap_values, np.ndarray):
                    shap_vals = shap_values[0] if shap_values.ndim > 1 else shap_values
                else:
                    shap_vals = shap_values[0] if isinstance(shap_values, list) else shap_values
                
                # Convert to numpy array and ensure 1D
                shap_vals = np.array(shap_vals).flatten()
                
                # Create beautiful decision plot
                fig, ax = plt.subplots(figsize=(12, 10))
                
                # Sort features by absolute SHAP value
                sorted_idx = np.argsort(np.abs(shap_vals))[::-1]
                sorted_features = [feature_columns[i] for i in sorted_idx]
                sorted_values = shap_vals[sorted_idx]
                
                # Calculate cumulative sum
                cumulative = base_value + np.cumsum(sorted_values)
                final_value = float(cumulative[-1])
                
                # Create the decision path plot
                y_pos = np.arange(len(sorted_features))
                ax.plot(cumulative, y_pos, 'o-', linewidth=3, markersize=10, 
                       color='#3498db', markerfacecolor='#2980b9', markeredgecolor='white', 
                       markeredgewidth=2, label='Decision Path')
                ax.axvline(x=base_value, color='#95a5a6', linestyle='--', linewidth=2, 
                          label=f'Base Value: {base_value:.3f}', alpha=0.7)
                ax.axvline(x=final_value, color='#e74c3c', linestyle='--', linewidth=2, 
                          label=f'Final Prediction: {final_value:.3f}', alpha=0.7)
                
                # Add prediction threshold line
                threshold = 0.5
                ax.axvline(x=threshold, color='#f39c12', linestyle=':', linewidth=1.5, 
                          label='Decision Threshold (0.5)', alpha=0.5)
                
                ax.set_yticks(y_pos)
                ax.set_yticklabels(sorted_features, fontsize=10)
                ax.set_xlabel('Model Output (Logit Scale)', fontsize=12, fontweight='bold')
                ax.set_title('SHAP Decision Plot - Prediction Path', fontsize=14, fontweight='bold', pad=20)
                ax.legend(loc='best', fontsize=10, framealpha=0.9)
                ax.grid(alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                fig.patch.set_facecolor('white')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Show interpretation
                prediction = model.predict(st.session_state.X_input)[0]
                proba = model.predict_proba(st.session_state.X_input)[0]
                st.success(f"**Decision:** The model output of {final_value:.3f} indicates "
                          f"**{'Approval' if prediction == 1 else 'Rejection'}** "
                          f"with {proba[1]:.1%} confidence" if prediction == 1 
                          else f"with {proba[0]:.1%} confidence")
                
            except Exception as e:
                st.error(f"Error generating decision plot: {e}")
                import traceback
                st.code(traceback.format_exc())
    
    # Sidebar information
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About This System")
    st.sidebar.markdown("""
    <div style='background-color: #e3f2fd; 
                padding: 1rem; 
                border-radius: 8px; 
                border-left: 4px solid #667eea;
                margin-top: 1rem;'>
        <p style='margin: 0 0 0.5rem 0; color: #333; font-weight: 500;'>
        This system uses <strong>machine learning</strong> to predict loan approval 
        and provides <strong>explainable AI</strong> insights using SHAP values.
        </p>
        <p style='margin: 0.5rem 0 0 0; color: #333; font-weight: 500;'><strong>Features:</strong></p>
        <ul style='margin: 0.5rem 0; padding-left: 1.5rem; color: #333;'>
            <li>Real-time prediction</li>
            <li>SHAP-based explanations</li>
            <li>Feature importance analysis</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("""
    <div style='background-color: #e3f2fd; 
                padding: 1rem; 
                border-radius: 8px; 
                border-left: 4px solid #667eea;'>
        <p style='margin: 0; color: #333;'>
        This system uses <strong>machine learning</strong> to predict loan approval 
        and provides <strong>explainable AI</strong> insights using SHAP values.
        </p>
        <br>
        <p style='margin: 0; color: #333;'><strong>Features:</strong></p>
        <ul style='margin: 0.5rem 0; padding-left: 1.5rem; color: #333;'>
            <li>Real-time prediction</li>
            <li>SHAP-based explanations</li>
            <li>Feature importance analysis</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        Loan Approval System | Powered by SHAP Explainable AI
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

