# Data Directory

Place your loan dataset CSV file here.

## Dataset Requirements

The dataset should be named `loan_data.csv` and include the following columns:

### Required Columns:

**Numerical Features:**
- `ApplicantIncome`: Applicant's income
- `CoapplicantIncome`: Co-applicant's income (if any)
- `LoanAmount`: Loan amount requested
- `Loan_Amount_Term`: Loan term in months

**Categorical Features:**
- `Gender`: Male/Female
- `Married`: Yes/No
- `Dependents`: 0/1/2/3+
- `Education`: Graduate/Not Graduate
- `Self_Employed`: Yes/No
- `Property_Area`: Urban/Semiurban/Rural
- `Credit_History`: 1/0 (1 = good credit, 0 = bad credit)

**Target Variable:**
- `Loan_Status`: Y/N (Y = Approved, N = Rejected)

## Download Dataset

You can download the loan prediction dataset from:
- [Kaggle Loan Eligibility Prediction Dataset](https://www.kaggle.com/datasets/altavish/loan-eligibility-prediction-dataset)

Or use any similar loan dataset with compatible column names.

## File Structure

```
data/
├── README.md (this file)
└── loan_data.csv (your dataset)
```

