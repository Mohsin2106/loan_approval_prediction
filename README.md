# 🎯 Loan Approval Prediction - ML Project

A machine learning project that predicts loan approval using multiple classification algorithms.

---

## 📋 Project Overview

**Objective:** Predict whether a loan application will be approved

**Key Concepts:**
- Imbalanced data handling (Oversampling)
- Classification metrics
- Multiple ML models comparison

**Dataset:** [Kaggle Loan Prediction Dataset](https://www.kaggle.com/datasets/ninzaami/loan-prediction)

---

## 🛠️ Technologies Used

- Python 3.x
- Pandas - Data manipulation
- NumPy - Numerical operations
- Matplotlib & Seaborn - Visualization
- Scikit-learn - Machine learning

---

## 📦 Installation

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 🚀 How to Run

**Option 1: With Dataset**
1. Download dataset from Kaggle
2. Save as `loan_prediction.csv` in same folder
3. Run: `python loan_approval_prediction.py`

**Option 2: Without Dataset**
- Just run: `python loan_approval_prediction.py`
- Program creates sample data automatically

---

## 📊 Dataset Features

**Input Features:**
- Gender, Married, Dependents, Education
- Self_Employed, ApplicantIncome, CoapplicantIncome
- LoanAmount, Loan_Amount_Term, Credit_History
- Property_Area

**Target Variable:** Loan_Status (Y/N)

**Engineered Features:**
- Total_Income
- Income_to_Loan_Ratio
- Loan_Amount_per_Term

---

## 🤖 Models Trained

1. **Logistic Regression** - Fast and interpretable
2. **Decision Tree** - Easy to understand
3. **Random Forest** - High accuracy
4. **Gradient Boosting** - Best performance

---

## 📈 Output Files

The program generates 4 visualization files:

1. **comprehensive_eda.png** - 9 data analysis charts
2. **model_comparison.png** - Model performance comparison
3. **roc_curves.png** - ROC curves for all models
4. **feature_importance.png** - Top 10 important features

---

## 📊 Expected Results

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | ~75-80% | ~0.72-0.77 |
| Decision Tree | ~70-75% | ~0.69-0.74 |
| Random Forest | ~80-85% | ~0.79-0.84 |
| Gradient Boosting | ~78-83% | ~0.76-0.81 |

**Best Model:** Random Forest (typically highest accuracy)

---

## ✨ Key Features

✅ Comprehensive data analysis  
✅ Handles missing values  
✅ Balances imbalanced data  
✅ Trains 4 different models  
✅ Detailed evaluation metrics  
✅ Professional visualizations  

---

## 📁 Project Structure

```
Loan_Approval_Prediction/
├── loan_approval_prediction.py
├── README.md
├── loan_prediction.csv (optional)
└── Output files (generated):
    ├── comprehensive_eda.png
    ├── model_comparison.png
    ├── roc_curves.png
    └── feature_importance.png
```

---

## 👨‍💻 Author

**[Your Name]**  
Computer Science Student  
[Your College Name]  
November 2024

---

## 📄 License

Educational project for college submission.
