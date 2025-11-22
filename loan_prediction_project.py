"""
LOAN APPROVAL PREDICTION PROJECT
==================================
A comprehensive machine learning project for predicting loan approval status

Author: Your Name
Date: November 2024
Dataset: Loan Prediction Dataset from Kaggle
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                        precision_score, recall_score, f1_score, roc_auc_score, roc_curve)
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("\n" + "="*70)
print("           LOAN APPROVAL PREDICTION - MINOR PROJECT")
print("="*70 + "\n")

# ============================================================================
# FUNCTION DEFINITIONS
# ============================================================================

def load_dataset():
    """Load the dataset from CSV or create sample data"""
    print("📂 LOADING DATASET")
    print("-" * 70)
    
    try:
        df = pd.read_csv('loan_prediction.csv')
        print("✓ CSV file loaded successfully!")
        
    except FileNotFoundError:
        print("⚠ CSV file not found. Creating sample dataset...")
        
        np.random.seed(42)
        n_samples = 600

        data = {
            'Loan_ID': [f'LP{i:05d}' for i in range(n_samples)],
            'Gender': np.random.choice(['Male', 'Female'], n_samples),
            'Married': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
            'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples),
            'Self_Employed': np.random.choice(['No', 'Yes'], n_samples),
            'ApplicantIncome': np.random.randint(1000, 10000, n_samples),
            'CoapplicantIncome': np.random.randint(0, 5000, n_samples),
            'LoanAmount': np.random.randint(50, 500, n_samples),
            'Loan_Amount_Term': np.random.choice([360, 180, 240, 300], n_samples),
            'Credit_History': np.random.choice([1.0, 0.0], n_samples),
            'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples),
        }

        loan_status = []
        for i in range(n_samples):
            score = 0
            if data['Credit_History'][i] == 1.0:
                score += 3
            if data['Education'][i] == 'Graduate':
                score += 1
            if data['ApplicantIncome'][i] > 5000:
                score += 1
            if data['CoapplicantIncome'][i] > 2000:
                score += 1
            
            if np.random.random() < 0.7:
                loan_status.append('Y' if score >= 3 else 'N')
            else:
                loan_status.append(np.random.choice(['Y', 'N']))

        data['Loan_Status'] = loan_status
        df = pd.DataFrame(data)
        df.to_csv('loan_prediction_sample.csv', index=False)
        print("✓ Sample dataset created and saved!")
    
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    return df


def explore_data(df):
    """Perform exploratory data analysis"""
    print("\n" + "="*70)
    print("📊 EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    print("\n1. Dataset Overview:")
    print("-" * 70)
    print(df.head(10))
    
    print("\n2. Data Types:")
    print("-" * 70)
    print(df.dtypes)
    
    print("\n3. Statistical Summary:")
    print("-" * 70)
    print(df.describe())
    
    print("\n4. Missing Values Analysis:")
    print("-" * 70)
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage': missing_pct})
    print(missing_df[missing_df['Missing Count'] > 0])
    
    print("\n5. Target Variable Distribution:")
    print("-" * 70)
    loan_counts = df['Loan_Status'].value_counts()
    print(loan_counts)
    print(f"\nApproval Rate: {(loan_counts.get('Y', 0) / len(df)) * 100:.2f}%")
    print(f"Rejection Rate: {(loan_counts.get('N', 0) / len(df)) * 100:.2f}%")
    
    print("\n6. Categorical Variables Distribution:")
    print("-" * 70)
    categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    for col in categorical_cols:
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].value_counts())
    
    print("\n7. Numerical Variables Statistics:")
    print("-" * 70)
    numerical_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
    for col in numerical_cols:
        if col in df.columns:
            print(f"\n{col}:")
            print(f"  Mean: {df[col].mean():.2f}")
            print(f"  Median: {df[col].median():.2f}")
            print(f"  Std Dev: {df[col].std():.2f}")
            print(f"  Min: {df[col].min():.2f}")
            print(f"  Max: {df[col].max():.2f}")


def visualize_data(df):
    """Create comprehensive visualizations"""
    print("\n" + "="*70)
    print("📈 DATA VISUALIZATION")
    print("="*70)
    
    # Figure 1: Comprehensive EDA
    fig = plt.figure(figsize=(18, 12))
    
    # Loan Status Distribution
    plt.subplot(3, 3, 1)
    df['Loan_Status'].value_counts().plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Loan Status Distribution', fontweight='bold', fontsize=11)
    plt.xlabel('Loan Status')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    
    # Gender vs Loan Status
    plt.subplot(3, 3, 2)
    pd.crosstab(df['Gender'], df['Loan_Status']).plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Gender vs Loan Status', fontweight='bold', fontsize=11)
    plt.xlabel('Gender')
    plt.ylabel('Count')
    plt.legend(['Not Approved', 'Approved'], loc='upper right')
    plt.xticks(rotation=0)
    
    # Education vs Loan Status
    plt.subplot(3, 3, 3)
    pd.crosstab(df['Education'], df['Loan_Status']).plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Education vs Loan Status', fontweight='bold', fontsize=11)
    plt.xlabel('Education')
    plt.ylabel('Count')
    plt.legend(['Not Approved', 'Approved'], loc='upper right')
    plt.xticks(rotation=45)
    
    # Credit History vs Loan Status
    plt.subplot(3, 3, 4)
    pd.crosstab(df['Credit_History'], df['Loan_Status']).plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Credit History vs Loan Status', fontweight='bold', fontsize=11)
    plt.xlabel('Credit History (1=Good, 0=Bad)')
    plt.ylabel('Count')
    plt.legend(['Not Approved', 'Approved'], loc='upper right')
    plt.xticks(rotation=0)
    
    # Married vs Loan Status
    plt.subplot(3, 3, 5)
    pd.crosstab(df['Married'], df['Loan_Status']).plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Marital Status vs Loan Status', fontweight='bold', fontsize=11)
    plt.xlabel('Married')
    plt.ylabel('Count')
    plt.legend(['Not Approved', 'Approved'], loc='upper right')
    plt.xticks(rotation=0)
    
    # Property Area vs Loan Status
    plt.subplot(3, 3, 6)
    pd.crosstab(df['Property_Area'], df['Loan_Status']).plot(kind='bar', color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
    plt.title('Property Area vs Loan Status', fontweight='bold', fontsize=11)
    plt.xlabel('Property Area')
    plt.ylabel('Count')
    plt.legend(['Not Approved', 'Approved'], loc='upper right')
    plt.xticks(rotation=45)
    
    # Applicant Income Distribution
    plt.subplot(3, 3, 7)
    plt.hist(df['ApplicantIncome'], bins=30, color='#4ECDC4', edgecolor='black', alpha=0.7)
    plt.title('Applicant Income Distribution', fontweight='bold', fontsize=11)
    plt.xlabel('Income')
    plt.ylabel('Frequency')
    plt.axvline(df['ApplicantIncome'].mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    
    # Loan Amount Distribution
    plt.subplot(3, 3, 8)
    plt.hist(df['LoanAmount'], bins=30, color='#FFD93D', edgecolor='black', alpha=0.7)
    plt.title('Loan Amount Distribution', fontweight='bold', fontsize=11)
    plt.xlabel('Loan Amount')
    plt.ylabel('Frequency')
    plt.axvline(df['LoanAmount'].mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    
    # Coapplicant Income Distribution
    plt.subplot(3, 3, 9)
    plt.hist(df['CoapplicantIncome'], bins=30, color='#95E1D3', edgecolor='black', alpha=0.7)
    plt.title('Coapplicant Income Distribution', fontweight='bold', fontsize=11)
    plt.xlabel('Coapplicant Income')
    plt.ylabel('Frequency')
    plt.axvline(df['CoapplicantIncome'].mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('comprehensive_eda.png', dpi=300, bbox_inches='tight')
    print("\n✓ Comprehensive EDA visualization saved: 'comprehensive_eda.png'")
    plt.show()


def preprocess_data(df):
    """Preprocess the dataset"""
    print("\n" + "="*70)
    print("🔧 DATA PREPROCESSING")
    print("="*70)
    
    df_processed = df.copy()
    df_processed = df_processed.drop('Loan_ID', axis=1)
    
    print("\n1. Handling Missing Values:")
    print("-" * 70)
    
    # Fill missing values
    for col in df_processed.columns:
        if df_processed[col].dtype == 'object':
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)
            print(f"✓ {col}: Filled with mode value '{mode_val}'")
        else:
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)
            print(f"✓ {col}: Filled with median value {median_val:.2f}")
    
    print("\n2. Feature Engineering:")
    print("-" * 70)
    
    # Create new features
    df_processed['Total_Income'] = df_processed['ApplicantIncome'] + df_processed['CoapplicantIncome']
    print("✓ Created 'Total_Income' feature")
    
    df_processed['Income_to_Loan_Ratio'] = df_processed['Total_Income'] / (df_processed['LoanAmount'] + 1)
    print("✓ Created 'Income_to_Loan_Ratio' feature")
    
    df_processed['Loan_Amount_per_Term'] = df_processed['LoanAmount'] / (df_processed['Loan_Amount_Term'] + 1)
    print("✓ Created 'Loan_Amount_per_Term' feature")
    
    print("\n3. Encoding Categorical Variables:")
    print("-" * 70)
    
    # Label Encoding
    le = LabelEncoder()
    categorical_columns = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Dependents']
    
    for col in categorical_columns:
        if col in df_processed.columns:
            df_processed[col] = le.fit_transform(df_processed[col])
            print(f"✓ {col}: Encoded to numerical values")
    
    # Encode target variable
    df_processed['Loan_Status'] = le.fit_transform(df_processed['Loan_Status'])
    print(f"✓ Loan_Status: Encoded (0=Not Approved, 1=Approved)")
    
    print(f"\n✓ Total features after preprocessing: {df_processed.shape[1]}")
    
    return df_processed


def balance_dataset(X_train, y_train):
    """Balance the dataset using oversampling"""
    print("\n" + "="*70)
    print("⚖️ HANDLING IMBALANCED DATA")
    print("="*70)
    
    print("\nClass Distribution Before Balancing:")
    print("-" * 70)
    print(y_train.value_counts())
    print(f"Class 0: {(y_train == 0).sum()} samples ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")
    print(f"Class 1: {(y_train == 1).sum()} samples ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")
    
    # Balance training data using oversampling
    df_train = pd.concat([X_train, y_train], axis=1)
    df_majority = df_train[df_train['Loan_Status'] == 1]
    df_minority = df_train[df_train['Loan_Status'] == 0]
    
    df_minority_upsampled = resample(df_minority, replace=True, n_samples=len(df_majority), random_state=42)
    df_train_balanced = pd.concat([df_majority, df_minority_upsampled])
    df_train_balanced = df_train_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    X_train_balanced = df_train_balanced.drop('Loan_Status', axis=1)
    y_train_balanced = df_train_balanced['Loan_Status']
    
    print("\nClass Distribution After Balancing:")
    print("-" * 70)
    print(y_train_balanced.value_counts())
    print(f"Class 0: {(y_train_balanced == 0).sum()} samples ({(y_train_balanced == 0).sum()/len(y_train_balanced)*100:.2f}%)")
    print(f"Class 1: {(y_train_balanced == 1).sum()} samples ({(y_train_balanced == 1).sum()/len(y_train_balanced)*100:.2f}%)")
    print("\n✓ Dataset balanced using oversampling technique")
    
    return X_train_balanced, y_train_balanced


def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and compare performance"""
    print("\n" + "="*70)
    print("🤖 MODEL TRAINING")
    print("="*70)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        print("-" * 70)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cv_scores': cv_scores,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"✓ Accuracy: {accuracy:.4f}")
        print(f"✓ Precision: {precision:.4f}")
        print(f"✓ Recall: {recall:.4f}")
        print(f"✓ F1-Score: {f1:.4f}")
        print(f"✓ Cross-Validation Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return results


def evaluate_models(results, y_test):
    """Detailed evaluation of all models"""
    print("\n" + "="*70)
    print("📈 MODEL EVALUATION")
    print("="*70)
    
    for name, result in results.items():
        print(f"\n{name}:")
        print("-" * 70)
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(f"F1-Score: {result['f1']:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, result['predictions'], target_names=['Not Approved', 'Approved']))
        
        cm = confusion_matrix(y_test, result['predictions'])
        print(f"Confusion Matrix:")
        print(cm)
        print(f"  True Negatives: {cm[0][0]}")
        print(f"  False Positives: {cm[0][1]}")
        print(f"  False Negatives: {cm[1][0]}")
        print(f"  True Positives: {cm[1][1]}")


def visualize_results(results, y_test, X):
    """Create comprehensive result visualizations"""
    print("\n" + "="*70)
    print("📊 VISUALIZING RESULTS")
    print("="*70)
    
    # Figure 1: Model Comparison
    fig = plt.figure(figsize=(18, 10))
    
    model_names = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    
    # Metrics comparison
    plt.subplot(2, 3, 1)
    x = np.arange(len(model_names))
    width = 0.2
    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        plt.bar(x + i*width, values, width, label=metric.capitalize())
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison', fontweight='bold')
    plt.xticks(x + width*1.5, model_names, rotation=45, ha='right')
    plt.legend()
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3)
    
    # Confusion Matrices
    for idx, (name, result) in enumerate(results.items()):
        plt.subplot(2, 3, idx + 2)
        cm = confusion_matrix(y_test, result['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'{name}\nConfusion Matrix', fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Model comparison visualization saved: 'model_comparison.png'")
    plt.show()
    
    # Figure 2: ROC Curves
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    
    for idx, (name, result) in enumerate(results.items()):
        if result['probabilities'] is not None:
            fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
            auc = roc_auc_score(y_test, result['probabilities'])
            axes[idx].plot(fpr, tpr, label=f'AUC = {auc:.3f}', linewidth=2)
            axes[idx].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[idx].set_xlabel('False Positive Rate')
            axes[idx].set_ylabel('True Positive Rate')
            axes[idx].set_title(f'{name}\nROC Curve', fontweight='bold')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("✓ ROC curves visualization saved: 'roc_curves.png'")
    plt.show()
    
    # Figure 3: Feature Importance (Random Forest)
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=True).tail(10)
        
        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='#4ECDC4', edgecolor='black')
        plt.xlabel('Importance Score')
        plt.title('Top 10 Important Features (Random Forest)', fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Feature importance visualization saved: 'feature_importance.png'")
        plt.show()


def print_summary(results, df):
    """Print final project summary"""
    print("\n" + "="*70)
    print("📋 PROJECT SUMMARY")
    print("="*70)
    
    print(f"\n1. Dataset Information:")
    print(f"   Total Samples: {df.shape[0]}")
    print(f"   Total Features: {df.shape[1] - 1}")
    print(f"   Target Variable: Loan_Status (Y/N)")
    
    print(f"\n2. Models Trained: {len(results)}")
    for name in results.keys():
        print(f"   - {name}")
    
    print(f"\n3. Best Model Performance:")
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"   Model: {best_model[0]}")
    print(f"   Accuracy: {best_model[1]['accuracy']:.4f}")
    print(f"   Precision: {best_model[1]['precision']:.4f}")
    print(f"   Recall: {best_model[1]['recall']:.4f}")
    print(f"   F1-Score: {best_model[1]['f1']:.4f}")
    
    print(f"\n4. Files Generated:")
    print(f"   - comprehensive_eda.png")
    print(f"   - model_comparison.png")
    print(f"   - roc_curves.png")
    print(f"   - feature_importance.png")
    print(f"   - loan_prediction_sample.csv (if generated)")
    
    print("\n" + "="*70)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load dataset
    df = load_dataset()
    
    # Exploratory data analysis
    explore_data(df)
    
    # Visualize data
    visualize_data(df)
    
    # Preprocess data
    df_processed = preprocess_data(df)
    
    # Split features and target
    X = df_processed.drop('Loan_Status', axis=1)
    y = df_processed['Loan_Status']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Balance dataset
    X_train, y_train = balance_dataset(X_train, y_train)
    
    # Train models
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Evaluate models
    evaluate_models(results, y_test)
    
    # Visualize results
    visualize_results(results, y_test, X)
    
    # Print summary
    print_summary(results, df)