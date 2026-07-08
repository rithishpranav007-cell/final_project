# =============================================================================
# AI-Based Employee Insider Threat Detection - Model Training & Plot Generation
# Author: Final Year B.Tech IT Project
# Description: Trains all models, saves best_model.pkl, and generates EDA plots.
# =============================================================================

import os
import time
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve,
                              precision_recall_curve)
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings('ignore')

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'employee_threat_dataset_100_rows.csv')
if not os.path.exists(DATASET_PATH):
    DATASET_PATH = os.path.join(BASE_DIR, 'employee_threat_dataset_100_rows.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMAGES_DIR = os.path.join(BASE_DIR, 'images')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Set matplotlib style
plt.style.use('dark_background')
PALETTE = ['#6C63FF', '#FF6584', '#00C9A7', '#FFD93D', '#A855F7', '#3B82F6']
BG_COLOR = '#0D0D1A'
CARD_BG = '#1A1A2E'
TEXT_COL = '#E2E8F0'

def set_plot_style(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#333355')
    ax.spines['bottom'].set_color('#333355')
    ax.set_title(title, color=TEXT_COL, fontsize=12, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel, color='#A0AEC0', fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, color='#A0AEC0', fontsize=10)

def main():
    print("Loading Dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset Shape: {df.shape}")
    
    # ── STEP 3: Data Cleaning ──
    print("Cleaning data...")
    df.drop_duplicates(inplace=True)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            if pd.isna(median_val):
                median_val = 0
            df[col] = df[col].fillna(median_val)
        else:
            if not df[col].empty:
                mode_series = df[col].mode()
                mode_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                df[col] = df[col].fillna(mode_val)
    
    # ── STEP 5: Outlier Detection and Removal via IQR ──
    print("Detecting outliers using IQR method...")
    num_cols = ['Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                'Sensitive_File_Access', 'Confidential_File_Downloads',
                'Email_Attachments_Sent', 'External_Website_Visits', 'Behavior_Risk_Score']
    
    Q1 = df[num_cols].quantile(0.25)
    Q3 = df[num_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    # Identify outliers on the full dataset for logging
    outlier_mask = ((df[num_cols] < (Q1 - 1.5 * IQR)) | (df[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
    print(f"Outliers detected in full dataset: {outlier_mask.sum()}")
    
    # Remove outliers only from the Normal employee class to preserve the minority Threat class
    df_normal = df[df['Threat_Status'] == 0]
    df_threat = df[df['Threat_Status'] == 1]
    
    Q1_norm = df_normal[num_cols].quantile(0.25)
    Q3_norm = df_normal[num_cols].quantile(0.75)
    IQR_norm = Q3_norm - Q1_norm
    
    normal_mask = ~((df_normal[num_cols] < (Q1_norm - 1.5 * IQR_norm)) | (df_normal[num_cols] > (Q3_norm + 1.5 * IQR_norm))).any(axis=1)
    df_normal_cleaned = df_normal[normal_mask]
    
    df_cleaned = pd.concat([df_normal_cleaned, df_threat], ignore_index=True)
    print(f"Rows before outlier removal: {len(df)} -> Rows after (outliers removed only from Normal class): {len(df_cleaned)}")
    
    # ── STEP 4: EDA Plot Generation ──
    print("Generating EDA visualizations...")
    
    # 1. Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG_COLOR)
    vc = df['Threat_Status'].value_counts()
    axes[0].pie(vc.values, labels=['Normal (0)', 'Threat (1)'],
                colors=['#00C9A7','#FF6B6B'], autopct='%1.1f%%',
                startangle=90, wedgeprops={'edgecolor': BG_COLOR, 'linewidth': 3},
                textprops={'color': TEXT_COL, 'fontsize': 11})
    axes[0].set_title('Threat Status Distribution', color=TEXT_COL, fontsize=13, fontweight='bold')
    
    bars = axes[1].bar(['Normal (0)', 'Threat (1)'], vc.values, color=['#00C9A7','#FF6B6B'], edgecolor=BG_COLOR, linewidth=2)
    for bar in bars:
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     str(int(bar.get_height())), ha='center', color=TEXT_COL, fontweight='bold')
    set_plot_style(axes[1], 'Class Counts', 'Threat Status', 'Count')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, '01_class_distribution.png'), dpi=150, facecolor=BG_COLOR)
    plt.close()

    # 2. Department & Remote Work Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG_COLOR)
    dept_vc = df['Department'].value_counts()
    axes[0].bar(dept_vc.index, dept_vc.values, color=PALETTE[:len(dept_vc)], edgecolor=BG_COLOR)
    set_plot_style(axes[0], 'Department Distribution', 'Department', 'Count')
    
    rw = df['Remote_Work'].value_counts()
    axes[1].pie(rw.values, labels=rw.index, colors=['#6C63FF','#FFD93D'], autopct='%1.1f%%', startangle=90,
                wedgeprops={'edgecolor': BG_COLOR, 'linewidth': 3}, textprops={'color': TEXT_COL})
    axes[1].set_title('Remote Work Distribution', color=TEXT_COL, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, '02_dept_remote.png'), dpi=150, facecolor=BG_COLOR)
    plt.close()

    # 3. Privilege Level & Behavior Risk Score
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG_COLOR)
    pl = df['Privilege_Level'].value_counts()
    axes[0].bar(pl.index, pl.values, color=['#A855F7','#3B82F6','#00C9A7'], edgecolor=BG_COLOR)
    set_plot_style(axes[0], 'Privilege Level Distribution', 'Privilege Level', 'Count')
    
    for status, color, label in [(0,'#00C9A7','Normal'), (1,'#FF6B6B','Threat')]:
        data = df[df['Threat_Status']==status]['Behavior_Risk_Score'].dropna()
        axes[1].hist(data, bins=15, color=color, alpha=0.7, label=label, edgecolor=BG_COLOR)
    axes[1].legend(facecolor=CARD_BG, edgecolor='#333355', labelcolor=TEXT_COL)
    set_plot_style(axes[1], 'Behavior Risk Score by Class', 'Score', 'Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, '03_privilege_risk.png'), dpi=150, facecolor=BG_COLOR)
    plt.close()

    # 4. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(BG_COLOR)
    num_df = df.select_dtypes(include=np.number).dropna()
    corr = num_df.corr()
    sns.heatmap(corr, cmap='RdBu', annot=True, fmt='.2f', linewidths=0.5, linecolor='#0D0D1A',
                annot_kws={'size': 8, 'color': TEXT_COL}, ax=ax)
    ax.set_title('Feature Correlation Heatmap', color=TEXT_COL, fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, '04_correlation_heatmap.png'), dpi=150, facecolor=BG_COLOR)
    plt.close()

    # ── STEP 6: Feature Engineering ──
    print("Engineering features...")
    df_fe = df_cleaned.copy()
    
    le_dept = LabelEncoder()
    le_priv = LabelEncoder()
    df_fe['Department_enc'] = le_dept.fit_transform(df_fe['Department'])
    df_fe['Remote_Work_enc'] = (df_fe['Remote_Work'] == 'Yes').astype(int)
    df_fe['After_Hours_enc'] = (df_fe['After_Hours_Login'] == 'Yes').astype(int)
    df_fe['VPN_Usage_enc'] = (df_fe['VPN_Usage'] == 'Yes').astype(int)
    df_fe['Privilege_Level_enc'] = le_priv.fit_transform(df_fe['Privilege_Level'])
    
    # Custom engineered features
    df_fe['Activity_Score'] = (df_fe['Daily_Login_Count'] +
                               df_fe['USB_Device_Usage'] +
                               df_fe['Sensitive_File_Access'])
    df_fe['Security_Risk_Index'] = (df_fe['Behavior_Risk_Score'] +
                                    df_fe['Failed_Login_Attempts'] +
                                    df_fe['Previous_Warnings'])
    
    feature_cols = [
        'Department_enc', 'Years_of_Experience', 'Remote_Work_enc',
        'Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
        'Sensitive_File_Access', 'Confidential_File_Downloads',
        'After_Hours_enc', 'VPN_Usage_enc', 'Email_Attachments_Sent',
        'External_Website_Visits', 'Privilege_Level_enc',
        'Previous_Warnings', 'Behavior_Risk_Score',
        'Activity_Score', 'Security_Risk_Index'
    ]
    
    X = df_fe[feature_cols]
    y = df_fe['Threat_Status']
    
    # Safety net: fill any remaining NaNs in feature matrix with 0
    X = X.fillna(0)
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)
    
    # ── STEP 8: Train-Test Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # ── STEP 9: Handle Class Imbalance using SMOTE ──
    print("Balancing classes using SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    
    # ── STEP 10: Train Multiple Models & STEP 11: Hyperparameter Tuning ──
    print("Training models and hyperparameter tuning...")
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'KNN': KNeighborsClassifier(),
        'SVM': SVC(probability=True, random_state=42),
        'Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Extra Trees': ExtraTreesClassifier(random_state=42),
    }
    
    # GridSearchCV parameter grids
    grid_params = {
        'Random Forest': {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]},
        'Decision Tree': {'max_depth': [None, 3, 5, 10], 'min_samples_split': [2, 5]},
        'Gradient Boosting': {'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1]},
    }
    
    results = {}
    trained_models = {}
    best_model_name = None
    best_f1 = -1
    
    for name, model in models.items():
        t0 = time.time()
        if name in grid_params:
            gs = GridSearchCV(model, grid_params[name], cv=3, scoring='f1', n_jobs=-1)
            gs.fit(X_train_sm, y_train_sm)
            clf = gs.best_estimator_
        else:
            clf = model
            clf.fit(X_train_sm, y_train_sm)
        train_time = time.time() - t0
        
        t1 = time.time()
        y_pred = clf.predict(X_test)
        pred_time = time.time() - t1
        y_prob = clf.predict_proba(X_test)[:, 1]
        
        cv_scores = cross_val_score(clf, X_scaled, y, cv=5, scoring='accuracy')
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'ROC-AUC': auc,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std(),
            'Train Time': train_time,
            'Predict Time': pred_time
        }
        trained_models[name] = clf
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            
    print(f"Best Model: {best_model_name} (F1 Score: {best_f1:.4f})")
    
    # ── STEP 16: Save Best Model ──
    print(f"Saving best model to models/best_model.pkl...")
    best_model_bundle = {
        'model': trained_models[best_model_name],
        'scaler': scaler,
        'le_dept': le_dept,
        'le_priv': le_priv,
        'feature_cols': feature_cols,
        'model_name': best_model_name
    }
    joblib.dump(best_model_bundle, os.path.join(MODELS_DIR, 'best_model.pkl'))
    print("Model training, plot generation, and serialization complete!")

if __name__ == '__main__':
    main()
