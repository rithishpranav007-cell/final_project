# AI-Based Employee Insider Threat Detection Using Machine Learning

## 🛡️ Project Overview

This project implements a **Binary Classification Machine Learning system** to detect potential insider threats among employees based on their behavioral and system activity patterns. Built as a complete end-to-end ML pipeline with a professional Streamlit web application.

---

## 🎯 Problem Statement

Insider threats pose one of the most significant cybersecurity risks to organizations. Unlike external attacks, insiders have legitimate access to systems and data, making detection difficult. This project leverages machine learning to analyze employee behavioral patterns and flag employees who may be potential insider threats before they cause damage.

---

## 📌 Objectives

- Analyze employee behavioral and system usage data
- Build and compare multiple ML classification models
- Achieve high precision in identifying insider threats
- Provide an interactive web interface for real-time predictions
- Deliver actionable risk recommendations

---

## 🗂️ Dataset Description

| Property      | Value                          |
|---------------|--------------------------------|
| File          | employee_threat_dataset_100_rows.csv |
| Total Rows    | 100                            |
| Total Columns | 16                             |
| Target Column | Threat_Status                  |
| Classes       | 0 = Normal, 1 = Insider Threat |

---

## 📋 Feature Description

| Feature                    | Type        | Description                                      |
|---------------------------|-------------|--------------------------------------------------|
| Department                | Categorical | Employee's department (IT, HR, Finance, etc.)    |
| Years_of_Experience       | Numerical   | Years of work experience                         |
| Remote_Work               | Categorical | Whether the employee works remotely (Yes/No)     |
| Daily_Login_Count         | Numerical   | Number of daily system logins                    |
| Failed_Login_Attempts     | Numerical   | Number of failed login attempts                  |
| USB_Device_Usage          | Numerical   | USB device usage count                           |
| Sensitive_File_Access     | Numerical   | Number of sensitive files accessed               |
| Confidential_File_Downloads| Numerical  | Number of confidential file downloads            |
| After_Hours_Login         | Categorical | Login activity outside working hours (Yes/No)    |
| VPN_Usage                 | Categorical | VPN usage status (Yes/No)                        |
| Email_Attachments_Sent    | Numerical   | Number of email attachments sent                 |
| External_Website_Visits   | Numerical   | Count of external website visits                 |
| Privilege_Level           | Categorical | System access privilege (Low/Medium/High)        |
| Previous_Warnings         | Numerical   | Number of HR warnings received                   |
| Behavior_Risk_Score       | Numerical   | Composite behavioral risk score                  |
| Threat_Status             | Target      | 0 = Normal Employee, 1 = Potential Insider Threat|

---

## 🔬 Machine Learning Pipeline

```
Raw Data → Data Cleaning → EDA → Outlier Detection → Feature Engineering
    → Feature Selection → Train-Test Split → SMOTE → Model Training
        → Hyperparameter Tuning → Cross Validation → Evaluation → Deployment
```

---

## 🤖 Algorithms Used

| Algorithm              | Type          |
|------------------------|---------------|
| Logistic Regression    | Linear        |
| Decision Tree          | Tree-Based    |
| Random Forest          | Ensemble      |
| K-Nearest Neighbors    | Instance-Based|
| Support Vector Machine | Kernel-Based  |
| Naive Bayes            | Probabilistic |
| Gradient Boosting      | Ensemble      |
| Extra Trees Classifier | Ensemble      |

---

## 📊 Model Performance

> Results are generated dynamically after running the notebook. Check the Streamlit app's **Model Performance** page for detailed metrics.

---

## 📁 Project Structure

```
Employee_Insider_Threat_Detection/
├── dataset/
│   └── employee_threat_dataset_100_rows.csv
├── notebooks/
│   └── employee_threat_analysis.ipynb
├── models/
│   └── best_model.pkl
├── images/           ← EDA visualizations (auto-generated)
├── app.py            ← Streamlit Web Application
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook (Training)
```bash
cd notebooks
jupyter notebook employee_threat_analysis.ipynb
```
> Run all cells to train models and save `best_model.pkl`

### 3. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 🌟 Key Features of Streamlit App

- 🏠 **Home** — Project overview and quick stats
- 📊 **Dataset Overview** — Data exploration with statistics
- 📈 **EDA** — Interactive visualizations
- 🏆 **Model Performance** — Comparison of all 8 models
- 🔮 **Prediction** — Real-time threat prediction with risk meter
- ℹ️ **About** — Project information

---

## 🔮 Future Enhancements

1. **Real-time Data Integration** — Connect to SIEM systems for live monitoring
2. **Deep Learning Models** — Implement LSTM for time-series behavioral analysis
3. **Anomaly Detection** — Add unsupervised learning for zero-day threat detection
4. **Alert System** — Email/SMS notifications for flagged employees
5. **Dashboard Analytics** — Organization-wide threat analytics dashboard
6. **API Development** — REST API for enterprise system integration
7. **Explainable AI** — SHAP/LIME integration for model interpretability
8. **Multi-tenant Support** — Support for multiple organizations

---

## ✅ Conclusion

This project demonstrates a complete ML pipeline for insider threat detection, achieving high classification accuracy on employee behavioral data. The combination of robust feature engineering, ensemble methods, and SMOTE-based class balancing ensures reliable predictions. The professional Streamlit interface makes it deployment-ready for cybersecurity teams.

---

## 👨‍💻 Technologies Used

`Python` `Scikit-learn` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Streamlit` `Plotly` `Joblib` `SMOTE`

---

*Project developed for B.Tech Information Technology — Final Year Project*
