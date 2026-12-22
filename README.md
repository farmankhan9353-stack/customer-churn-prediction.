# Customer Churn Prediction & Intelligence Platform

An end-to-end Data Science and Machine Learning project that analyses customer behaviour, predicts customer churn probability, and delivers actionable business insights through an interactive Streamlit dashboard.

**Developed by Farman Khan | B.Sc. Data Science**

---

## 1. Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing customers directly affects revenue, customer lifetime value, and long-term business growth.

This project uses the IBM Telco Customer Churn dataset to analyse customer behaviour, identify churn patterns, train a machine learning classification model, and estimate the probability of individual customers leaving a service.

The project combines exploratory data analysis, machine learning, predictive analytics, and business intelligence in one interactive application.

## 2. Business Problem

Businesses need to identify customers who are likely to discontinue their subscriptions so that retention teams can take proactive measures.

The objectives are to:

- Identify customers at risk of churning.
- Understand customer behaviour and subscription patterns.
- Analyse factors associated with customer churn.
- Predict individual customer churn probability.
- Present business insights through an interactive dashboard.

## 3. Dataset

| Attribute         | Details                   |
| ----------------- | ------------------------- |
| Dataset           | IBM Telco Customer Churn  |
| Total Records     | 7,043                     |
| Original Columns  | 34                        |
| Prediction Target | Customer Churn            |
| Target Columns    | Churn Label / Churn Value |

The dataset contains customer demographics, subscribed services, contract information, payment methods, tenure, monthly charges, total charges, and churn information.

## 4. Technologies & Tools

| Category                 | Technologies                |
| ------------------------ | --------------------------- |
| Programming              | Python                      |
| Data Manipulation        | Pandas, NumPy               |
| Data Visualisation       | Matplotlib, Seaborn, Plotly |
| Machine Learning         | Scikit-learn                |
| ML Algorithm             | Random Forest Classifier    |
| Application Development  | Streamlit                   |
| Model Persistence        | Joblib                      |
| Development Environments | Google Colab, VS Code       |

## 5. Project Workflow

1. Dataset loading and inspection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Feature engineering.
5. Numerical and categorical feature preprocessing.
6. Random Forest model development.
7. Model evaluation and threshold selection.
8. Model persistence using Joblib.
9. Interactive dashboard development using Streamlit.

## 6. Model Development & Evaluation

**Algorithm:** Random Forest Classifier
**Problem Type:** Binary Classification
**Target:** Churn / No Churn

The following evaluation metrics are currently displayed by the application:

| Evaluation Metric | Result |
| ----------------- | -----: |
| Accuracy          | 75.73% |
| Precision         | 52.89% |
| Recall            | 78.34% |
| F1 Score          | 0.6315 |
| ROC-AUC           | 0.8532 |

**Classification Threshold:** Approximately 0.4661

The threshold controls how predicted probabilities are converted into churn classifications. These results should be verified against the final saved evaluation results before being treated as the definitive model performance.

## 7. Interactive Application Features

The Streamlit application contains four main sections.

### Dashboard Overview

- Total customer count.
- Churned and retained customer counts.
- Customer churn and retention rates.
- Customer distribution visualisations.
- Customer charges and tenure insights.

### Customer Prediction

- Interactive customer information form.
- Individual churn probability estimation.
- Churn classification using the configured threshold.
- Suggested customer retention actions.

### Business Analytics

- Churn analysis by contract type.
- Churn analysis by payment method.
- Customer tenure analysis.
- Monthly charges analysis.
- Customer data exploration.

### Model Performance

- Accuracy, precision, recall, F1 score, and ROC-AUC.
- Confusion matrix.
- Classification threshold information.
- Model evaluation insights.

## 8. Exploratory Data Analysis Visualisations

The project includes six exported visualisations:

1. Customer churn distribution.
2. Churn by contract type.
3. Churn by payment method.
4. Customer tenure by churn status.
5. Monthly charges distribution.
6. Numerical feature correlation heatmap.

These visualisations help identify customer behaviour patterns and explore factors associated with churn.

## 9. Project Structure

```text
Customer Churn Prediction/
│
├── data/
│   └── customer_dataset
│
├── models/
│   ├── customer_churn_model.pkl
│   └── model_metrics.json
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── screenshots/
│   ├── dashboard.png
│   ├── prediction.png
│   ├── analytics.png
│   └── performance.png
│
├── src/
│   ├── app.py
│   └── styles.css
│
├── visualizations/
│   ├── churn_distribution.png
│   ├── churn_by_contract.png
│   ├── churn_by_payment_method.png
│   ├── churn_by_tenure.png
│   ├── monthly_charges_analysis.png
│   └── correlation_heatmap.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 10. Application Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/dashboard.png)


### Customer Churn Prediction
![Customer Prediction](screenshots/prediction.png)


### Business Analytics
![Business Analytics](screenshots/analytics.png)


### Model Performance
![Model Performance](screenshots/performance.png)


## 11. Installation & Setup

### Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment (Windows)

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit Application

```bash
streamlit run src/app.py
```

The application should open in your browser.

**Note:** Ensure that the trained model and any required data files are available at the paths configured in the application. Check the dataset's redistribution terms before uploading it to a public repository.

## 12. Future Improvements

- Compare Random Forest with XGBoost and other boosting algorithms.
- Improve model precision while maintaining useful recall.
- Implement SHAP for model explainability.
- Introduce customer segmentation.
- Monitor model performance and data drift.
- Deploy the application to a cloud platform.
- Develop a more comprehensive customer retention recommendation system.

## 13. Disclaimer

The predictions generated by this application are estimates based on historical customer data. They are intended to support business analysis and decision-making, not replace human judgement.

---

## Author

**Farman Khan**
B.Sc. Data Science
Aspiring Data Scientist | Machine Learning | Data Analytics

This project was developed as part of my Data Science portfolio to demonstrate practical skills in data analysis, machine learning, predictive modelling, and application development.

**GitHub:** [https://github.com/farmankhan9353-stack/customer-churn-prediction..git](https://github.com/farmankhan9353-stack/customer-churn-prediction..git)
