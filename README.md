# Customer Churn Prediction & Intelligence Platform

An end-to-end Data Science and Machine Learning project that analyses customer behaviour, predicts customer churn probability, and presents business insights through an interactive Streamlit application.

## 1. Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses historical customer subscription data to explore churn patterns, train a classification model, estimate individual churn probability, and present insights in an interactive dashboard.

## 2. Business Problem

Businesses need to identify customers who may discontinue their subscriptions so that retention teams can investigate and respond appropriately.

The project aims to:
- Identify customers at risk of churning.
- Explore customer and subscription characteristics associated with churn.
- Estimate churn probability for an individual customer.
- Present business and model-performance insights.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn dataset  
**Records:** 7,043  
**Columns in the supplied dataset:** 34  
**Target:** Customer churn (`Churn Label` / `Churn Value`, depending on the modelling data)

The dataset includes customer demographics, services, contract information, payment methods, tenure, monthly charges, total charges, and churn status.

## 4. Technologies

| Area | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine learning | Scikit-learn |
| Model | Random Forest Classifier |
| Application | Streamlit |
| Model persistence | Joblib |
| Development | VS Code, Google Colab |

## 5. Workflow

1. Load and inspect the customer dataset.
2. Clean and prepare the data.
3. Perform exploratory data analysis (EDA).
4. Engineer and select modelling features.
5. Preprocess numerical and categorical columns.
6. Train a Random Forest classification model.
7. Evaluate the model and select a classification threshold.
8. Save the trained model and preprocessing pipeline.
9. Build an interactive Streamlit application.

## 6. Model and Evaluation

**Model:** Random Forest Classifier  
**Task:** Binary classification (churn / no churn)

The application currently displays the following evaluation results. Recheck these against the final saved model and test set before publishing:

| Metric | Displayed result |
|---|---:|
| Accuracy | 75.73% |
| Precision | 52.89% |
| Recall | 78.34% |
| F1 score | 0.6315 |
| ROC-AUC | 0.8532 |

The classification threshold displayed in the application is approximately **0.4661**. The threshold should be calculated using validation data rather than the test set.

## 7. Application Features

### Dashboard overview
- Total and churned customer counts.
- Churn and retention rates.
- Customer distribution charts.
- Summary of customer charges and tenure.

### Customer prediction
- Form for entering customer and subscription details.
- Estimated churn probability.
- Churn classification based on the configured threshold.
- Suggested retention actions.

### Business analytics
- Churn analysis by contract type.
- Churn analysis by payment method.
- Churn patterns by tenure.
- Monthly charges analysis.
- Customer data explorer.

### Model performance
- Accuracy, precision, recall, F1 score, and ROC-AUC.
- Confusion matrix.
- Classification threshold information.

## 8. Repository Structure

```text
Customer Churn Prediction/
├── data/                 # Source dataset (check dataset licence before sharing)
├── models/               # Saved model / preprocessing artefacts
├── notebooks/            # Analysis and model development notebook
├── screenshots/          # Images used in this README
├── src/
│   └── app.py             # Streamlit application
├── visualizations/        # Exported charts generated during EDA
├── .gitignore
├── README.md
└── requirements.txt
```

## 9. Run Locally

### Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

### Create and activate a virtual environment (Windows)

```bash
python -m venv venv
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Start the application

```bash
streamlit run src/app.py
```

If your model file or dataset is stored at a different path, update the corresponding path in the application before running it.

## 10. Screenshots

Add your actual application screenshots to the `screenshots/` folder using these filenames, or change the image paths below to match your filenames.

### Dashboard overview
![Dashboard overview](screenshots/dashboard.png)

### Customer prediction
![Customer prediction](screenshots/prediction.png)

### Business analytics
![Business analytics](screenshots/analytics.png)

### Model performance
![Model performance](screenshots/performance.png)

## 11. Possible Future Improvements

- Compare Random Forest with gradient boosting models.
- Improve precision while maintaining useful churn recall.
- Add SHAP-based model explanations.
- Add customer segmentation.
- Track model performance and data drift.
- Deploy the application to a cloud hosting platform.

## 12. Disclaimer

Predictions are estimates based on historical data. They should support human review and business decision-making, not replace it.

## Author

Data Science portfolio project.
