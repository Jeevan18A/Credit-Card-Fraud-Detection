# IoT Intrusion Detection using Machine Learning

A prototype machine learning pipeline for detecting intrusions in IoT network traffic, built using a publicly available dataset and featuring explainability and easy deployment.

---

##  Dataset

- **Name:** IoT Intrusion Detection Dataset  
- **Source:** Kaggle — Subhajournal's IoT Intrusion Detection dataset  
- **Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/subhajournal/iotintrusion/data)  
- **Details:** Contains ~1,191,264 records and 47 features per instance, labeled for intrusion analysis :contentReference[oaicite:0]{index=0}.

---

##  Project Overview

This project implements a machine learning pipeline to detect anomalous or malicious activity in IoT network traffic. It includes:

- Comprehensive **data preprocessing**
- Feature engineering
- Model training using scalable classifiers
- Model evaluation with standard metrics
- Optional explainability (SHAP)
- Option to deploy as a REST API via FastAPI or visualize with Streamlit

---

##  Model & Pipeline (Template)

```python
# 1. Load dataset
df = pd.read_csv('path/to/iotintrusion.csv')

# 2. Preprocess & feature engineering
#    - Handle missing values, encode categorical features
#    - Normalize continuous features
#    - Optionally engineer domain-specific features (e.g., traffic rate)

# 3. Train/Test split
X = df.drop('Label', axis=1)
y = df['Label']
X_train, X_valid, y_train, y_valid = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# 4. Train Model (example: LightGBM / XGBoost)
model = XGBClassifier(...).fit(X_train, y_train)

# 5. Evaluate
preds = model.predict(X_valid)
proba = model.predict_proba(X_valid)[:, 1]
roc_auc = roc_auc_score(y_valid, proba)
print(classification_report(y_valid, preds))

# 6. (Optional) SHAP for explainability
explainer = shap.TreeExplainer(model)
shap.summary_plot(explainer.shap_values(X_valid), X_valid)
