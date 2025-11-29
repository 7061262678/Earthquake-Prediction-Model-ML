\# Earthquake Prediction Model (ML)



!\[Python](https://img.shields.io/badge/Python-3.10+-blue)

!\[ML](https://img.shields.io/badge/ML-RandomForest%20%7C%20LogReg%20%7C%20SVM-brightgreen)

!\[Pandas](https://img.shields.io/badge/Powered%20by-Pandas%20%7C%20NumPy-orange)

!\[sklearn](https://img.shields.io/badge/Modeling-scikit--learn-yellow)

!\[Status](https://img.shields.io/badge/Status-Completed-success)

!\[License](https://img.shields.io/badge/License-MIT-informational)

!\[Fast Learner](https://img.shields.io/badge/Badge-Fast%20Learner-purple)

!\[AI Builder](https://img.shields.io/badge/Badge-AI%20Builder-red)

!\[DSA](https://img.shields.io/badge/Strength-DSA%20Practitioner-lightgrey)



A machine learning project to predict the likelihood of an earthquake event using synthetic seismic and regional risk data.  

The project trains three models:



\- Random Forest

\- Logistic Regression

\- SVM



It evaluates them on accuracy, precision, recall, and F1-score and selects the best model.



---



\## 🔧 Tech Stack



\- Python (NumPy, Pandas)

\- scikit-learn

\- joblib

\- Power BI (for external visualization, optional)



---



\## 📁 Project Structure



```text

Earthquake-Prediction-Model-ML

│  README.md

│  LICENSE

│  requirements.txt

│  .gitignore

├─ data

│   └─ earthquake\_data.csv

├─ models

│   ├─ randomforest\_model.pkl

│   ├─ logisticregression\_model.pkl

│   ├─ svm\_model.pkl

│   ├─ metrics.json

│   └─ best\_model\_name.txt

├─ src

│   ├─ generate\_data.py

│   ├─ train\_models.py

│   └─ predict.py

└─ notebooks

&nbsp;   └─ (optional EDA notebook)



