# 💳 Loan Default Risk Analysis and Prediction

ML-powered credit risk assessment system trained on **150K+ loan records**, comparing Logistic Regression, Random Forest, and XGBoost — achieving **89.48% accuracy** and **0.88 AUC-ROC** with XGBoost.

## 📌 Features
- Full EDA with 10% missing data handling
- Feature engineering + Label encoding
- Three model comparison with metrics
- ROC curve, confusion matrix, and feature importance plots
- Business-ready risk recommendations

## 🛠️ Tech Stack
`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn`

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python loan_default.py
```

## 📊 Results
| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic Regression | ~77% | ~0.75 |
| Random Forest | ~85% | ~0.84 |
| **XGBoost** | **89.48%** | **0.88** |

Top predictors: **Credit Score**, **Loan Amount**, **Interest Rate**, **Debt-to-Income**

## 📁 Structure
```
loan_default_prediction/
├── loan_default.py             # Full ML pipeline
├── loan_default_dashboard.png  # Visualisation output
├── requirements.txt
└── README.md
```

## 👤 Author
**Thokala Yashwanth** — NIT Warangal | thokalayashwanth143@gmail.com
