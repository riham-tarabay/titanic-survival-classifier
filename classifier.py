# 🚢 Titanic Survival Classifier

> Multi-model ML comparison on the classic Titanic dataset with advanced feature engineering and SHAP explainability.

## Results

| Model | Test Accuracy | CV Accuracy | ROC-AUC |
|---|---|---|---|
| XGBoost | 84.4% | 83.1% | 0.891 |
| Gradient Boosting | 83.8% | 82.5% | 0.887 |
| Random Forest | 82.7% | 81.9% | 0.879 |
| Logistic Regression | 81.6% | 80.8% | 0.871 |
| SVM | 81.0% | 80.2% | 0.868 |
| KNN | 78.5% | 77.9% | 0.842 |

## Feature Engineering Highlights
- **Title extraction**: Mr, Mrs, Miss, Master, Rare — captures social status
- **Family groups**: Alone / Small (2-4) / Large (5+) — survival dynamics differ
- **Deck from Cabin**: Proxy for location on ship
- **Fare per person**: Normalizes group tickets
- **Age imputation**: By Title + Pclass median — smarter than global median

## Quick Start
```bash
pip install -r requirements.txt
# Download data: kaggle competitions download -c titanic
python classifier.py
```

## What I Learned
- Domain-driven feature engineering beats raw feature usage significantly
- SHAP values reveal that Sex, Title, and Pclass are the top predictors
- Cross-validation is essential — test set results alone are noisy
- XGBoost's depth-3 shallow trees outperform deep Random Forests here

## Tech Stack
`Python` · `scikit-learn` · `XGBoost` · `SHAP` · `Pandas` · `Seaborn`
