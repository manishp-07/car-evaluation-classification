# Car Evaluation - Multi-Class Classification Project
INTERN ID - CITS4366

Multi-class classification model predicting a car's overall acceptability (`unacc`, `acc`, `good`, `vgood`) from 6 categorical attributes describing price and technical characteristics.

## Dataset
- Source: UCI Car Evaluation dataset, 1,728 rows, 6 categorical features
- No missing values
- Target has 4 imbalanced classes (~70% `unacc`, <4% each for `good`/`vgood`)

## Approach
1. Exploratory Data Analysis - class distribution, feature distributions, safety vs. acceptability crosstab
2. Preprocessing - ordinal encoding (features have a natural order, e.g. low < med < high < vhigh)
3. Trained and compared 3 models: Decision Tree, Random Forest, SVM
4. Hyperparameter tuning via GridSearchCV, optimized for macro F1 (to avoid ignoring rare classes)
5. Evaluation via accuracy, macro F1, weighted F1, confusion matrix

## Results

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| **Decision Tree** | 99.1% | 97.6% | 99.1% |
| Random Forest | 98.8% | 95.3% | 98.8% |
| SVM | 95.9% | 93.3% | 96.0% |

Decision Tree performed best - this dataset was originally generated from an explicit rule-based decision model rather than noisy real-world data, so tree-based models can essentially recover the original rules.

## Key Insight
`safety` and `persons` were the strongest predictors. Cars rated `low` safety were never classified as acceptable or better, regardless of other attributes - safety acts as an near-absolute gate in the underlying decision logic.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook car_evaluation_project.ipynb
```
Or open directly in [Google Colab](https://colab.research.google.com) via File → Upload notebook.

## Files
- `car_evaluation_project.ipynb` - full notebook (EDA, modeling, evaluation)
- `requirements.txt` - dependencies
