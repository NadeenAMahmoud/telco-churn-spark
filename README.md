# Customer Churn Prediction with Spark ML

Predicts which telecom customers are likely to leave, using a Spark ML pipeline. The project compares three classifiers, searches random forest settings and ranks the columns that matter most.

## How it works

| File | Role |
|---|---|
| `src/preprocessing.py` | cleans the data, encodes 16 categorical columns, joins them with 3 numeric ones |
| `src/compare_models.py` | decision tree, random forest and logistic regression on the same split |
| `src/tune_random_forest.py` | four settings compared on a validation split |
| `src/feature_importance.py` | importance per original column |

The encoders are fitted on the training data only. One-hot encoding turns one column into several features, so their importance scores are added up before ranking.

## Run

Needs Java 11 or 17 and Python 3.8 to 3.11.

```bash
pip install -r requirements.txt
bash download_data.sh
python3 src/compare_models.py
python3 src/tune_random_forest.py
python3 src/feature_importance.py
```

## Data

The IBM Telco Customer Churn dataset: 7,043 customers, 1,869 of whom left. Eleven new customers have no total charge and are dropped, which leaves 7,032 rows, split 80/20.

## Results

Measured on 1,342 test customers:

| Model | Accuracy | F1 (weighted) | AUC |
|---|---|---|---|
| Always "No" | 0.736 | | |
| Decision tree | 0.789 | 0.779 | 0.805 |
| Random forest | 0.800 | 0.781 | 0.853 |
| Logistic regression | 0.804 | 0.798 | 0.856 |

- Logistic regression did best, by a small margin on a single split.
- Most customers stay, so accuracy alone says little: always answering "No" already gives 0.736.
- Tuning picked 10 trees of depth 5 and reached a test AUC of 0.849, no better than the default forest.

![Ten most important columns](results/feature_importance.png)

How long the customer has stayed and the contract type matter most. Importance shows what the model uses, not what causes people to leave.

The full output is in `results`.

## Testing

```bash
python3 tests/test_pipeline.py
```

The test uses made-up rows to check the cleaning step and that importance goes to the right column. All three scripts were also run on the full dataset.
