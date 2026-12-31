"""Trains three classifiers on the same split: python3 src/compare_models.py"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

from preprocessing import feature_stages, load_data, split_data, start_spark

spark = start_spark("ChurnComparison")
train, test = split_data(load_data(spark))

models = {
    "Decision Tree": DecisionTreeClassifier(seed=42),
    "Random Forest": RandomForestClassifier(seed=42),
    "Logistic Regression": LogisticRegression(),
}
auc = BinaryClassificationEvaluator()
accuracy = MulticlassClassificationEvaluator(metricName="accuracy")
f1 = MulticlassClassificationEvaluator(metricName="f1")

stayed = test.filter("Churn = 'No'").count()
print(f"Train rows: {train.count()}, test rows: {test.count()}")
print(f"{'Always No':<20} accuracy {stayed / test.count():.4f}")
for name, model in models.items():
    predictions = Pipeline(stages=feature_stages() + [model]).fit(train).transform(test)
    print(f"{name:<20} accuracy {accuracy.evaluate(predictions):.4f}  "
          f"F1 {f1.evaluate(predictions):.4f}  AUC {auc.evaluate(predictions):.4f}")

spark.stop()
