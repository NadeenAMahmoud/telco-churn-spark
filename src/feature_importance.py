"""Ranks the columns used by a random forest: python3 src/feature_importance.py"""
from collections import defaultdict

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier

from preprocessing import CATEGORICAL, NUMERIC, feature_stages, load_data, split_data, start_spark


def column_importance(model, predictions):
    """One-hot encoding turns a column into several features, so their scores are added up per column."""
    scores = model.stages[-1].featureImportances.toArray()
    totals = defaultdict(float)
    for group in predictions.schema["features"].metadata["ml_attr"]["attrs"].values():
        for feature in group:
            column = next(c for c in CATEGORICAL + NUMERIC if feature["name"] == c or feature["name"].startswith(c + "Vec"))
            totals[column] += scores[feature["idx"]]
    return sorted(totals.items(), key=lambda pair: -pair[1])


if __name__ == "__main__":
    spark = start_spark("ChurnImportance")
    train, test = split_data(load_data(spark))
    model = Pipeline(stages=feature_stages() + [RandomForestClassifier(maxDepth=10, seed=42)]).fit(train)
    for column, score in column_importance(model, model.transform(test)):
        print(f"{column:<18} {score:.4f}")
    spark.stop()
