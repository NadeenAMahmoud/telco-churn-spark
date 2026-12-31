"""Searches four random forest settings: python3 src/tune_random_forest.py"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit

from preprocessing import feature_stages, load_data, split_data, start_spark

spark = start_spark("ChurnTuning")
train, test = split_data(load_data(spark))

rf = RandomForestClassifier(seed=42)
grid = ParamGridBuilder().addGrid(rf.numTrees, [10, 50]).addGrid(rf.maxDepth, [5, 10]).build()
auc = BinaryClassificationEvaluator()

search = TrainValidationSplit(estimator=Pipeline(stages=feature_stages() + [rf]), estimatorParamMaps=grid,
                              evaluator=auc, trainRatio=0.8, seed=42)
model = search.fit(train)

for params, score in zip(grid, model.validationMetrics):
    print(f"trees {params[rf.numTrees]:<3} depth {params[rf.maxDepth]:<3} validation AUC {score:.4f}")
best = model.bestModel.stages[-1]
print(f"Best: {best.getNumTrees} trees, depth {best.getMaxDepth()}, test AUC {auc.evaluate(model.transform(test)):.4f}")

spark.stop()
