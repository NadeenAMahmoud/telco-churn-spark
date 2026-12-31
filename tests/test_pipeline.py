"""Checks the cleaning and the importance ranking on made-up rows: python3 tests/test_pipeline.py"""
import os
import sys
import tempfile
import unittest

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from feature_importance import column_importance
from preprocessing import CATEGORICAL, NUMERIC, feature_stages, load_data, start_spark


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = start_spark("ChurnTest")
        cls.folder = tempfile.TemporaryDirectory()
        path = os.path.join(cls.folder.name, "sample.csv")
        with open(path, "w") as f:
            f.write(",".join(CATEGORICAL + NUMERIC + ["Churn"]) + "\n")
            for i in range(60):
                # Only the contract decides who leaves
                row = ["ab"[(i // 3) % 2]] * len(CATEGORICAL)
                row[CATEGORICAL.index("Contract")] = ["Month-to-month", "One year", "Two year"][i % 3]
                f.write(",".join(row + ["5", "20.5", " " if i == 0 else "100.5", "Yes" if i % 3 == 0 else "No"]) + "\n")
        cls.df = load_data(cls.spark, path)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()
        cls.folder.cleanup()

    def test_blank_total_is_dropped(self):
        self.assertEqual(self.df.count(), 59)
        self.assertEqual(dict(self.df.dtypes)["TotalCharges"], "double")

    def test_importance_is_given_to_the_right_column(self):
        model = Pipeline(stages=feature_stages() + [RandomForestClassifier(seed=42)]).fit(self.df)
        ranking = column_importance(model, model.transform(self.df))
        self.assertEqual(ranking[0][0], "Contract")
        self.assertAlmostEqual(sum(score for _, score in ranking), 1.0)


if __name__ == "__main__":
    unittest.main()
