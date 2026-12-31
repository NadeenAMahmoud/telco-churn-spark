import os

from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "telco_churn.csv")

CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
               "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def start_spark(name):
    spark = SparkSession.builder.appName(name).config("spark.driver.memory", "4g").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_data(spark, path=DATA):
    df = spark.read.csv(path, header=True, inferSchema=True)
    # New customers have a blank TotalCharges
    total = when(col("TotalCharges") == " ", None).otherwise(col("TotalCharges")).cast("double")
    return df.withColumn("TotalCharges", total).dropna(subset=["TotalCharges"])


def split_data(df):
    return df.randomSplit([0.8, 0.2], seed=42)


def feature_stages():
    stages = []
    for c in CATEGORICAL:
        stages.append(StringIndexer(inputCol=c, outputCol=c + "Index"))
        stages.append(OneHotEncoder(inputCols=[c + "Index"], outputCols=[c + "Vec"]))
    stages.append(StringIndexer(inputCol="Churn", outputCol="label"))
    stages.append(VectorAssembler(inputCols=[c + "Vec" for c in CATEGORICAL] + NUMERIC, outputCol="features"))
    return stages
