import os , warnings ,sys 
import mlflow
import pandas as pd
import numpy as np
import boto3   
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import ElasticNet
from urllib.parse import urlparse
from mlflow.models import infer_signature
import mlflow.sklearn

import logging
logger = logging.getLogger(__name__)

def eval_metrics (actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    return mae, mse, r2

if __name__ == "__main__": 

    url= "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    try:
        data=pd.read_csv(url, sep=';')
        logger.info("Data loaded successfully")
    except Exception as e:
        logger.exception(f"Error loading data: {e}")
        sys.exit(1)
    train,test = train_test_split(data, test_size=0.2, random_state=42)
    train_x = train.drop(["quality"], axis=1)
    train_y = train["quality"]  
    test_x = test.drop(["quality"], axis=1)
    test_y = test["quality"]
    alfa = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    with mlflow.start_run() as run:
        lr = ElasticNet(alpha=alfa, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)
        predicted_qualities = lr.predict(test_x)
        (mae, mse, r2) = eval_metrics(test_y, predicted_qualities)
        print("ElasticNet model (alpha=%f, l1_ratio=%f):" % (alfa, l1_ratio))
        print("  Mean Absolute Error: %s" % mae)
        print("  Mean Squared Error: %s" % mse)
        print("  R2 Score: %s" % r2)
        mlflow.log_param("alpha", alfa)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)

        #for remote aws server
        remote_uri=""
        mlflow.set_tracking_uri(remote_uri)
        tracking_url_type=urlparse(mlflow.get_tracking_uri()).scheme
        if tracking_url_type != "file":
            mlflow.sklearn.log_model(
                lr, "model",
                registered_model_name="ElasticNetWineQualityModel"
            )
        else:
            mlflow.sklearn.log_model(lr, "model")
