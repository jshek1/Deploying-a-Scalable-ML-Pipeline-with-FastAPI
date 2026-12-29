# Deploying a Scalable ML Pipeline with FastAPI
The goal of this project is to predict if someone makes over $50K a year based on the Census Income data. I also wanted to see how the trained model can be used through an API instead of just running the model by itself.

# Environment Set up (pip or conda)
For this project I used Python 3.10.13 with a virtual environment.

```bash
python3 -m venv fastapi
source fastapi/bin/activate
pip install -r requirements.txt
pip install flake8
```

## Repositories
https://github.com/jshek1/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

I set up GitHub Actions to check for Flake8 errors and run the unit tests when I push changes to GitHub.

# Data
There are 32,561 records in the dataset. The data was already formatted without extra spaces so I did not have to make that change. I kept the original records and split the data 80/20 using stratification due to the difference in size between the two income groups.

Data source: https://archive.ics.uci.edu/ml/datasets/census+income

# Model
I used Random Forest Classifier for this project. One reason I went with this model is that I did not have to scale the numerical features.

To train the model and save the files:

```bash
python train_model.py
```

The results I got from the test data:

| Metric | Score |
|---|---:|
| Precision | 0.7353 |
| Recall | 0.6378 |
| F1 | 0.6831 |

Recall is something I would want to improve since the model is missing around 36% of the actual over $50K group. I also checked 101 slices of the data to see where the model did better or worse.

The individual results are in slice_output.txt and I went into more detail about the model in model_card.md.

## Unit Testing
I created three tests for the metrics, model training and inference. All three passed during local testing.

```bash
pytest test_ml.py -v
```

I also checked all the Python files for Flake8 violations.

```bash
flake8 $(git ls-files '*.py') --count --max-complexity=10 --max-line-length=127 --statistics
```

# API Creation
I used FastAPI with a GET request for the welcome message and a POST request to make a prediction using the saved model.

Start the server:

```bash
uvicorn main:app --reload
```

With the server running, open another terminal and activate the same environment before running:

```bash
python local_api.py
```

Both requests returned a status code of 200 and the prediction I got back from the sample data was <=50K.

# Screenshots
- [Unit Testing](screenshots/unit_test.png)
- [Local API](screenshots/local_api.png)
- [Continuous Integration](screenshots/continuous_integration.png)