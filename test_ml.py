import pytest
# TODO: add necessary import
from ml.model import compute_model_metrics, train_model, inference
from sklearn.ensemble import RandomForestClassifier

# TODO: implement the first test. Change the function name and input as needed


def test_compute_model_metrics():
    """
    Test if precision, recall and F1 return the expected values.
    """

    y = [1, 1, 1, 0, 0]
    preds = [1, 0, 0, 1, 0]

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(1 / 3)
    assert fbeta == pytest.approx(0.4)

# TODO: implement the second test. Change the function name and input as needed


def test_train_model():
    """
    Test if training returns a fitted Random Forest Classifier.
    """

    X_train = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y_train = [0, 0, 1, 1]

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")

# TODO: implement the third test. Change the function name and input as needed
# TODO: implement the third test. Change the function name and input as needed


def test_inference():
    """
    Test if inference returns the correct number of binary predictions.
    """

    X_train = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y_train = [0, 0, 1, 1]
    model = train_model(X_train, y_train)

    X_test = [[1, 3], [4, 6]]
    preds = inference(model, X_test)

    assert preds.shape == (2,)
    assert set(preds).issubset({0, 1})
