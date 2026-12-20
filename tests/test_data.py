import pandas as pd

from io import BytesIO
from unittest.mock import Mock
from train import read_data, split_data


def test_read_data(monkeypatch):
    s3 = Mock()

    s3.get_object.return_value = {
        "Body": BytesIO(b"listing_id,price\n1,100\n2,150\n")
    }

    monkeypatch.setattr("train.boto3.client", Mock(return_value=s3))

    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    df = read_data()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert df["price"].tolist() == [100, 150]

    s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )


def test_split_data(df):
    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(df)

    train_ids = set(df.loc[X_train.index, "listing_id"])
    test_ids = set(df.loc[X_test.index, "listing_id"])

    assert len(train_ids & test_ids) == 0
    assert "price" not in X_train.columns
