import pickle

from fastapi.testclient import TestClient
from train import make_pipe, num_cols, cat_cols
from api import app


def test_predict(df, tmp_path, monkeypatch):
    X = df[num_cols + cat_cols]
    y = df["price"]

    pipe = make_pipe(n_estimators=5, max_depth=3)
    pipe.fit(X, y)

    monkeypatch.chdir(tmp_path)

    path = tmp_path / "models"
    path.mkdir()

    with open(path / "model.pkl", "wb") as f:
        pickle.dump(pipe, f)

    data = X.iloc[0].to_dict()

    with TestClient(app) as client:
        response = client.post("/predict", json=data)

    pred = pipe.predict(X.iloc[[0]])
    price = round(float(pred[0]), 2)

    assert response.status_code == 200
    assert response.json()["price"] == price
