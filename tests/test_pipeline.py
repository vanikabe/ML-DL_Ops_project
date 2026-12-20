import pickle
import numpy as np

from train import make_pipe, num_cols, cat_cols


def test_pipeline(df):
    X = df[num_cols + cat_cols]
    y = df["price"]

    pipe = make_pipe(n_estimators=5, max_depth=3)
    pipe.fit(X, y)

    X_new = pipe.named_steps["prep"].transform(X)
    pred = pipe.predict(X)

    assert X_new.shape[0] == len(X)
    assert not np.isnan(X_new).any()
    assert len(pred) == len(X)
    assert np.isfinite(pred).all()


def test_save_load(df, tmp_path):
    X = df[num_cols + cat_cols]
    y = df["price"]

    pipe = make_pipe(n_estimators=5, max_depth=3)
    pipe.fit(X, y)

    pred = pipe.predict(X)

    path = tmp_path / "model.pkl"

    with open(path, "wb") as f:
        pickle.dump(pipe, f)

    with open(path, "rb") as f:
        loaded = pickle.load(f)

    pred_loaded = loaded.predict(X)

    assert np.allclose(pred, pred_loaded)
