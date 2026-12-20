import os
import pandas as pd

from train import read_data, split_data, make_pipe

df = read_data()

X_train, X_test, y_train, y_test = split_data(df)

pipe = make_pipe()
pipe.fit(X_train, y_train)

pred = pd.DataFrame({
    "snapshot_date": df.loc[X_test.index, "snapshot_date"].values,
    "prediction": pipe.predict(X_test)
})

old_date = pred["snapshot_date"].min()
new_date = pred["snapshot_date"].max()

base = pred[pred["snapshot_date"] == old_date]
new = pred[pred["snapshot_date"] == new_date]

os.makedirs("examples", exist_ok=True)

base.to_csv("examples/baseline.csv", index=False)
new.to_csv("examples/new.csv", index=False)

print("Baseline:", old_date, len(base))
print("New:", new_date, len(new))
