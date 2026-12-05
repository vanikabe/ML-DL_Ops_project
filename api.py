import pickle
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app):
    with open("models/model.pkl", "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(lifespan=lifespan)


class Data(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(data: Data):
    df = pd.DataFrame([data.model_dump()])
    pred = app.state.model.predict(df)

    return {"price": round(float(pred[0]), 2)}
