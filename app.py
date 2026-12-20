
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.title("Мониторинг предсказаний Airbnb")

base_file = st.file_uploader("Базовая выборка", type="csv", key="base")
new_file = st.file_uploader("Новая выборка", type="csv", key="new")

base = pd.read_csv(base_file if base_file is not None else "examples/baseline.csv")
new = pd.read_csv(new_file if new_file is not None else "examples/new.csv")

if "prediction" not in base.columns or "prediction" not in new.columns:
    st.error("В CSV должен быть столбец prediction")
    st.stop()

base = pd.to_numeric(base["prediction"], errors="coerce").dropna()
new = pd.to_numeric(new["prediction"], errors="coerce").dropna()

base = base[np.isfinite(base)]
new = new[np.isfinite(new)]

if base.empty or new.empty:
    st.error("Нет корректных предсказаний")
    st.stop()

st.header("Статистика")

stats = pd.DataFrame({
    "Базовая выборка": base.describe(),
    "Новая выборка": new.describe()
})

st.dataframe(stats.round(2))

df = pd.DataFrame({
    "Цена": pd.concat([base, new], ignore_index=True),
    "Выборка": ["Базовая"] * len(base) + ["Новая"] * len(new)
})

st.header("Распределение предсказаний")

fig = px.histogram(
    df,
    x="Цена",
    color="Выборка",
    nbins=30,
    histnorm="probability density",
    barmode="overlay",
    opacity=0.5
)

st.plotly_chart(fig)

st.header("Сравнение выборок")

fig = px.box(df, x="Выборка", y="Цена")

st.plotly_chart(fig)