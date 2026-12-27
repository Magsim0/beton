import streamlit as st
from pathlib import Path
from model import pd, cols, split, fit, predict, forest, features

st.set_page_config(page_title="Прочность бетона", page_icon="🧱")
st.title("Прочность бетона на сжатие")
st.caption("Предварительная оценка для технолога")
train, test = split(pd.read_csv(Path(__file__).with_name("concrete.csv")))
weights = fit(train)
names = ["Цемент", "Доменный шлак", "Зола", "Вода", "Суперпластификатор",
         "Крупный заполнитель", "Мелкий заполнитель", "Возраст"]
example = test.iloc[0]
method = st.radio("Модель", ["Регрессия", "Случайный лес"], horizontal=True)
@st.cache_data
def forest_value(train, x):
    return forest(features(train)[:,1:], train.strength.to_numpy(), features(x)[:,1:])[0]
st.write("Начальные значения взяты из отложенного испытания. Измените состав или возраст, чтобы проверить другой вариант.")
with st.form("mix"):
    panels = st.columns(2)
    data = {}
    for i, (key, name) in enumerate(zip(cols,names)):
        with panels[i%2]:
            if key == "age":
                data[key] = st.number_input(name+", сутки", value=int(example[key]), step=1)
            else:
                data[key] = st.number_input(name+", кг/м³", value=float(example[key]), step=0.1)
    run = st.form_submit_button("Рассчитать прочность",type="primary")
if run:
    x = pd.DataFrame([data])
    try:
        value = predict(x,weights)[0] if method == "Регрессия" else forest_value(train,x)
        outside = (x.iloc[0]<train[cols].min()) | (x.iloc[0]>train[cols].max())
        if outside.any():
            st.warning("За пределами обучающих данных — "+", ".join(n for n,b in zip(names,outside) if b))
        if value <= 0:
            st.error("Получена физически неправдоподобная оценка. Проверьте рецептуру.")
        else:
            st.metric("Прогноз",f"{value:.2f} МПа")
            if (x.iloc[0] == example[cols]).all():
                st.write(f"Измерено {example.strength:.2f} МПа. Ошибка {abs(value-example.strength):.2f} МПа.")
    except ValueError as exc:
        st.error(str(exc))
st.caption("Средняя абсолютная ошибка на 201 тестовом примере — 4,69 МПа для регрессии и 3,76 МПа для леса. Это не гарантия точности отдельного прогноза. Не заменяет испытаний.")
