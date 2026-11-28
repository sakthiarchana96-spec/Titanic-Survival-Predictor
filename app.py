import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("Titanic Survival Predictor")

st.write(
    "An educational Machine Learning model "
    "trained using the Titanic passenger dataset."
)

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Sex", ["female", "male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare Paid", 0, 500, 30)

if st.button("Predict Survival"):

    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(row)[0]

        chance = model.predict_proba(row)[0][1]

        st.metric(
            "Estimated Chance of Survival",
            f"{chance:.0%}"
        )

        if prediction == 1:
            st.success("The model predicts survival.")
        else:
            st.warning("The model predicts non-survival.")

    except FileNotFoundError:
        st.error("Model file is missing. Please check model.joblib.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption(
    "Educational project using the historical Titanic dataset. "
    "This is a learning exercise, not advice."
)