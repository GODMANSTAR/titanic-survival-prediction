import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load("titanic_model (1).pkl")


model = load_model()

st.title("🚢 Titanic Survival Predictor")
st.write("Explore how a passenger's class, age, and sex affect the model's prediction.")
st.divider()

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("Passenger details")
    pclass = st.radio(
        "Passenger class",
        options=[1, 2, 3],
        index=1,
        format_func=lambda value: {
            1: "1. First class",
            2: "2. Second class",
            3: "3. Third class",
        }[value],
        horizontal=True,
        help="Choose one passenger class.",
    )
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    age = st.slider("Age", min_value=0, max_value=80, value=30, help="Adjust the slider to see the prediction update instantly.")

    st.caption("The results recalculate automatically whenever you change a detail.")

gender = 0 if sex == "female" else 1  # matches the LabelEncoder order

# Keep the training column names and order: Pclass, Age, Gender.
features = pd.DataFrame([[pclass, age, gender]], columns=["Pclass", "Age", "Gender"])
survival_probability = float(model.predict_proba(features)[0][1])
prediction = int(model.predict(features)[0])
non_survival_probability = 1 - survival_probability

with right:
    st.subheader("Prediction")
    suffix = {1: "st", 2: "nd", 3: "rd"}[pclass]
    st.markdown(f"**{sex.title()} · age {age} · {pclass}{suffix} class**")

    if prediction == 1:
        st.success("The model predicts this passenger would likely survive.")
    else:
        st.error("The model predicts this passenger would likely not survive.")

    st.metric("Survival probability", f"{survival_probability:.0%}")
    st.progress(survival_probability, text="Estimated chance of survival")

    outcome_a, outcome_b = st.columns(2)
    outcome_a.metric("Survive", f"{survival_probability:.0%}")
    outcome_b.metric("Not survive", f"{non_survival_probability:.0%}")

st.divider()
with st.expander("How to read this result"):
    st.write(
        "This is a prediction from the trained model using only passenger class, age, "
        "and the encoded sex value. It is an estimate based on historical data, "
        "not a guarantee about an individual outcome."
    )
