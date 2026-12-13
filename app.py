import streamlit as st

from heart_ml import FEATURES, predict_single, train_and_evaluate

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤", layout="wide")

st.title("Heart Disease Prediction")
st.caption(
    "Uses all 4 UCI processed heart disease datasets (Cleveland, Hungarian, Switzerland, VA). "
    "Target is binary: 0 = no disease, 1 = disease (original values 1-4)."
)


@st.cache_resource(show_spinner="Training models...")
def load_models():
    return train_and_evaluate()


bundle = load_models()
models = bundle["models"]
metrics = bundle["metrics"]

st.subheader("Model Comparison")
display_metrics = metrics.copy()
for col in display_metrics.columns:
    display_metrics[col] = (display_metrics[col] * 100).round(2)
st.dataframe(display_metrics, use_container_width=True)

st.subheader("Predict")
with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", min_value=1, max_value=120, value=54)
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        cp = st.selectbox(
            "Chest Pain Type",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Typical angina",
                2: "Atypical angina",
                3: "Non-anginal pain",
                4: "Asymptomatic",
            }[x],
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=130)
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=700, value=246)

    with c2:
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "True" if x == 1 else "False",
        )
        restecg = st.selectbox(
            "Resting ECG",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "Normal",
                1: "ST-T wave abnormality",
                2: "Left ventricular hypertrophy",
            }[x],
        )
        thalach = st.number_input("Max Heart Rate Achieved", min_value=40, max_value=250, value=150)
        exang = st.selectbox(
            "Exercise Induced Angina",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    with c3:
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox(
            "Slope of Peak Exercise ST",
            options=[1, 2, 3],
            format_func=lambda x: {1: "Upsloping", 2: "Flat", 3: "Downsloping"}[x],
        )
        ca = st.selectbox("Major Vessels Colored (0-3)", options=[0, 1, 2, 3], index=0)
        thal = st.selectbox(
            "Thal",
            options=[3, 6, 7],
            format_func=lambda x: {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}[x],
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    results = predict_single(models, input_data)

    cols = st.columns(len(results))
    for col, (_, row) in zip(cols, results.iterrows()):
        label = "Disease" if row["Prediction"] == 1 else "No Disease"
        prob = row["Disease Probability"]
        prob_text = f"{prob * 100:.1f}% disease probability" if prob is not None else "Probability unavailable"
        col.metric(row["Model"], label, prob_text)

    st.dataframe(
        results.assign(
            Prediction=results["Prediction"].map({0: "No Disease", 1: "Disease"}),
            **{"Disease Probability (%)": (results["Disease Probability"] * 100).round(2)},
        )[["Model", "Prediction", "Disease Probability (%)"]],
        use_container_width=True,
        hide_index=True,
    )

with st.expander("About"):
    st.write(
        """
- **Models**: Random Forest, KNN, Naive Bayes (GaussianNB)
- **Data**: All four UCI processed datasets combined
- **Preprocessing**: Missing `?` values imputed; categorical features one-hot encoded; numeric features scaled for KNN
- **Evaluation**: Stratified 80/20 train-test split, cached for fast predictions
        """
    )
