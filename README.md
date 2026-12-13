# Heart Disease Prediction (Streamlit)

Streamlit app for heart disease prediction using 3 ML algorithms on the combined UCI processed heart disease datasets.

## Dataset
- `processed.cleveland.data`
- `processed.hungarian.data`
- `processed.switzerland.data`
- `processed.va.data`

Target is binary: `0` = no disease, `1-4` = disease.

## Models
- Random Forest
- KNN
- Naive Bayes (GaussianNB)

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app trains models once with `st.cache_resource`, then serves fast predictions.
