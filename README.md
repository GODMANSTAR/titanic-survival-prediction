# Titanic Survival Predictor

A small Streamlit app that uses a trained model to estimate Titanic passenger survival from passenger class, age, and sex.

## Run locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the app from this folder:

```bash
streamlit run app.py
```

The app expects the trained model file `titanic_model (1).pkl` in this folder.

## Project files

- `app.py` — interactive Streamlit predictor
- `titanic_model (1).pkl` — trained model used by the app
- `Data science.ipynb` — model development notebook
