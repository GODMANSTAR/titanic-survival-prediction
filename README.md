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

## Machine learning model

The project uses **Logistic Regression** (`sklearn.linear_model.LogisticRegression`). The notebook reports **79.89% accuracy** on its test split (`model.score(test_x, test_y)`). This is the score on that split; results may differ on other data.

## Project files

- `app.py` — interactive Streamlit predictor
- `titanic_model (1).pkl` — trained model used by the app
- `Data science.ipynb` — model development notebook
