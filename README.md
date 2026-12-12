# Symptom Prediction Flask Demo

A small Flask app that predicts a label from a written symptom description using the `Symptom2Disease.csv` dataset.

## Requirements

- Python 3.10 or newer
- The saved model file `disease_model.pkl` in the project folder
- For training when the model file is absent, `Symptom2Disease.csv` in the project folder or in `Disease_prediction/`

## Setup on Windows PowerShell

Run these commands from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

If PowerShell blocks virtual-environment activation, run the commands using the environment's Python executable directly instead.

## Start the app

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to see the welcome page, then choose **Start exploring** to open the predictor. You can also visit [http://127.0.0.1:5000/predict](http://127.0.0.1:5000/predict) directly. The app loads `disease_model.pkl` when it starts. If the model is absent, it trains and saves a model using the CSV dataset.

## Project files

```text
app.py
disease_model.pkl
requirements.txt
Disease_prediction/
  Symptom2Disease.csv
templates/
  index.html
```

For deployment, include `disease_model.pkl` in the deployed project root. If relying on startup training instead, include the CSV; it must contain `label` and `text` columns.

## Disclaimer

This is an educational demonstration, not a medical diagnostic tool. Consult a qualified healthcare professional about health concerns.
