# How to Run the Credit Scoring Project

## Fastest Method — Google Colab

1. Open `notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb`.
2. Upload it to Google Colab.
3. Choose **Runtime → Run all**.
4. All packages, data loading, training, metrics, graphs, model saving and demo prediction are handled by the notebook.

## Local Method — VS Code / Terminal

### Windows

```bash
cd CodeAlpha_CreditScoringModel
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

### Linux / macOS

```bash
cd CodeAlpha_CreditScoringModel
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

## Test the code

```bash
pytest -q
```

## Command-line prediction

After training:

```bash
python -m src.predict sample_input.json
```
