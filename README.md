Naive Bayes (Categorical) - Play Tennis

This workspace contains a small categorical dataset (Play Tennis) and scripts to:

- perform manual Naive Bayes calculations and export an Excel with step-by-step counts (`manual_calc.py`)
- run a simple Streamlit UI that implements the same categorical Naive Bayes classifier (`naive_bayes_app.py`)

Dataset
 - `data/play_tennis.csv` (14 records)

Chosen x_test and y_test (for manual calc and verification)
 - x_test: {Outlook: Sunny, Temperature: Hot, Humidity: High, Wind: Weak}
 - y_test (true label from dataset): No

Files
 - `manual_calc.py`: Loads the CSV, computes priors, likelihoods (no smoothing), raw and normalized posteriors, prints results and writes `manual_calculation.xlsx` with per-label counts and posteriors.
 - `naive_bayes_app.py`: Streamlit app with sidebar controls for the 4 features. Uses the same counting logic as `manual_calc.py`.
 - `requirements.txt`: minimal dependencies.

How to run

1) Install dependencies (prefer a virtualenv):

```bash
python -m pip install -r requirements.txt
```

2) Run manual calculation and generate Excel:

```bash
python manual_calc.py
```

Open `manual_calculation.xlsx` to see label counts, feature counts per label, priors, and posteriors. Verify that for the chosen x_test the normalized posterior with label 'No' or 'Yes' matches the UI.

3) Run the Streamlit UI:

```bash
streamlit run naive_bayes_app.py
```

In the Streamlit sidebar, pick the chosen x_test values (Sunny, Hot, High, Weak) and click Predict. Compare the UI probabilities with the Excel/manual output. They should match exactly because both use the same counting logic and no smoothing.

Notes and caveats
 - The manual calculation intentionally does not use Laplace smoothing so zero counts produce zero posterior; this mirrors a hand-calculation in Excel unless smoothing is explicitly included.
 - If you want smoothing, update both scripts to add Laplace smoothing consistently.
# Naive-Bayes-Machine-Learning