# CardiaSense

CardiaSense estimates the chance that a patient has a narrowed heart artery, using 13 results from a clinical check-up and heart tests. It shows which results pushed the estimate up or down.

It is a learning project, **not a medical tool**.

![The CardiaSense web page showing an estimate and the results behind it](docs/screenshot.png)

## The story

I built CardiaSense in college as a Jupyter notebook. Coming back to it, I checked the data against the original [UCI Cleveland heart disease study](https://archive.ics.uci.edu/dataset/45/heart+disease) and found that the popular copy I had used was wrong in ways that changed the meaning of my results.

| Problem | Effect | Fix |
|---|---|---|
| The answer column was reversed: `1` meant *no* disease | Conclusions about who was sick were backwards | Flip it when loading |
| Chest pain, ECG, slope and thallium codes differ from the UCI description | Categories were read as the wrong thing | Label them by what they contain |
| `ca = 4` and `thal = 0` are placeholders for "unknown" | Missing values were treated as real results | Treat as missing and fill inside the model |
| One patient appears twice | The same person could be in training and testing | Remove the duplicate |
| KNN's setting was chosen using the test data | Its score looked better than it was | Choose settings with cross-validation on training data |

How the reversal shows up: the original study has 164 patients without disease and 139 with it. This copy marks 165 as `1`. After removing the duplicate, 164 are marked `1` and 138 are marked `0`.

The raw `heart-disease.csv` is left unchanged. All repairs are in [`cardiasense/data.py`](cardiasense/data.py), and tests guard them.

## Results

302 patients. Settings are chosen on training data only.

| Model | Repeated cross-validation AUC | Test accuracy | Test AUC | Sick patients found | Healthy patients wrongly flagged |
|---|---|---|---|---|---|
| **Logistic regression** | **0.915 ± 0.024** | **85.2%** | **0.926** | **23 of 28** | **4 of 33** |
| K-nearest neighbours | 0.890 ± 0.034 | 78.7% | 0.915 | 20 of 28 | 5 of 33 |
| Random forest | 0.909 ± 0.033 | 78.7% | 0.889 | 20 of 28 | 5 of 33 |

AUC measures how well a model ranks sick patients above healthy ones (1.0 is perfect, 0.5 is guessing). The test set has only 61 patients, so one split can swing by several points. Logistic regression and random forest are close; logistic regression is used because it is also easy to explain.

The notebook uses a simpler setup, so its numbers differ a little.

## Optimising the model

I compared nine setups on the same repeated cross-validation (5 folds, 10 repeats). Lower log loss means the percentages shown to the user are more accurate.

| Setup | AUC | Log loss |
|---|---|---|
| Logistic regression, tuned for ranking (before) | 0.912 | 0.389 |
| **Logistic regression, tuned for log loss (used)** | **0.913** | **0.375** |
| Elastic net | 0.913 | 0.378 |
| L1 penalty | 0.905 | 0.394 |
| Support vector machine | 0.911 | 0.377 |
| Naive Bayes | 0.903 | 0.401 |
| Extra trees | 0.898 | 0.429 |
| Boosted trees | 0.899 | 0.401 |
| Blend of logistic regression, SVM and trees | 0.914 | 0.378 |

The gain is in how accurate the percentages are (about 4% lower log loss). Ranking and accuracy are essentially unchanged, and more complex models did not help. With 302 patients, more data is what would improve this. Reproduce with `python -m cardiasense.experiments`.

## Run it

Needs Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Interactive API documentation is at `/docs`.

| Command | What it does |
|---|---|
| `pip install -r requirements-dev.txt` | Adds test and notebook tools |
| `pytest` | Runs the tests |
| `python -m cardiasense.model` | Reproduces the results table (takes a few minutes) |

## API

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d '{
  "age": 62, "sex": 1, "cp": 0, "trestbps": 150, "chol": 270, "fbs": 0,
  "restecg": 1, "thalach": 125, "exang": 1, "oldpeak": 2.0, "slope": 1,
  "ca": 1, "thal": 2
}'
```

The reply holds `probability` (0 to 1) and `reasons`, the five results that moved it most. `ca` and `thal` can be left out if unknown. Values outside the range seen in training are rejected. The app does not save or log what you enter.

## Deploy free on Render

1. Sign in at [render.com](https://render.com) with GitHub.
2. Choose **New**, then **Blueprint**, and pick this repository.
3. Confirm. Render reads [`render.yaml`](render.yaml) and builds the app.

Free services sleep when unused, so the first visit after a break is slow.

## Project layout

```
cardiasense/       data repairs, model training and explanations
app/               web server and the single web page
tests/             checks for the data repairs and the API
*.ipynb            the original analysis, corrected
heart-disease.csv  raw data, unchanged
```

## Limits

- 302 patients from one US clinic in the 1980s. That is very little data.
- Every patient had been referred for heart testing, so the estimates do not apply to the general public.
- Several inputs need hospital tests, so this is not a home screening tool.
- The model has not been tested on patients from anywhere else.
- "What moved this estimate" describes the model, not the cause of anyone's illness.

If you have chest pain or other worrying symptoms, contact a doctor or emergency services.

## Data

[Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), UCI Machine Learning Repository, by Janosi, Steinbrunn, Pfisterer and Detrano.
