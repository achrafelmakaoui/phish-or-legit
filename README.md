# Phish or Legit?

A small web app that classifies a short text message as **phishing-style** or **legitimate**, shows the score,
lets you move the decision threshold, and explains which words pushed the decision.

> This tool supports a human decision and does not block messages by itself. The data is synthetic.

Lab 04, Master SDIA, ENSET Mohammedia. Author: Achraf El Makaoui.

**Live app:** _add the Streamlit Cloud URL here after deployment_

---

## What the app does

- Text box and **Classify** button: predicted class and classifier score
- **Threshold slider** (default 0.35) that changes the decision live
- **Explanation**: words highlighted in red (push toward phishing) and green (push toward legit), plus two tables of
  the features that increased and decreased the score (contribution = TF-IDF value × weight)
- **8 example messages** from the test splits, including messages the model gets wrong
- **Classifier selector**: logistic regression, Naive Bayes, and an extension model trained on synthetic + real SMS
- **Precision / recall vs threshold** plot, computed by 5-fold cross-validation on the training data

## How it works

```
message ─► normalise (URLs → urltok, $ amounts → moneytok, numbers → numtok)
        ─► TF-IDF (word unigrams + bigrams)
        ─► classifier (logistic regression or Naive Bayes) ─► score in [0, 1]
        ─► score ≥ threshold ? "phishing" : "legit"
```

The data is split **before** any fitting (stratified, seed 42, 75 / 25). TF-IDF and the classifier live in a single
scikit-learn `Pipeline` fitted on the training part only, so nothing from the test set leaks into training.

## Results

Synthetic test set: 500 messages, 100 of them phishing. Threshold 0.5 unless stated.

| Classifier | Precision | Recall | F1 | Brier |
|---|---|---|---|---|
| Naive Bayes | 0.611 | 0.800 | 0.693 | 0.104 |
| Logistic regression | 0.747 | 0.710 | 0.728 | 0.071 |
| Naive Bayes + sigmoid calibration | 0.694 | 0.750 | 0.721 | 0.086 |
| Logistic regression + char n-grams | 0.777 | 0.730 | 0.753 | 0.064 |
| **Logistic regression, threshold 0.35** | **0.672** | **0.800** | **0.731** | |

A model that always answers "legit" is 80 % accurate and catches no phishing at all, which is why precision and recall
are reported instead of accuracy.

**Threshold policy.** Messages scoring ≥ 0.35 are flagged for human review. We favour recall because a missed phishing
message is costlier than a reviewer checking a legitimate one. The threshold was chosen by 5-fold cross-validation on
the training data, not on the test set.

### Extension: synthetic vs real data

Exploring the synthetic data (`src/explore_data.py`) showed it uses only 272 distinct words. So we tested the model on
real SMS (Mishra & Soni, 2022). Logistic regression, threshold 0.5:

| Trained on | F1 on synthetic test | F1 on real test |
|---|---|---|
| Synthetic | 0.728 | 0.047 |
| Real | 0.441 | 0.959 |
| Synthetic + real | 0.695 | 0.950 |

- Generating more synthetic data barely helps: going from 2,000 to 20,000 messages raises F1 by only 0.03.
- A model trained on synthetic data alone almost never catches real smishing, because 64 % of the words in real
  messages never appear in the synthetic data.
- The combined model works on both. At threshold 0.35 it reaches F1 0.773 on the synthetic test and 0.972 on the real
  test.

![Learning curves and cross-dataset results](results/compare/compare.png)

## Project structure

```
app.py                      Streamlit application
requirements.txt
data/
  make_data.py              generates the synthetic dataset -> messages.csv
  messages.csv              2,000 synthetic messages (20 % phishing, fictional brands)
  real/
    Dataset_5971.csv        real SMS dataset, phone numbers masked
    anonymise.py            masks phone numbers (already applied)
src/
  pipeline.py               preprocessing, data loading, split, models, explanations
  evaluate.py               main evaluation: metrics, threshold trade-off, misclassified messages
  explore_data.py           exploratory analysis of messages.csv
  compare_datasets.py       learning curves and synthetic vs real experiments
results/                    outputs of the scripts above (metrics, figures, reports)
```

## How to run

Requires Python 3.10 or newer. Run every command from the project root.

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python data/make_data.py` | regenerate `data/messages.csv` (seeded, always the same) |
| `python -m src.evaluate` | main results → `results/metrics.json`, `failures.txt`, `phish_results.png` |
| `python -m src.explore_data` | data exploration → `results/eda/` |
| `python -m src.compare_datasets` | synthetic vs real experiments → `results/compare/` |
| `streamlit run app.py` | start the app at http://localhost:8501 |

Use `python -m src.<script>`, not `python src/<script>.py`, otherwise Python cannot find the `src` package.

If PowerShell refuses to activate the environment, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

## Data

- **Synthetic** (`data/messages.csv`): generated by `data/make_data.py` from sentence fragments with fictional brands.
  Every fragment can appear in both classes, so a perfect score is impossible by design.
- **Real** (`data/real/Dataset_5971.csv`): S. Mishra and D. Soni (2022), *SMS Phishing Dataset for Machine Learning
  and Pattern Recognition*, Mendeley Data, [doi:10.17632/f45bkkt8pr.1](https://doi.org/10.17632/f45bkkt8pr.1),
  licensed CC BY 4.0. We use *smishing* as phishing and *ham* as legit, drop *spam* (spam is not phishing), remove
  duplicates, and use the text only. Phone numbers were masked with `data/real/anonymise.py`.

## Limits and ethics

- The synthetic data is small and repetitive; performance on real traffic would be lower.
- The real smishing messages are mostly older UK prize and premium-rate scams, and the real legit messages are casual
  chat, so the real-data scores are optimistic for modern bank or parcel scams.
- Phone numbers in the real data are masked, but some first names may remain in the messages.
- Both error types matter: false positives affect legitimate senders, false negatives affect victims.
- Once the important words are known, an attacker can avoid them, so the model needs regular retraining.
- The tool flags messages for a human; it never blocks or deletes anything by itself.
