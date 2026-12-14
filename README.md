# Phish or Legit?

A small web app that classifies a short text message as **phishing-style** or **legitimate** with two neural
networks, an **MLP** and an **RNN**, shows each model's score and decision, and explains which words pushed it.

> This tool supports a human decision and does not block messages by itself. The data is synthetic.

Lab 04, Master SDIA, ENSET Mohammedia. Author: Achraf El Makaoui.

**Live app:** _add the Streamlit Cloud URL here after deployment_

---

## What the app does (`app.py`)

- **Model selector**: MLP or RNN, trained on synthetic data or on synthetic + real SMS (extension)
- Text box and **Classify** button: predicted class and score, plus a **second opinion** from the other model
- **Threshold slider**: each model starts at its own threshold, chosen on validation data (the highest threshold
  that still catches 80 % of phishing)
- **Explanation by occlusion**: each word is removed in turn and the message re-scored; words that pushed toward
  phishing are shown in red, toward legit in green, with two tables (increased / decreased the score)
- **"Does word order matter?"**: the same words reversed and shuffled, scored by both models
- **10 example messages** from the test sets, including messages both models miss and messages where they disagree
- **Precision / recall vs threshold** plot on validation data, and the test-set results of the selected model

The first version of the lab (TF-IDF + logistic regression / Naive Bayes) is still available as
`streamlit run app_baseline.py`.

## MLP vs RNN

| | MLP | RNN |
|---|---|---|
| Input | TF-IDF vector: which words appear (+ pairs of neighbouring words) | sequence of word ids, in order |
| Architecture | 128 hidden neurons (ReLU, dropout 0.5) → 1 | embedding 64 → bidirectional LSTM 64×2 → 1 |
| Word order | not seen | read word by word, both directions |

Same protocol for both (`src/neural.py`): same splits and text normalisation; 20 % of the training data held out for
early stopping, then retraining on 100 % for the chosen number of epochs; 5 seeds, reported as mean ± std.

| Trained on → tested on | MLP F1 @0.5 | RNN F1 @0.5 | MLP PR-AUC | RNN PR-AUC |
|---|---|---|---|---|
| synthetic → synthetic test | 0.736 ± 0.010 | 0.761 ± 0.010 | 0.833 ± 0.005 | 0.827 ± 0.012 |
| synthetic → real test | 0.075 ± 0.006 | 0.094 ± 0.044 | 0.102 ± 0.004 | 0.155 ± 0.041 |
| synthetic + real → synthetic test | 0.748 ± 0.007 | 0.733 ± 0.025 | 0.836 ± 0.002 | 0.817 ± 0.021 |
| synthetic + real → real test | 0.969 ± 0.002 | 0.955 ± 0.014 | 0.994 ± 0.000 | 0.988 ± 0.003 |

- **Word order does not help here**: PR-AUC (threshold-free) is the same on the synthetic test. The RNN's higher F1
  at 0.5 comes from higher scores (more recall at the same threshold), not from better separation.
- **The MLP is more stable** (2 to 10 times smaller ±) and slightly better on real SMS.
- **The data matters more than the architecture**: trained on synthetic data only, both models fail on real SMS
  (a random guess would reach a PR-AUC of about 0.09).

![MLP vs RNN](results/neural/comparison.png)

---

## Baseline (first part of the lab)

### How it works

```
message ─► normalise (URLs → urltok, $ amounts → moneytok, numbers → numtok)
        ─► TF-IDF (word unigrams + bigrams)
        ─► classifier (logistic regression or Naive Bayes) ─► score in [0, 1]
        ─► score ≥ threshold ? "phishing" : "legit"
```

The data is split **before** any fitting (stratified, seed 42, 75 / 25). TF-IDF and the classifier live in a single
scikit-learn `Pipeline` fitted on the training part only, so nothing from the test set leaks into training.

### Results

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

#### Extension: synthetic vs real data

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
app.py                      Streamlit app: MLP vs RNN
app_baseline.py             first version of the app: logistic regression / Naive Bayes
requirements.txt
data/
  make_data.py              generates the synthetic dataset -> messages.csv
  messages.csv              2,000 synthetic messages (20 % phishing, fictional brands)
  real/
    Dataset_5971.csv        real SMS dataset, phone numbers masked
    anonymise.py            masks phone numbers (already applied)
models/                     trained MLP and RNN used by the app + example messages
src/
  pipeline.py               preprocessing, data loading, split, baseline models
  neural.py                 MLP, RNN, training protocol, metrics, explanation by occlusion
  train_mlp.py              MLP experiment (5 seeds)
  train_rnn.py              RNN experiment (5 seeds)
  compare_neural.py         MLP vs RNN table and charts
  export_models.py          trains the models used by the app -> models/
  evaluate.py               baseline evaluation (logistic regression / Naive Bayes)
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
| `python -m src.train_mlp` | MLP experiment, 5 seeds → `results/neural/mlp_*` |
| `python -m src.train_rnn` | RNN experiment, 5 seeds → `results/neural/rnn_*` |
| `python -m src.compare_neural` | MLP vs RNN table and charts → `results/neural/comparison*` |
| `python -m src.export_models` | train the 4 models used by the app → `models/` |
| `streamlit run app.py` | start the app at http://localhost:8501 |
| `streamlit run app_baseline.py` | first version of the app (logistic regression / Naive Bayes) |
| `python data/make_data.py` | regenerate `data/messages.csv` (seeded, always the same) |
| `python -m src.evaluate` | baseline results → `results/metrics.json`, `failures.txt`, `phish_results.png` |
| `python -m src.explore_data` | data exploration → `results/eda/` |
| `python -m src.compare_datasets` | synthetic vs real experiments → `results/compare/` |

`requirements.txt` installs the CPU build of PyTorch, which is enough for these small models. The scripts use a GPU
automatically if a CUDA build of PyTorch is installed.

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
