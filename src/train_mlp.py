"""Lab 04 - MLP on TF-IDF features (bag of words).

Run from the project root:
    python -m src.train_mlp                       # 5 seeds (default)
    python -m src.train_mlp --seeds 3 --hidden 64

Writes results/neural/mlp_report.txt, mlp_metrics.json, mlp_training.png.
Compare with the RNN afterwards:  python -m src.compare_neural
"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.neural import (DEVICE, MLP, Log, predict_proba, print_table, run_experiment, save, sparse_batches,
                        train, val_split)
from src.pipeline import preprocess

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--dropout", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--max-epochs", type=int, default=100)
args = ap.parse_args()
say = Log()

say(f"device: {DEVICE}   seeds: {args.seeds}")
say(f"MLP: TF-IDF (word unigrams + bigrams) -> {args.hidden} ReLU (dropout {args.dropout}) -> 1")
say(f"AdamW lr {args.lr}, weight decay {args.weight_decay}, batch {args.batch}, "
    f"early stopping patience {args.patience} (max {args.max_epochs} epochs)")


def tfidf():
    return TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def fit(X, y, seed):
    """Early stopping on a validation part of the TRAINING data, then retrain on all of it."""
    fit_idx, val_idx = val_split(y, seed)
    vec = tfidf().fit(X.iloc[fit_idx])
    parts = {"fit": (vec.transform(X.iloc[fit_idx]), y[fit_idx]), "val": (vec.transform(X.iloc[val_idx]), y[val_idx])}
    _, best_epoch, history = train(
        lambda: MLP(len(vec.vocabulary_), args.hidden, args.dropout),
        lambda part, shuffle, rng: sparse_batches(*parts[part], args.batch, shuffle, rng),
        max_epochs=args.max_epochs, patience=args.patience, lr=args.lr, weight_decay=args.weight_decay, seed=seed)

    vec = tfidf().fit(X)                                       # refit on 100 % of the training data
    Xall = vec.transform(X)
    model, _, _ = train(
        lambda: MLP(len(vec.vocabulary_), args.hidden, args.dropout),
        lambda part, shuffle, rng: sparse_batches(Xall, y, args.batch, shuffle, rng),
        epochs=best_epoch, lr=args.lr, weight_decay=args.weight_decay, seed=seed)
    return (model, vec), best_epoch, history


def score(bundle, X):
    model, vec = bundle
    return predict_proba(model, sparse_batches(vec.transform(X), np.zeros(len(X)), 512, False,
                                               np.random.default_rng(0)))


results, histories, epochs_used = run_experiment("MLP", fit, score, args.seeds, say)
print_table({"MLP": results}, say)
save("MLP", results, histories, epochs_used, vars(args), say)
