"""Lab 04 - RNN (bidirectional LSTM) reading the message word by word, in order.

Run from the project root:
    python -m src.train_rnn                       # bidirectional LSTM, 5 seeds (default)
    python -m src.train_rnn --cell gru            # or a GRU, or --cell rnn for a plain RNN

Same data, splits, normalisation and training protocol as the MLP (see src/neural.py); only the model and its
input change: instead of a TF-IDF vector, each message is a sequence of word ids.

Writes results/neural/rnn_report.txt, rnn_metrics.json, rnn_training.png.
Compare with the MLP afterwards:  python -m src.compare_neural
"""
import argparse

import numpy as np

from src.neural import (DEVICE, Log, RNNClassifier, Vocab, predict_proba, print_table, run_experiment, save,
                        seq_batches, train, val_split)

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--cell", choices=["lstm", "gru", "rnn"], default="lstm")
ap.add_argument("--emb", type=int, default=64, help="word embedding size")
ap.add_argument("--hidden", type=int, default=64, help="recurrent units per direction")
ap.add_argument("--dropout", type=float, default=0.5)
ap.add_argument("--max-len", type=int, default=64, help="words kept per message")
ap.add_argument("--min-freq", type=int, default=2, help="minimum word count to enter the vocabulary")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--max-epochs", type=int, default=100)
args = ap.parse_args()
say = Log()

say(f"device: {DEVICE}   seeds: {args.seeds}")
say(f"RNN: words -> embedding {args.emb} -> bidirectional {args.cell.upper()} {args.hidden}x2 "
    f"(dropout {args.dropout}) -> 1   | max {args.max_len} words, vocabulary min frequency {args.min_freq}")
say(f"AdamW lr {args.lr}, weight decay {args.weight_decay}, batch {args.batch}, "
    f"early stopping patience {args.patience} (max {args.max_epochs} epochs)")


def make(vocab):
    return lambda: RNNClassifier(len(vocab), args.emb, args.hidden, args.cell, True, args.dropout)


def fit(X, y, seed):
    """Early stopping on a validation part of the TRAINING data, then retrain on all of it."""
    fit_idx, val_idx = val_split(y, seed)
    vocab = Vocab(X.iloc[fit_idx], args.min_freq)
    enc = lambda texts: [vocab.encode(t, args.max_len) for t in texts]
    parts = {"fit": (enc(X.iloc[fit_idx]), y[fit_idx]), "val": (enc(X.iloc[val_idx]), y[val_idx])}
    _, best_epoch, history = train(
        make(vocab), lambda part, shuffle, rng: seq_batches(*parts[part], args.batch, shuffle, rng),
        max_epochs=args.max_epochs, patience=args.patience, lr=args.lr, weight_decay=args.weight_decay, seed=seed)

    vocab = Vocab(X, args.min_freq)                             # rebuild on 100 % of the training data
    seqs = [vocab.encode(t, args.max_len) for t in X]
    model, _, _ = train(
        make(vocab), lambda part, shuffle, rng: seq_batches(seqs, y, args.batch, shuffle, rng),
        epochs=best_epoch, lr=args.lr, weight_decay=args.weight_decay, seed=seed)
    return (model, vocab), best_epoch, history


def score(bundle, X):
    model, vocab = bundle
    seqs = [vocab.encode(t, args.max_len) for t in X]
    return predict_proba(model, seq_batches(seqs, np.zeros(len(seqs)), 512, False, np.random.default_rng(0)))


results, histories, epochs_used = run_experiment("RNN", fit, score, args.seeds, say)
print_table({"RNN": results}, say)
save("RNN", results, histories, epochs_used, vars(args), say)
