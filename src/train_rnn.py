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

from src.neural import DEVICE, RNN_DEFAULTS as D, Log, fit_rnn, print_table, run_experiment, save, score_rnn

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--cell", choices=["lstm", "gru", "rnn"], default=D["cell"])
ap.add_argument("--emb", type=int, default=D["emb"], help="word embedding size")
ap.add_argument("--hidden", type=int, default=D["hidden"], help="recurrent units per direction")
ap.add_argument("--dropout", type=float, default=D["dropout"])
ap.add_argument("--max-len", type=int, default=D["max_len"], help="words kept per message")
ap.add_argument("--min-freq", type=int, default=D["min_freq"], help="minimum word count to enter the vocabulary")
ap.add_argument("--lr", type=float, default=D["lr"])
ap.add_argument("--weight-decay", type=float, default=D["weight_decay"])
ap.add_argument("--batch", type=int, default=D["batch"])
ap.add_argument("--patience", type=int, default=D["patience"])
ap.add_argument("--max-epochs", type=int, default=D["max_epochs"])
args = ap.parse_args()
say = Log()

say(f"device: {DEVICE}   seeds: {args.seeds}")
say(f"RNN: words -> embedding {args.emb} -> bidirectional {args.cell.upper()} {args.hidden}x2 "
    f"(dropout {args.dropout}) -> 1   | max {args.max_len} words, vocabulary min frequency {args.min_freq}")
say(f"AdamW lr {args.lr}, weight decay {args.weight_decay}, batch {args.batch}, "
    f"early stopping patience {args.patience} (max {args.max_epochs} epochs)")


cfg = {k: v for k, v in vars(args).items() if k != "seeds"}
fit = lambda X, y, seed: fit_rnn(X, y, seed, cfg)


results, histories, epochs_used = run_experiment("RNN", fit, score_rnn, args.seeds, say)
print_table({"RNN": results}, say)
save("RNN", results, histories, epochs_used, vars(args), say)
