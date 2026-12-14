"""Lab 04 - MLP on TF-IDF features (bag of words).

Run from the project root:
    python -m src.train_mlp                       # 5 seeds (default)
    python -m src.train_mlp --seeds 3 --hidden 64

Writes results/neural/mlp_report.txt, mlp_metrics.json, mlp_training.png.
Compare with the RNN afterwards:  python -m src.compare_neural
"""
import argparse

from src.neural import DEVICE, MLP_DEFAULTS as D, Log, fit_mlp, print_table, run_experiment, save, score_mlp

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--hidden", type=int, default=D["hidden"])
ap.add_argument("--dropout", type=float, default=D["dropout"])
ap.add_argument("--lr", type=float, default=D["lr"])
ap.add_argument("--weight-decay", type=float, default=D["weight_decay"])
ap.add_argument("--batch", type=int, default=D["batch"])
ap.add_argument("--patience", type=int, default=D["patience"])
ap.add_argument("--max-epochs", type=int, default=D["max_epochs"])
args = ap.parse_args()
say = Log()

say(f"device: {DEVICE}   seeds: {args.seeds}")
say(f"MLP: TF-IDF (word unigrams + bigrams) -> {args.hidden} ReLU (dropout {args.dropout}) -> 1")
say(f"AdamW lr {args.lr}, weight decay {args.weight_decay}, batch {args.batch}, "
    f"early stopping patience {args.patience} (max {args.max_epochs} epochs)")


cfg = {k: v for k, v in vars(args).items() if k != "seeds"}
fit = lambda X, y, seed: fit_mlp(X, y, seed, cfg)


results, histories, epochs_used = run_experiment("MLP", fit, score_mlp, args.seeds, say)
print_table({"MLP": results}, say)
save("MLP", results, histories, epochs_used, vars(args), say)
