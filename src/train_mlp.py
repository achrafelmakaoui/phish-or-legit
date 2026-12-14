"""Lab 04 - MLP vs logistic regression, on the same data, the same split and the same TF-IDF features.

Run from the project root:
    python -m src.train_mlp                 # 5 seeds (default)
    python -m src.train_mlp --seeds 3 --hidden 64

Trains on (1) the synthetic training split and (2) synthetic + real SMS (the extension), tests on the synthetic
test split and the real test split.  Neural networks vary from run to run, so each MLP is trained with several
seeds and reported as mean ± std.

Writes results/neural/mlp_report.txt, mlp_metrics.json, mlp_training.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.neural import DEVICE, MLP, metrics, predict_proba, sparse_batches, summarise, train, val_split
from src.pipeline import REAL_PATH, load_data, load_real, make_pipeline, split

POLICY_T = 0.35            # threshold chosen for logistic regression (see README)
OUT = Path("results/neural")
OUT.mkdir(parents=True, exist_ok=True)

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

_lines = []


def say(s=""):
    print(s)
    _lines.append(str(s))


# ------------------------------------------------------------------ data (same splits as evaluate.py)
Xs_tr, Xs_te, ys_tr, ys_te = split(load_data())
train_sets = {"synthetic": (Xs_tr.reset_index(drop=True), ys_tr.to_numpy())}
test_sets = {"synthetic test": (Xs_te, ys_te.to_numpy())}
if Path(REAL_PATH).exists():
    Xr_tr, Xr_te, yr_tr, yr_te = split(load_real())
    train_sets["synthetic + real"] = (pd.concat([Xs_tr, Xr_tr], ignore_index=True),
                                      np.concatenate([ys_tr, yr_tr]))
    test_sets["real test"] = (Xr_te, yr_te.to_numpy())

say(f"device: {DEVICE}   seeds: {args.seeds}   MLP: TF-IDF -> {args.hidden} ReLU (dropout {args.dropout}) -> 1")
say(f"AdamW lr {args.lr}, weight decay {args.weight_decay}, batch {args.batch}, "
    f"early stopping patience {args.patience} (max {args.max_epochs} epochs)")


def tfidf():
    """Exactly the same TF-IDF settings as the logistic regression pipeline, unfitted."""
    return clone(make_pipeline("lr").named_steps["tfidf"])


def fit_mlp(X, y, seed):
    """Early stopping on a validation part of the TRAINING data, then retrain on all of it."""
    fit_idx, val_idx = val_split(X, y, seed)
    vec = tfidf().fit(X.iloc[fit_idx])
    parts = {"fit": (vec.transform(X.iloc[fit_idx]), y[fit_idx]), "val": (vec.transform(X.iloc[val_idx]), y[val_idx])}
    d = len(vec.vocabulary_)
    _, best_epoch, history = train(
        lambda: MLP(d, args.hidden, args.dropout),
        lambda part, shuffle, rng: sparse_batches(*parts[part], args.batch, shuffle, rng),
        len(fit_idx), len(val_idx), max_epochs=args.max_epochs, patience=args.patience,
        lr=args.lr, weight_decay=args.weight_decay, seed=seed)

    vec = tfidf().fit(X)                                    # refit on 100 % of the training data
    Xall = vec.transform(X)
    model, _, _ = train(
        lambda: MLP(len(vec.vocabulary_), args.hidden, args.dropout),
        lambda part, shuffle, rng: sparse_batches(Xall, y, args.batch, shuffle, rng),
        len(y), epochs=best_epoch, lr=args.lr, weight_decay=args.weight_decay, seed=seed)
    return model, vec, best_epoch, history


def score(model, vec, X):
    rng = np.random.default_rng(0)
    return predict_proba(model, sparse_batches(vec.transform(X), np.zeros(len(X)), 512, False, rng))


# ------------------------------------------------------------------ experiments
results, histories, epochs_used = {}, {}, {}
for tn, (X, y) in train_sets.items():
    say(f"\n=== training on {tn}: {len(y)} messages ({int(y.sum())} phishing) ===")
    lr_pipe = make_pipeline("lr").fit(X, y)
    for sn, (Xt, yt) in test_sets.items():
        s = lr_pipe.predict_proba(Xt)[:, 1]
        results[("Logistic regression", tn, sn)] = {"@0.5": metrics(yt, s, 0.5), f"@{POLICY_T}": metrics(yt, s, POLICY_T)}

    runs = {sn: {"@0.5": [], f"@{POLICY_T}": []} for sn in test_sets}
    epochs_used[tn] = []
    for seed in range(args.seeds):
        model, vec, best_epoch, history = fit_mlp(X, y, seed)
        epochs_used[tn].append(best_epoch)
        if seed == 0:
            histories[tn] = history
        line = f"  seed {seed}: {best_epoch:3d} epochs"
        for sn, (Xt, yt) in test_sets.items():
            s = score(model, vec, Xt)
            runs[sn]["@0.5"].append(metrics(yt, s, 0.5))
            runs[sn][f"@{POLICY_T}"].append(metrics(yt, s, POLICY_T))
            line += f" | {sn}: F1 {runs[sn]['@0.5'][-1]['f1']:.3f}"
        say(line)
    for sn in test_sets:
        results[("MLP", tn, sn)] = {k: summarise(v) for k, v in runs[sn].items()}

# ------------------------------------------------------------------ table


def cell(v, k):
    return f"{v[k][0]:.3f}±{v[k][1]:.3f}" if isinstance(v[k], tuple) else f"{v[k]:.3f}      "


say("\n" + "=" * 118)
say("RESULTS  (MLP = mean ± std over seeds; logistic regression is deterministic)")
say("=" * 118)
hdr = f"{'model':20s} {'trained on':17s} {'tested on':15s} {'P@0.5':12s} {'R@0.5':12s} {'F1@0.5':12s} " \
      f"{'R@' + str(POLICY_T):12s} {'F1@' + str(POLICY_T):12s} {'PR-AUC':12s} {'Brier':12s}"
say(hdr)
order = lambda kv: (list(train_sets).index(kv[0][1]), list(test_sets).index(kv[0][2]), kv[0][0] == "MLP")
for (m, tn, sn), r in sorted(results.items(), key=order):
    a, b = r["@0.5"], r[f"@{POLICY_T}"]
    say(f"{m:20s} {tn:17s} {sn:15s} {cell(a, 'precision')} {cell(a, 'recall')} {cell(a, 'f1')} "
        f"{cell(b, 'recall')} {cell(b, 'f1')} {cell(a, 'pr_auc')} {cell(a, 'brier')}")
for tn, e in epochs_used.items():
    say(f"epochs chosen by early stopping ({tn}): {e}")

# ------------------------------------------------------------------ figure: learning curves of seed 0
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, ax = plt.subplots(1, len(histories), figsize=(6.2 * len(histories), 4), squeeze=False)
    for a, (tn, h) in zip(ax[0], histories.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        a.plot(ep, h["train_loss"], color="#2a78d6", lw=2, label="training loss")
        a.plot(ep, h["val_loss"], color="#eb6834", lw=2, label="validation loss")
        best = int(np.argmin(h["val_loss"])) + 1
        a.axvline(best, color="#52514e", ls="--", lw=1)
        a.annotate(f"best epoch {best}", (best, max(h["val_loss"])), textcoords="offset points", xytext=(5, -10),
                   color="#52514e", fontsize=8)
        a.set_title(f"MLP trained on {tn} (seed 0)", fontsize=10, fontweight="bold")
        a.set_xlabel("epoch")
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        a.set_ylabel("binary cross-entropy")
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "mlp_training.png", dpi=140)
    say(f"\nsaved {OUT / 'mlp_training.png'}")
except ImportError:
    pass

json.dump({f"{m} | {tn} -> {sn}": r for (m, tn, sn), r in results.items()} | {"config": vars(args),
          "epochs": epochs_used}, open(OUT / "mlp_metrics.json", "w"), indent=2, default=float)
(OUT / "mlp_report.txt").write_text("\n".join(_lines), encoding="utf-8")
print(f"saved {OUT / 'mlp_report.txt'} and {OUT / 'mlp_metrics.json'}")
