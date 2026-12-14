"""Shared tools for the two neural models (MLP and RNN): data, models, training, metrics, reporting.

Both models follow exactly the same protocol, so their results can be compared:
  1. Same data and splits as the rest of the project: synthetic 1,500 train / 500 test, and (extension)
     synthetic + real SMS.  The test sets are only used for the final scores.
  2. Split the TRAINING data again: 80 % fit / 20 % validation (stratified, seeded).
  3. Train on the 80 %, watch the validation loss after each epoch, keep the best epoch
     (early stopping: stop when it has not improved for `patience` epochs).
  4. Retrain from scratch on 100 % of the training data for exactly that many epochs.
  5. Repeat with several seeds and report mean ± std, because neural networks vary from run to run.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.pipeline import REAL_PATH, load_data, load_real, preprocess, split

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
APP_T = 0.35            # decision threshold used in the app
OUT = Path("results/neural")


# ====================================================================== data
def load_splits():
    """Training sets and test sets used by every neural experiment."""
    Xs_tr, Xs_te, ys_tr, ys_te = split(load_data())
    train_sets = {"synthetic": (Xs_tr.reset_index(drop=True), ys_tr.to_numpy())}
    test_sets = {"synthetic test": (Xs_te.reset_index(drop=True), ys_te.to_numpy())}
    if Path(REAL_PATH).exists():
        Xr_tr, Xr_te, yr_tr, yr_te = split(load_real())
        train_sets["synthetic + real"] = (pd.concat([Xs_tr, Xr_tr], ignore_index=True),
                                          np.concatenate([ys_tr, yr_tr]))
        test_sets["real test"] = (Xr_te.reset_index(drop=True), yr_te.to_numpy())
    return train_sets, test_sets


def val_split(y, seed, size=0.2):
    """Stratified validation split taken from the TRAINING data only."""
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=size, stratify=y, random_state=seed)


# ====================================================================== MLP: bag of words
class MLP(torch.nn.Module):
    """TF-IDF vector -> hidden layer (ReLU + dropout) -> one logit.
    Sees WHICH words are in the message (and pairs of neighbouring words), not their order."""

    def __init__(self, n_features, hidden=128, dropout=0.5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def sparse_batches(X, y, batch_size, shuffle, rng):
    """Mini-batches from a scipy sparse TF-IDF matrix (densified one batch at a time to save memory)."""
    idx = rng.permutation(X.shape[0]) if shuffle else np.arange(X.shape[0])
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        yield (torch.from_numpy(X[b].toarray()).float().to(DEVICE),
               torch.from_numpy(np.asarray(y)[b]).float().to(DEVICE))


# ====================================================================== RNN: sequence of words
def tokenize(text):
    """Same normalisation as the TF-IDF models (URLs -> urltok, $ amounts -> moneytok, numbers -> numtok),
    then split into words, KEEPING THE ORDER."""
    return re.findall(r"\w+", preprocess(text))


class Vocab:
    """Word -> integer id.  0 = padding, 1 = unknown word.  Built on the training part only."""

    def __init__(self, texts, min_freq=2):
        counts = Counter(w for t in texts for w in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len=64):
        ids = [self.stoi.get(w, 1) for w in tokenize(text)][:max_len]
        return ids or [1]


class RNNClassifier(torch.nn.Module):
    """Word ids -> embedding -> recurrent layer reading the message in order (both directions) -> one logit.

    cell: 'lstm' (default), 'gru' or 'rnn' (plain Elman RNN)."""

    def __init__(self, vocab_size, emb_dim=64, hidden=64, cell="lstm", bidirectional=True, dropout=0.5):
        super().__init__()
        self.cell = cell
        self.emb = torch.nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn = {"lstm": torch.nn.LSTM, "gru": torch.nn.GRU, "rnn": torch.nn.RNN}[cell]
        self.rnn = rnn(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.drop = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, batch):
        ids, lengths = batch
        x = self.drop(self.emb(ids))
        packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if self.cell == "lstm" else h                    # LSTM returns (hidden, cell state)
        h = torch.cat([h[-2], h[-1]], dim=1) if self.rnn.bidirectional else h[-1]
        return self.out(self.drop(h)).squeeze(-1)


def seq_batches(seqs, y, batch_size, shuffle, rng):
    """Mini-batches of padded word-id sequences + their true lengths."""
    idx = rng.permutation(len(seqs)) if shuffle else np.arange(len(seqs))
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        lengths = torch.tensor([len(seqs[j]) for j in b], dtype=torch.long)
        ids = torch.zeros(len(b), int(lengths.max()), dtype=torch.long)
        for row, j in enumerate(b):
            ids[row, :len(seqs[j])] = torch.tensor(seqs[j])
        yield (ids.to(DEVICE), lengths), torch.from_numpy(np.asarray(y)[b]).float().to(DEVICE)


# ====================================================================== training
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _epoch(model, batches, loss_fn, opt=None):
    """One pass over the data; trains if an optimizer is given. Returns the mean loss."""
    model.train(opt is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in batches:
            loss = loss_fn(model(xb), yb)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
    return total / n


def train(make_model, batches_fn, *, epochs=None, max_epochs=100, patience=10, lr=1e-3, weight_decay=1e-4, seed=0):
    """Train a fresh model.

    make_model():                    returns a new nn.Module (one logit per message)
    batches_fn(part, shuffle, rng):  yields (x, y) for part 'fit' or 'val'
    epochs=None -> early stopping on the 'val' loss;  epochs=N -> exactly N epochs on 'fit', no validation.
    Returns (model, number_of_epochs, history).
    """
    set_seed(seed)
    model = make_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    history = {"train_loss": [], "val_loss": []}
    best, best_epoch, best_state, wait = np.inf, 0, None, 0
    for ep in range(1, (epochs or max_epochs) + 1):
        history["train_loss"].append(_epoch(model, batches_fn("fit", True, rng), loss_fn, opt))
        if epochs is not None:
            continue
        v = _epoch(model, batches_fn("val", False, rng), loss_fn)
        history["val_loss"].append(v)
        if v < best - 1e-4:
            best, best_epoch, wait = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (epochs or best_epoch), history


@torch.no_grad()
def predict_proba(model, batches):
    model.eval()
    return np.concatenate([torch.sigmoid(model(xb)).cpu().numpy() for xb, _ in batches])


# ====================================================================== fitting the two models
MLP_DEFAULTS = dict(hidden=128, dropout=0.5, lr=1e-3, weight_decay=1e-4, batch=64, patience=10, max_epochs=100)
RNN_DEFAULTS = dict(cell="lstm", emb=64, hidden=64, dropout=0.5, max_len=64, min_freq=2, lr=2e-3,
                    weight_decay=1e-4, batch=64, patience=10, max_epochs=100)


def tfidf():
    """Same TF-IDF settings as the rest of the project (word unigrams + bigrams), unfitted."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def _rng():
    return np.random.default_rng(0)


def fit_mlp(X, y, seed, cfg=MLP_DEFAULTS):
    """Early stopping on 20 % of the TRAINING data, then retrain on all of it.
    Returns ((model, vectorizer), best_epoch, history, (validation labels, validation scores))."""
    c = {**MLP_DEFAULTS, **cfg}
    fit_idx, val_idx = val_split(y, seed)
    vec = tfidf().fit(X.iloc[fit_idx])
    parts = {"fit": (vec.transform(X.iloc[fit_idx]), y[fit_idx]), "val": (vec.transform(X.iloc[val_idx]), y[val_idx])}
    m, best_epoch, history = train(
        lambda: MLP(len(vec.vocabulary_), c["hidden"], c["dropout"]),
        lambda part, shuffle, rng: sparse_batches(*parts[part], c["batch"], shuffle, rng),
        max_epochs=c["max_epochs"], patience=c["patience"], lr=c["lr"], weight_decay=c["weight_decay"], seed=seed)
    val = (y[val_idx], score_mlp((m, vec), X.iloc[val_idx]))

    vec = tfidf().fit(X)                                       # refit on 100 % of the training data
    Xall = vec.transform(X)
    model, _, _ = train(
        lambda: MLP(len(vec.vocabulary_), c["hidden"], c["dropout"]),
        lambda part, shuffle, rng: sparse_batches(Xall, y, c["batch"], shuffle, rng),
        epochs=best_epoch, lr=c["lr"], weight_decay=c["weight_decay"], seed=seed)
    return (model, vec), best_epoch, history, val


def score_mlp(bundle, X):
    model, vec = bundle
    return predict_proba(model, sparse_batches(vec.transform(list(X)), np.zeros(len(X)), 512, False, _rng()))


def fit_rnn(X, y, seed, cfg=RNN_DEFAULTS):
    """Same protocol as fit_mlp; the input is the sequence of word ids instead of a TF-IDF vector."""
    c = {**RNN_DEFAULTS, **cfg}
    make = lambda vocab: (lambda: RNNClassifier(len(vocab), c["emb"], c["hidden"], c["cell"], True, c["dropout"]))
    fit_idx, val_idx = val_split(y, seed)
    vocab = Vocab(X.iloc[fit_idx], c["min_freq"])
    enc = lambda texts: [vocab.encode(t, c["max_len"]) for t in texts]
    parts = {"fit": (enc(X.iloc[fit_idx]), y[fit_idx]), "val": (enc(X.iloc[val_idx]), y[val_idx])}
    m, best_epoch, history = train(
        make(vocab), lambda part, shuffle, rng: seq_batches(*parts[part], c["batch"], shuffle, rng),
        max_epochs=c["max_epochs"], patience=c["patience"], lr=c["lr"], weight_decay=c["weight_decay"], seed=seed)
    val = (y[val_idx], score_rnn((m, vocab, c["max_len"]), X.iloc[val_idx]))

    vocab = Vocab(X, c["min_freq"])                             # rebuild on 100 % of the training data
    seqs = [vocab.encode(t, c["max_len"]) for t in X]
    model, _, _ = train(
        make(vocab), lambda part, shuffle, rng: seq_batches(seqs, y, c["batch"], shuffle, rng),
        epochs=best_epoch, lr=c["lr"], weight_decay=c["weight_decay"], seed=seed)
    return (model, vocab, c["max_len"]), best_epoch, history, val


def score_rnn(bundle, X):
    model, vocab, max_len = bundle
    seqs = [vocab.encode(t, max_len) for t in X]
    return predict_proba(model, seq_batches(seqs, np.zeros(len(seqs)), 512, False, _rng()))


# ====================================================================== saved models for the app
RECALL_TARGET = 0.80     # threshold policy: highest threshold that still catches 80 % of phishing on VALIDATION data
MODELS_DIR = Path("models")


def pick_threshold(y_val, s_val, target=RECALL_TARGET):
    for t in np.round(np.arange(0.95, 0.049, -0.01), 2):
        if ((s_val >= t) & (y_val == 1)).sum() / max((y_val == 1).sum(), 1) >= target:
            return float(t)
    return 0.05


class Detector:
    """A trained MLP or RNN plus everything needed to use it: featuriser, threshold, validation scores."""

    def __init__(self, kind, bundle, cfg, threshold, val, info=None):
        self.kind, self.bundle, self.cfg, self.threshold, self.val, self.info = kind, bundle, cfg, threshold, val, info or {}

    def score(self, texts):
        texts = list(texts)
        return (score_mlp if self.kind == "mlp" else score_rnn)(self.bundle, texts)

    def save(self, name):
        import pickle
        MODELS_DIR.mkdir(exist_ok=True)
        model, *rest = self.bundle
        torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")
        pickle.dump({"kind": self.kind, "rest": rest, "cfg": self.cfg, "threshold": self.threshold,
                     "val": self.val, "info": self.info}, open(MODELS_DIR / f"{name}.pkl", "wb"))

    @classmethod
    def load(cls, name):
        import pickle
        meta = pickle.load(open(MODELS_DIR / f"{name}.pkl", "rb"))
        c = meta["cfg"]
        if meta["kind"] == "mlp":
            model = MLP(len(meta["rest"][0].vocabulary_), c["hidden"], c["dropout"])
        else:
            model = RNNClassifier(len(meta["rest"][0]), c["emb"], c["hidden"], c["cell"], True, c["dropout"])
        model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location=DEVICE, weights_only=True))
        model.to(DEVICE).eval()
        return cls(meta["kind"], (model, *meta["rest"]), c, meta["threshold"], meta["val"], meta["info"])


def occlusion(detector, text):
    """Explanation that works for any model: remove each word (a run of non-space characters, so a URL is one
    unit) one at a time and measure how the log-odds of 'phish' change.
    contribution = log-odds(full message) - log-odds(message without the word);  > 0 pushes toward phishing."""
    import re as _re
    pieces = _re.findall(r"\S+|\s+", text)
    words = [i for i, p in enumerate(pieces) if not p.isspace()]
    variants = [text] + ["".join(p for j, p in enumerate(pieces) if j != i) for i in words]
    s = np.clip(detector.score(variants), 1e-6, 1 - 1e-6)
    logit = np.log(s / (1 - s))
    contrib = {i: float(logit[0] - logit[k + 1]) for k, i in enumerate(words)}
    return pieces, contrib, float(s[0])


# ====================================================================== evaluation and reporting
def metrics(y, s, t=0.5):
    p = (s >= t).astype(int)
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "pr_auc": average_precision_score(y, s),
            "brier": brier_score_loss(y, s)}


def summarise(runs):
    """List of metric dicts (one per seed) -> {metric: [mean, std]}."""
    return {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(str(s))


def run_experiment(name, fit_fn, score_fn, seeds, say):
    """fit_fn(X, y, seed) -> (bundle, best_epoch, history, val);  score_fn(bundle, X) -> phishing scores.
    Trains on every training set with every seed and scores every test set."""
    train_sets, test_sets = load_splits()
    results, histories, epochs_used = {}, {}, {}
    for tn, (X, y) in train_sets.items():
        say(f"\n=== {name} trained on {tn}: {len(y)} messages ({int(y.sum())} phishing) ===")
        runs = {sn: {"@0.5": [], f"@{APP_T}": []} for sn in test_sets}
        epochs_used[tn] = []
        for seed in range(seeds):
            bundle, best_epoch, history, _ = fit_fn(X, y, seed)
            epochs_used[tn].append(best_epoch)
            if seed == 0:
                histories[tn] = history
            line = f"  seed {seed}: {best_epoch:3d} epochs"
            for sn, (Xt, yt) in test_sets.items():
                s = score_fn(bundle, Xt)
                runs[sn]["@0.5"].append(metrics(yt, s, 0.5))
                runs[sn][f"@{APP_T}"].append(metrics(yt, s, APP_T))
                line += f" | {sn}: F1 {runs[sn]['@0.5'][-1]['f1']:.3f}  PR-AUC {runs[sn]['@0.5'][-1]['pr_auc']:.3f}"
            say(line)
        for sn in test_sets:
            results[f"{tn} -> {sn}"] = {k: summarise(v) for k, v in runs[sn].items()}
    return results, histories, epochs_used


def print_table(results_by_model, say):
    """results_by_model: {model name: results dict from run_experiment}."""
    w = 118
    say("\n" + "=" * w)
    say("RESULTS  (mean ± std over seeds)")
    say("=" * w)
    say(f"{'trained on -> tested on':34s} {'model':6s} {'P@0.5':12s} {'R@0.5':12s} {'F1@0.5':12s} "
        f"{'R@' + str(APP_T):12s} {'F1@' + str(APP_T):12s} {'PR-AUC':12s} {'Brier':12s}")
    keys = list(next(iter(results_by_model.values())))
    for k in keys:
        for m, res in results_by_model.items():
            if k not in res:
                continue
            a, b = res[k]["@0.5"], res[k][f"@{APP_T}"]
            c = lambda d, x: f"{d[x][0]:.3f}±{d[x][1]:.3f}"
            say(f"{k:34s} {m:6s} {c(a, 'precision')} {c(a, 'recall')} {c(a, 'f1')} "
                f"{c(b, 'recall')} {c(b, 'f1')} {c(a, 'pr_auc')} {c(a, 'brier')}")


def save(name, results, histories, epochs_used, config, say):
    """Writes results/neural/<name>_metrics.json, <name>_report.txt and <name>_training.png."""
    OUT.mkdir(parents=True, exist_ok=True)
    tag = name.lower()
    for tn, e in epochs_used.items():
        say(f"epochs chosen by early stopping ({tn}): {e}")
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
            a.annotate(f"best epoch {best}", (best, max(h["val_loss"])), textcoords="offset points",
                       xytext=(5, -10), color="#52514e", fontsize=8)
            a.set_title(f"{name} trained on {tn} (seed 0)", fontsize=10, fontweight="bold")
            a.set_xlabel("epoch")
            a.set_ylabel("binary cross-entropy")
            a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            a.spines[["top", "right"]].set_visible(False)
            a.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"{tag}_training.png", dpi=140)
        plt.close(fig)
        say(f"\nsaved {OUT / f'{tag}_training.png'}")
    except ImportError:
        pass
    json.dump({"model": name, "results": results, "epochs": epochs_used, "config": config,
               "histories_seed0": histories}, open(OUT / f"{tag}_metrics.json", "w"), indent=2)
    (OUT / f"{tag}_report.txt").write_text("\n".join(say.lines), encoding="utf-8")
    print(f"saved {OUT / f'{tag}_report.txt'} and {OUT / f'{tag}_metrics.json'}")
