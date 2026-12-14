"""Shared tools for the neural models (MLP now, RNN next): device, seeds, training with early stopping, metrics.

Training protocol (same for every neural model):
  1. Split the TRAINING data again: 80 % fit / 20 % validation (stratified, seeded).  The test set is never used.
  2. Train on the 80 % and watch the validation loss after each epoch; keep the epoch with the lowest loss
     (early stopping: stop when it has not improved for `patience` epochs).
  3. Retrain from scratch on 100 % of the training data for exactly that many epochs, so the network sees
     as much data as logistic regression does.
"""
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(torch.nn.Module):
    """TF-IDF vector -> hidden layer (ReLU + dropout) -> one logit.  Same input as logistic regression,
    plus one hidden layer so it can learn combinations of words."""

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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def val_split(X, y, seed, size=0.2):
    """Stratified validation split taken from the TRAINING data only."""
    idx = np.arange(len(y))
    fit_idx, val_idx = train_test_split(idx, test_size=size, stratify=y, random_state=seed)
    return fit_idx, val_idx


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


def train(make_model, batches_fn, n_fit, n_val=None, *, epochs=None, max_epochs=100, patience=10,
          lr=1e-3, weight_decay=1e-4, seed=0):
    """Train a fresh model.

    make_model():                       returns a new nn.Module (outputs one logit per message)
    batches_fn(part, shuffle, rng):     yields (x, y) tensors for part 'fit' or 'val'
    With n_val:   early stopping on the validation loss -> returns (model, best_epoch, history)
    With epochs:  trains for exactly that many epochs on 'fit'  -> returns (model, epochs, history)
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


def metrics(y, s, t=0.5):
    p = (s >= t).astype(int)
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "pr_auc": average_precision_score(y, s),
            "brier": brier_score_loss(y, s)}


def summarise(runs):
    """List of metric dicts (one per seed) -> {metric: (mean, std)}."""
    return {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}
