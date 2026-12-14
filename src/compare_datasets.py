"""Lab 04 - Is the synthetic dataset enough?  Two experiments to choose how to extend the data.

  A. Learning curve:  does MORE synthetic data (from data/make_data.py) improve the model?
     Compared with a learning curve on REAL messages.
  B. Cross-dataset:   train on synthetic / real / both, test on synthetic AND on real messages.

Real data: Mishra & Soni (2022), "SMS Phishing Dataset for Machine Learning and Pattern Recognition",
Mendeley Data, doi:10.17632/f45bkkt8pr.1  ->  save the CSV as data/real/Dataset_5971.csv

Run from the project root:
    python -m src.compare_datasets                # spam messages dropped (default)
    python -m src.compare_datasets --spam legit   # spam counted as legit

Writes results/compare/report.txt, results/compare/metrics.json, results/compare/compare.png
"""
import argparse
import importlib.util
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.pipeline import SEED, load_data, load_real, make_pipeline, preprocess, split

OUT = Path("results/compare")
OUT.mkdir(parents=True, exist_ok=True)
REAL_PATH = Path("data/real/Dataset_5971.csv")
SYN_C, REAL_C, BOTH_C, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"

ap = argparse.ArgumentParser()
ap.add_argument("--spam", choices=["drop", "legit"], default="drop",
                help="what to do with 'spam' messages of the real dataset (spam is NOT phishing)")
ap.add_argument("--repeats", type=int, default=3, help="repeats per point of the learning curves")
args = ap.parse_args()

_lines = []


def say(s=""):
    print(s)
    _lines.append(str(s))


def section(t):
    say()
    say("=" * 78)
    say(t)
    say("=" * 78)


def scores(pipe, X, y, t=0.5):
    s = pipe.predict_proba(list(X))[:, 1]
    p = (s >= t).astype(int)
    return {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "pr_auc": average_precision_score(y, s)}


def fmt(m):
    return f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  PR-AUC {m['pr_auc']:.3f}"


# ------------------------------------------------------------------ synthetic generator (reuses make_data.py)
spec = importlib.util.spec_from_file_location("make_data", "data/make_data.py")
make_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_data)


def generate(n, seed, phish_rate=0.20):
    """n fresh synthetic messages with the same recipe as data/make_data.py, but any size / seed."""
    rng = random.Random(seed)
    n_ph = int(round(n * phish_rate))
    rows = [(make_data.noisy(rng, make_data.compose(rng, "phish")), 1) for _ in range(n_ph)]
    rows += [(make_data.noisy(rng, make_data.compose(rng, "legit")), 0) for _ in range(n - n_ph)]
    rng.shuffle(rows)
    return pd.Series([r[0] for r in rows]), np.array([r[1] for r in rows])


# ------------------------------------------------------------------ data
syn = load_data()
Xs_tr, Xs_te, ys_tr, ys_te = split(syn)                     # the lab's own 1500 / 500 split

if not REAL_PATH.exists():
    raise SystemExit(f"Real dataset not found: put the Mendeley CSV at {REAL_PATH}")
raw = pd.read_csv(REAL_PATH, encoding="utf-8")

section("REAL DATASET (Mishra & Soni 2022)")
say(f"raw rows: {len(raw)}\n{raw.LABEL.str.strip().str.lower().value_counts().to_string()}")
say("spam messages DROPPED (spam is unwanted advertising, not phishing)" if args.spam == "drop"
    else "spam messages counted as LEGIT")
real = load_real(REAL_PATH, spam=args.spam)                   # same loader as the app
n_kept = len(raw) if args.spam == "legit" else (raw.LABEL.str.strip().str.lower() != "spam").sum()
say(f"removed {n_kept - len(real)} duplicate / conflicting rows -> {len(real)} messages, "
    f"phishing rate {real.y.mean():.1%}")
say("NOTE: the URL / EMAIL / PHONE columns are not used: they are 'no' for every ham message, "
    "so they would be a label leak. Text only, same as the synthetic data.")
Xr_tr, Xr_te, yr_tr, yr_te = split(real)                     # stratified, seeded, 75 / 25
say(f"real split: train {len(Xr_tr)} ({yr_tr.sum()} phishing) | test {len(Xr_te)} ({yr_te.sum()} phishing)")


def vocab(texts):
    return {w for t in texts for w in re.findall(r"[a-z]+", preprocess(t))}


v_syn, v_real = vocab(syn.text), vocab(real.text)
say(f"\nvocabulary: synthetic {len(v_syn)} words | real {len(v_real)} words | shared {len(v_syn & v_real)}")
tok_real_te = [w for t in Xr_te for w in re.findall(r"[a-z]+", preprocess(t))]
oov = np.mean([w not in v_syn for w in tok_real_te])
say(f"{oov:.1%} of the word occurrences in the real test set are UNKNOWN to a model trained on synthetic data")

# ------------------------------------------------------------------ A. learning curves
section("A. LEARNING CURVES (logistic regression, threshold 0.5)")
X_fixed, y_fixed = generate(5000, seed=999)                  # big fixed synthetic test set
say("synthetic: train on N fresh messages from make_data.py, test on a FIXED set of 5,000 fresh messages")
syn_sizes = [500, 1000, 2000, 5000, 10000, 20000]
lc_syn = []
for n in syn_sizes:
    f = [scores(make_pipeline("lr").fit(*generate(n, seed=1000 + r)), X_fixed, y_fixed) for r in range(args.repeats)]
    row = {"n": n, "f1": np.mean([m["f1"] for m in f]), "f1_std": np.std([m["f1"] for m in f]),
           "pr_auc": np.mean([m["pr_auc"] for m in f])}
    lc_syn.append(row)
    say(f"  N={n:6d}  F1 {row['f1']:.3f} ± {row['f1_std']:.3f}   PR-AUC {row['pr_auc']:.3f}")

say("\nreal: train on a stratified subset of the real training split, test on the real test split")
real_sizes = [n for n in [250, 500, 1000, 2000] if n < len(Xr_tr)] + [len(Xr_tr)]
lc_real = []
for n in real_sizes:
    f = []
    for r in range(args.repeats if n < len(Xr_tr) else 1):
        if n < len(Xr_tr):
            Xa, _, ya, _ = train_test_split(Xr_tr, yr_tr, train_size=n, stratify=yr_tr, random_state=r)
        else:
            Xa, ya = Xr_tr, yr_tr
        f.append(scores(make_pipeline("lr").fit(Xa, ya), Xr_te, yr_te))
    row = {"n": n, "f1": np.mean([m["f1"] for m in f]), "f1_std": np.std([m["f1"] for m in f]),
           "pr_auc": np.mean([m["pr_auc"] for m in f])}
    lc_real.append(row)
    say(f"  N={n:6d}  F1 {row['f1']:.3f} ± {row['f1_std']:.3f}   PR-AUC {row['pr_auc']:.3f}")

gain_syn = lc_syn[-1]["f1"] - next(r for r in lc_syn if r["n"] == 2000)["f1"]
say(f"\nsynthetic: going from 2,000 to 20,000 messages changes F1 by {gain_syn:+.3f}")

# ------------------------------------------------------------------ B. cross-dataset
section("B. CROSS-DATASET (logistic regression, threshold 0.5)")
train_sets = {
    "synthetic": (list(Xs_tr), np.asarray(ys_tr)),
    "real": (list(Xr_tr), np.asarray(yr_tr)),
    "synthetic + real": (list(Xs_tr) + list(Xr_tr), np.concatenate([ys_tr, yr_tr])),
}
test_sets = {"synthetic test": (Xs_te, ys_te), "real test": (Xr_te, yr_te)}
cross, models = {}, {}
for tn, (Xa, ya) in train_sets.items():
    models[tn] = make_pipeline("lr").fit(Xa, ya)
    for sn, (Xb, yb) in test_sets.items():
        cross[(tn, sn)] = scores(models[tn], Xb, yb)
        say(f"  train {tn:17s} -> {sn:15s}  {fmt(cross[(tn, sn)])}")

say("\nreal smishing messages the SYNTHETIC-trained model misses most (lowest score):")
te = pd.DataFrame({"text": Xr_te.to_numpy(), "y": yr_te.to_numpy()})
te["s_syn"] = models["synthetic"].predict_proba(te.text)[:, 1]
te["s_real"] = models["real"].predict_proba(te.text)[:, 1]
for _, r in te[te.y == 1].sort_values("s_syn").head(6).iterrows():
    say(f"  syn={r.s_syn:.2f} real={r.s_real:.2f} | {r.text[:110]}")
say("\nreal legit messages the SYNTHETIC-trained model flags most (highest score):")
for _, r in te[te.y == 0].sort_values("s_syn", ascending=False).head(4).iterrows():
    say(f"  syn={r.s_syn:.2f} real={r.s_real:.2f} | {r.text[:110]}")

say("\nstrongest phishing features learned from REAL data:")
from src.pipeline import global_top_features  # noqa: E402
ph, lg = global_top_features(models["real"], k=12)
say(f"  phish: {ph}")
say(f"  legit: {lg}")

# ------------------------------------------------------------------ figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    a = ax[0]
    for lc, c, name in [(lc_syn, SYN_C, "synthetic (make_data.py)"), (lc_real, REAL_C, "real (Mishra & Soni)")]:
        n = [r["n"] for r in lc]
        f = np.array([r["f1"] for r in lc])
        s = np.array([r["f1_std"] for r in lc])
        a.plot(n, f, "-o", color=c, lw=2, ms=5, label=name)
        a.fill_between(n, f - s, f + s, color=c, alpha=0.15, lw=0)
        a.annotate(f"{f[-1]:.2f}", (n[-1], f[-1]), textcoords="offset points", xytext=(6, -3), color=INK)
    a.set_xscale("log")
    a.set_ylim(0, 1)
    a.set_xlabel("training messages (log scale)")
    a.set_ylabel("F1 on phishing (own test set)")
    a.set_title("A. Does more data help?")
    a.legend(frameon=False, loc="lower right")
    a.grid(axis="y", color="#e8e7e3", lw=0.8)

    a = ax[1]
    tests = list(test_sets)
    w = 0.26
    for i, (tn, c) in enumerate(zip(train_sets, [SYN_C, REAL_C, BOTH_C])):
        vals = [cross[(tn, sn)]["f1"] for sn in tests]
        xs = np.arange(len(tests)) + (i - 1) * (w + 0.02)
        a.bar(xs, vals, width=w, color=c, label=f"trained on {tn}")
        for x, v in zip(xs, vals):
            a.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", color=INK, fontsize=8)
    a.set_xticks(np.arange(len(tests)), [f"tested on {t}" for t in tests])
    a.set_ylim(0, 1.08)
    a.set_ylabel("F1 on phishing")
    a.set_title("B. Does the model transfer?")
    a.legend(frameon=False, loc="upper left", fontsize=8)
    a.grid(axis="y", color="#e8e7e3", lw=0.8)
    a.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=140)
    say(f"\nsaved {OUT / 'compare.png'}")
except ImportError:
    say("\nmatplotlib not installed: figure skipped")

json.dump({"spam": args.spam, "oov_real_vs_synthetic": oov,
           "learning_curve_synthetic": lc_syn, "learning_curve_real": lc_real,
           "cross": {f"{a} -> {b}": m for (a, b), m in cross.items()}},
          open(OUT / "metrics.json", "w"), indent=2, default=float)
(OUT / "report.txt").write_text("\n".join(_lines), encoding="utf-8")
print(f"saved {OUT / 'report.txt'} and {OUT / 'metrics.json'}")