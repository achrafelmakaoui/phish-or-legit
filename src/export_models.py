"""Lab 04 - Train the MLP and the RNN once (seed 0) and save them for the app, so the app starts instantly.

Run from the project root (about 2-4 minutes on CPU):
    python -m src.export_models

For each model (MLP, RNN) and each training set (synthetic, synthetic + real):
  * same protocol as the experiments: early stopping on 20 % of the training data, retrain on 100 %
  * decision threshold chosen on the VALIDATION data: the highest threshold that still catches 80 % of the
    phishing messages (the test set is never used to choose it)
  * test-set results at that threshold, stored for display
Also picks the example messages shown in the app.

Writes models/<mlp|rnn>_<synthetic|combined>.pt + .pkl and models/examples.json
"""
import json

import numpy as np

from src.neural import (MLP_DEFAULTS, MODELS_DIR, RECALL_TARGET, RNN_DEFAULTS, Detector, fit_mlp, fit_rnn,
                        load_splits, metrics, pick_threshold)

FITS = {"mlp": (fit_mlp, MLP_DEFAULTS), "rnn": (fit_rnn, RNN_DEFAULTS)}
TAGS = {"synthetic": "synthetic", "synthetic + real": "combined"}

train_sets, test_sets = load_splits()
detectors = {}
for kind, (fit, cfg) in FITS.items():
    for tn, (X, y) in train_sets.items():
        bundle, best_epoch, _, (y_val, s_val) = fit(X, y, seed=0)
        t = pick_threshold(y_val, s_val)
        info = {"trained_on": tn, "n_train": int(len(y)), "n_phish": int(y.sum()), "epochs": int(best_epoch),
                "test": {}}
        det = Detector(kind, bundle, dict(cfg), t, (y_val, s_val), info)
        line = f"{kind.upper()} trained on {tn:17s} {best_epoch:3d} epochs  threshold {t:.2f}"
        for sn, (Xt, yt) in test_sets.items():
            m = metrics(yt, det.score(Xt), t)
            det.info["test"][sn] = m
            line += f" | {sn}: P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f}"
        print(line)
        name = f"{kind}_{TAGS[tn]}"
        det.save(name)
        detectors[name] = det

# ------------------------------------------------------------------ example messages for the app
Xs, ys = test_sets["synthetic test"]
d = {"text": list(Xs), "y": ys}
s_m, s_r = detectors["mlp_synthetic"].score(Xs), detectors["rnn_synthetic"].score(Xs)
p_m, p_r = s_m >= detectors["mlp_synthetic"].threshold, s_r >= detectors["rnn_synthetic"].threshold
ok = np.array(["�" not in t for t in Xs])
examples = {}


def add(label, mask, order, i=0, note=""):
    idx = np.where(mask & ok)[0]
    if len(idx) > i:
        j = idx[np.argsort(order[idx])][i]
        examples[label] = {"text": Xs.iloc[j], "truth": "phish" if ys[j] else "legit", "note": note}


lo, hi = np.minimum(s_m, s_r), np.maximum(s_m, s_r)
add("Phishing #1 (both models correct)", (ys == 1) & p_m & p_r, -lo)
add("Phishing #2 (both models correct)", (ys == 1) & p_m & p_r, -lo, i=int(((ys == 1) & p_m & p_r & ok).sum() // 2))
add("Legit #1 (both models correct)", (ys == 0) & ~p_m & ~p_r, hi)
add("Legit #2 (both models correct)", (ys == 0) & ~p_m & ~p_r, hi, i=int(((ys == 0) & ~p_m & ~p_r & ok).sum() // 2))
add("Phishing MISSED by both models", (ys == 1) & ~p_m & ~p_r, hi, note="false negative for MLP and RNN")
add("Legit FLAGGED by both models", (ys == 0) & p_m & p_r, -lo, note="false positive for MLP and RNN")
right_r = (p_r == (ys == 1)) & (p_m != (ys == 1))
right_m = (p_m == (ys == 1)) & (p_r != (ys == 1))
add("Only the RNN gets it right", right_r, -np.abs(s_r - s_m), note="MLP and RNN disagree")
add("Only the MLP gets it right", right_m, -np.abs(s_r - s_m), note="MLP and RNN disagree")

if "real test" in test_sets:
    Xr, yr = test_sets["real test"]
    sr_syn, sr_comb = detectors["mlp_synthetic"].score(Xr), detectors["mlp_combined"].score(Xr)
    okr = np.array(["�" not in t for t in Xr])
    gained = np.where((yr == 1) & (sr_syn < detectors["mlp_synthetic"].threshold)
                      & (sr_comb >= detectors["mlp_combined"].threshold) & okr)[0]
    if len(gained):
        j = gained[np.argsort(sr_syn[gained])][0]
        examples["Real SMS: smishing missed when trained on synthetic only"] = {
            "text": Xr.iloc[j], "truth": "phish", "note": "caught once real SMS are added to training"}
    ham = np.where((yr == 0) & (sr_comb < detectors["mlp_combined"].threshold) & okr)[0]
    if len(ham):
        j = ham[np.argsort(sr_comb[ham])][len(ham) // 2]
        examples["Real SMS: legit"] = {"text": Xr.iloc[j], "truth": "legit", "note": ""}

json.dump(examples, open(MODELS_DIR / "examples.json", "w"), indent=2, ensure_ascii=False)
print(f"\n{len(examples)} examples -> {MODELS_DIR / 'examples.json'}")
for k in examples:
    print(f"  {k}")
print(f"threshold policy: highest threshold with recall >= {RECALL_TARGET:.0%} on validation data")
