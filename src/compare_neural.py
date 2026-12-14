"""Lab 04 - Final comparison MLP vs RNN (reads the results of train_mlp.py and train_rnn.py; trains nothing).

Run from the project root, after both training scripts:
    python -m src.compare_neural

Writes results/neural/comparison.txt, comparison.png and comparison_training.png
"""
import json

import numpy as np

from src.neural import APP_T, OUT, Log, print_table

MODELS = {"MLP": "#2a78d6", "RNN": "#eb6834"}
say = Log()

data = {}
for m in MODELS:
    path = OUT / f"{m.lower()}_metrics.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run  python -m src.train_{m.lower()}  first")
    data[m] = json.load(open(path))

for m, d in data.items():
    c = d["config"]
    say(f"{m}: {c['seeds']} seeds, epochs chosen per training set: {d['epochs']}")
print_table({m: d["results"] for m, d in data.items()}, say)

# ------------------------------------------------------------------ verdict per scenario (PR-AUC: threshold-free)
say("\nWho ranks messages better?  PR-AUC difference RNN - MLP (positive = RNN better):")
for k in data["MLP"]["results"]:
    a, b = data["MLP"]["results"][k]["@0.5"]["pr_auc"], data["RNN"]["results"][k]["@0.5"]["pr_auc"]
    diff, noise = b[0] - a[0], a[1] + b[1]
    verdict = "no real difference (within the seed-to-seed variation)" if abs(diff) <= noise else \
        ("RNN better" if diff > 0 else "MLP better")
    say(f"  {k:34s} {diff:+.3f}   (std MLP {a[1]:.3f}, RNN {b[1]:.3f}) -> {verdict}")

# ------------------------------------------------------------------ figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    keys = list(data["MLP"]["results"])
    labels = [k.replace(" -> ", "\n→ ") for k in keys]
    panels = [("F1 at threshold 0.5", "@0.5", "f1"), (f"F1 at threshold {APP_T} (app)", f"@{APP_T}", "f1"),
              ("PR-AUC (threshold-free)", "@0.5", "pr_auc")]
    fig, ax = plt.subplots(1, len(panels), figsize=(16, 4.6))
    w = 0.38
    for a, (title, t, metric) in zip(ax, panels):
        for i, (m, colour) in enumerate(MODELS.items()):
            mean = [data[m]["results"][k][t][metric][0] for k in keys]
            std = [data[m]["results"][k][t][metric][1] for k in keys]
            x = np.arange(len(keys)) + (i - 0.5) * (w + 0.02)
            a.bar(x, mean, w, yerr=std, color=colour, label=m, capsize=3, error_kw={"lw": 1, "ecolor": "#52514e"})
            for xi, v, sd in zip(x, mean, std):
                a.text(xi, v + sd + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color="#0b0b0b")
        a.set_xticks(np.arange(len(keys)), labels, fontsize=7.5)
        a.set_ylim(0, 1.12)
        a.set_title(title, fontsize=10, fontweight="bold")
        a.grid(axis="y", color="#e8e7e3", lw=0.8)
        a.set_axisbelow(True)
    ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_ylabel("score (mean ± std over seeds)")
    fig.suptitle("MLP (bag of words) vs RNN (word order)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=140)
    plt.close(fig)

    tsets = list(data["MLP"]["histories_seed0"])
    fig, ax = plt.subplots(1, len(tsets), figsize=(6.2 * len(tsets), 4), squeeze=False)
    for a, tn in zip(ax[0], tsets):
        for m, colour in MODELS.items():
            h = data[m]["histories_seed0"][tn]
            ep = np.arange(1, len(h["val_loss"]) + 1)
            a.plot(ep, h["train_loss"][:len(ep)], color=colour, lw=1.5, ls="--", label=f"{m} training")
            a.plot(ep, h["val_loss"], color=colour, lw=2, label=f"{m} validation")
        a.set_title(f"Loss per epoch, trained on {tn} (seed 0)", fontsize=10, fontweight="bold")
        a.set_xlabel("epoch")
        a.set_ylabel("binary cross-entropy")
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "comparison_training.png", dpi=140)
    plt.close(fig)
    say(f"\nsaved {OUT / 'comparison.png'} and {OUT / 'comparison_training.png'}")
except ImportError:
    pass

(OUT / "comparison.txt").write_text("\n".join(say.lines), encoding="utf-8")
print(f"saved {OUT / 'comparison.txt'}")
