"""Lab 04 - Explore data/messages.csv to find its weaknesses before deciding how to extend it.

Run from the project root (same folder as app.py):
    python -m src.explore_data

Writes:
    results/eda/report.txt   full text report (same as the console output)
    results/eda/eda.png      6-panel overview figure
"""
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from src.pipeline import SEED, load_data, make_pipeline, preprocess, split

OUT = Path("results/eda")
OUT.mkdir(parents=True, exist_ok=True)
LEGIT_C, PHISH_C, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"

_lines = []
findings = []          # (severity, text) collected for the final summary


def say(s=""):
    print(s)
    _lines.append(str(s))


def section(title):
    say()
    say("=" * 78)
    say(title)
    say("=" * 78)


def flag(severity, text):
    findings.append((severity, text))
    say(f"  -> [{severity}] {text}")


def pct(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------------ helpers
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
CAP_WORD = re.compile(r"^[A-Z][a-z]+[A-Za-z]*$")       # Title or CamelCase, not ALLCAPS
DOMAIN_RE = re.compile(r"(?:https?://)?(?:www\.)?([a-z0-9.-]+\.[a-z]{2,})", re.I)
URL_ANY = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|org|info|ly|net|io|co)\S*", re.I)


def norm(text):
    """Same normalisation as the model (URLs/money/numbers -> tokens) + collapsed spaces."""
    return " ".join(preprocess(text).split())


def brand_candidates(text):
    """Capitalised words that are NOT the first word of a sentence (likely brand names),
    plus a leading 'Brand:' prefix."""
    out = []
    t = URL_ANY.sub(" ", text)
    m = re.match(r"^\s*([A-Z][\w ]{1,30}?):", t)
    if m and not m.group(1).isupper():
        out.append(m.group(1).strip())
    for sent in SENT_SPLIT.split(t):
        words = re.findall(r"[A-Za-z]+", sent)
        out += [w for w in words[1:] if CAP_WORD.match(w)]
    return out


def skeleton(text, brands):
    """Template behind a message: normalised text with brand names replaced by 'brandtok'."""
    t = text
    for b in sorted(brands, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(b)}\b", " brandtok ", t)
    return norm(t)


def sentences(text):
    return [s for s in (norm(x) for x in SENT_SPLIT.split(text)) if s]


# ------------------------------------------------------------------ load
df = load_data()
df["text"] = df["text"].astype(str)
df["chars"] = df["text"].str.len()
df["words"] = df["text"].str.split().str.len()
df["norm"] = df["text"].map(norm)
phish_rate = df["y"].mean()

# ------------------------------------------------------------------ 1. overview
section("1. OVERVIEW")
say(f"rows: {len(df)}   columns: {list(df.columns[:-3])}")
say(f"missing values per column:\n{df.isna().sum().to_string()}")
say(f"\nlabels:\n{df['label'].value_counts().to_string()}")
say(f"phishing rate: {pct(phish_rate)}")
extra = [c for c in df.columns if c not in ("text", "label", "y", "chars", "words", "norm")]
for c in extra:
    if df[c].nunique() <= 40:
        say(f"\nextra column '{c}' ({df[c].nunique()} values) x label:")
        say(pd.crosstab(df[c], df["label"]).to_string())
    else:
        say(f"\nextra column '{c}': {df[c].nunique()} distinct values")
if len(df) < 5000:
    flag("SIZE", f"only {len(df)} messages ({int(df.y.sum())} phishing); the test set has "
                 f"~{int(0.25 * df.y.sum())} phishing messages, so 1 error moves recall by "
                 f"~{100 / (0.25 * df.y.sum()):.1f} points")

# ------------------------------------------------------------------ 2. length
section("2. MESSAGE LENGTH")
say(df.groupby("label")[["chars", "words"]].describe().round(1).T.to_string())
m_ph, m_lg = df.loc[df.y == 1, "words"].mean(), df.loc[df.y == 0, "words"].mean()
if abs(m_ph - m_lg) / max(m_lg, 1) > 0.3:
    flag("SHORTCUT", f"phishing messages average {m_ph:.1f} words vs {m_lg:.1f} for legit: "
                     "length alone separates the classes")
say(f"longest message: {df.words.max()} words. Real e-mails are often 100+ words.")
if df.words.max() < 60:
    flag("REALISM", "every message is SMS-length; no e-mail bodies, headers, HTML or signatures")

# ------------------------------------------------------------------ 3. duplicates & templates
section("3. DUPLICATES AND TEMPLATES")
n_exact = df.duplicated("text").sum()
n_norm_unique = df["norm"].nunique()
say(f"exact duplicate rows:                    {n_exact} ({pct(n_exact / len(df))})")
say(f"unique texts after normalisation:        {n_norm_unique} ({pct(n_norm_unique / len(df))} of rows)")

brand_counts = Counter(b for t in df.text for b in brand_candidates(t))
brands = [b for b, n in brand_counts.items() if n >= 5]
say(f"\nbrand-like capitalised words (>=5 uses): {len(brands)}")
bt = pd.DataFrame([(b, n) for b, n in brand_counts.most_common(25) if n >= 5], columns=["word", "count"])
if len(bt):
    bt["phish share"] = [df.loc[df.text.str.contains(rf"\b{re.escape(b)}\b"), "y"].mean().round(2)
                         for b in bt.word]
    say(bt.to_string(index=False))
    one_sided = bt[(bt["phish share"] >= 0.9) | (bt["phish share"] <= 0.02)]
    if len(one_sided):
        flag("SHORTCUT", f"{len(one_sided)} brand-like words appear almost only in one class: "
                         f"{', '.join(one_sided.word.head(6))}")

df["skel"] = df["text"].map(lambda t: skeleton(t, brands))
n_skel = df["skel"].nunique()
say(f"\nunique TEMPLATES (normalised + brands removed): {n_skel} "
    f"-> on average each template is reused {len(df) / n_skel:.1f} times")
top = (df.groupby("skel").agg(count=("y", "size"), phish_share=("y", "mean"))
         .sort_values("count", ascending=False))
say("\n20 most repeated templates:")
for s, r in top.head(20).iterrows():
    say(f"  {int(r['count']):4d}x  phish={r.phish_share:.2f}  {s[:110]}")
if n_skel / len(df) < 0.5:
    flag("DIVERSITY", f"only {n_skel} distinct templates for {len(df)} messages: "
                      "the model mostly memorises templates")

# ------------------------------------------------------------------ 4. building blocks (sentences)
section("4. SENTENCE BUILDING BLOCKS")
sent_rows = [(s, y) for t, y in zip(df.text, df.y) for s in set(sentences(t))]
sdf = pd.DataFrame(sent_rows, columns=["sent", "y"])
sstat = sdf.groupby("sent").agg(count=("y", "size"), phish_share=("y", "mean")).sort_values(
    "count", ascending=False)
say(f"distinct sentences in the whole corpus: {len(sstat)}")
say(f"sentences used >= 20 times:             {(sstat['count'] >= 20).sum()}")
say("\n25 most frequent sentences (phish_share = fraction of messages containing it that are phishing):")
for s, r in sstat.head(25).iterrows():
    say(f"  {int(r['count']):4d}x  phish={r.phish_share:.2f}  {s[:100]}")
ambiguous = sstat[(sstat["count"] >= 20) & sstat.phish_share.between(0.25, 0.75)]
say(f"\nfrequent sentences shared by BOTH classes (phish share 0.25-0.75): {len(ambiguous)}")
for s, r in ambiguous.head(10).iterrows():
    say(f"  {int(r['count']):4d}x  phish={r.phish_share:.2f}  {s[:100]}")
if len(ambiguous):
    flag("NOISE", f"{len(ambiguous)} frequent sentences appear in both classes: the generator mixes "
                  "the same fragments into phishing and legit messages, which caps achievable accuracy")

# ------------------------------------------------------------------ 5. label conflicts
section("5. LABEL CONFLICTS")
conf_norm = df.groupby("norm")["y"].nunique()
conf_norm = conf_norm[conf_norm > 1].index
conf_skel = df.groupby("skel")["y"].nunique()
conf_skel = conf_skel[conf_skel > 1].index
say(f"identical normalised text with BOTH labels: {len(conf_norm)} texts, "
    f"{df.norm.isin(conf_norm).sum()} rows")
say(f"same template with BOTH labels:             {len(conf_skel)} templates, "
    f"{df.skel.isin(conf_skel).sum()} rows")
for s in list(conf_norm)[:5]:
    sub = df[df.norm == s]
    say(f"  phish={int(sub.y.sum())} legit={int((1 - sub.y).sum())}  {sub.text.iloc[0][:100]}")
if len(conf_norm):
    flag("NOISE", f"{df.norm.isin(conf_norm).sum()} rows share an identical (normalised) text with "
                  "a message of the other class: no model can get all of them right")

# ------------------------------------------------------------------ 6. vocabulary & shortcut words
section("6. VOCABULARY")
tok = df.norm.str.findall(r"[a-z]+")
vocab = Counter(w for ws in tok for w in ws)
say(f"distinct words: {len(vocab)}")
say(f"words used only once: {sum(1 for c in vocab.values() if c == 1)}")
if len(vocab) < 2000:
    flag("DIVERSITY", f"vocabulary of only {len(vocab)} words; any real message with unseen "
                      "wording falls back on the few known words")
doc = defaultdict(lambda: [0, 0])
for ws, y in zip(tok, df.y):
    for w in set(ws):
        doc[w][y] += 1
n_ph, n_lg = int(df.y.sum()), int((1 - df.y).sum())
vt = pd.DataFrame([(w, a, b) for w, (b, a) in doc.items()], columns=["word", "in_phish", "in_legit"])
vt = vt[vt.in_phish + vt.in_legit >= 10]
vt["log_ratio"] = np.log(((vt.in_phish + 1) / (n_ph + 2)) / ((vt.in_legit + 1) / (n_lg + 2)))
say("\nmost phishing-specific words (>=10 messages):")
say(vt.sort_values("log_ratio", ascending=False).head(15).round(2).to_string(index=False))
say("\nmost legit-specific words (>=10 messages):")
say(vt.sort_values("log_ratio").head(15).round(2).to_string(index=False))
only_ph = vt[(vt.in_legit == 0) & (vt.in_phish >= 20)]
only_lg = vt[(vt.in_phish == 0) & (vt.in_legit >= 20)]
say(f"\nwords in >=20 phishing messages and NEVER in legit: {list(only_ph.word)}")
say(f"words in >=20 legit messages and NEVER in phishing:  {list(only_lg.word)}")
if len(only_ph) + len(only_lg):
    flag("SHORTCUT", f"{len(only_ph) + len(only_lg)} frequent words belong to only one class; a single "
                     "word decides the label, which an attacker can avoid easily")

# ------------------------------------------------------------------ 7. URLs, money, style
section("7. URLS, AMOUNTS, STYLE")
df["has_url"] = df.text.str.contains(URL_ANY)
df["has_money"] = df.text.str.contains(r"\$\s?\d")
df["has_num"] = df.text.str.contains(r"\d")
df["caps_word"] = df.text.str.contains(r"\b[A-Z]{3,}\b")
df["exclaim"] = df.text.str.contains("!")
df["non_ascii"] = df.text.map(lambda t: any(ord(c) > 127 for c in t))
style = df.groupby("label")[["has_url", "has_money", "has_num", "caps_word", "exclaim", "non_ascii"]].mean()
say((100 * style).round(1).astype(str).add("%").to_string())

doms = [(d.lower(), y) for t, y in zip(df.text, df.y) for d in DOMAIN_RE.findall(" ".join(URL_ANY.findall(t)))]
dd = pd.DataFrame(doms, columns=["domain", "y"])
# group random generated domains into a pattern: 'vg9ys-login.info' -> '*-login.info'
dd["domain"] = dd["domain"].str.replace(r"^[a-z0-9]*\d[a-z0-9]*", "*", regex=True)
dstat = pd.DataFrame()
if len(dd):
    dstat = dd.groupby("domain").agg(count=("y", "size"), phish_share=("y", "mean")).sort_values(
        "count", ascending=False)
    say(f"\ndistinct domain patterns (random parts replaced by *): {len(dstat)}  (top 15)")
    say(dstat.head(15).round(2).to_string())
    clean = dstat[dstat["count"] >= 10]
    sided = clean[(clean.phish_share <= 0.05) | (clean.phish_share >= 0.95)]
    say(f"domains used >=10 times that are (almost) single-class: {len(sided)} / {len(clean)}")
    flag("INFO", "the model replaces every URL with 'urltok', so it cannot see the domain "
                 "(docs.example.com and vg9ys-login.info look identical to it)")
if style["non_ascii"].max() < 0.01:
    flag("REALISM", "English only, no accents/emoji: no French or Arabic (Darija) messages")

# ------------------------------------------------------------------ 8. train/test leakage
section("8. TRAIN / TEST OVERLAP (with the lab's split)")
Xtr, Xte, ytr, yte = split(df)
tr, te = df.loc[Xtr.index], df.loc[Xte.index]
same_text = te.norm.isin(set(tr.norm)).mean()
same_skel = te.skel.isin(set(tr.skel)).mean()
say(f"test messages whose normalised text also appears in train: {pct(same_text)}")
say(f"test messages whose TEMPLATE also appears in train:        {pct(same_skel)}")
vec = TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(tr.text)
A, B = vec.transform(te.text), vec.transform(tr.text)
nn_sim = np.asarray((A @ B.T).max(axis=1).todense()).ravel()
say(f"nearest-train-neighbour cosine similarity of test messages: median {np.median(nn_sim):.2f}, "
    f">=0.9 for {pct((nn_sim >= 0.9).mean())}, >=0.8 for {pct((nn_sim >= 0.8).mean())}")
if same_skel > 0.5:
    flag("LEAKAGE", f"{pct(same_skel)} of test messages reuse a template seen in training: the test "
                    "score measures recognition of known templates, not generalisation")

# ------------------------------------------------------------------ 9. generalisation to unseen templates
section("9. RANDOM SPLIT vs UNSEEN-TEMPLATE SPLIT (logistic regression, F1 on phishing)")
pipe = make_pipeline("lr").fit(Xtr, ytr)
f1_random = f1_score(yte, pipe.predict(Xte))
gss = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=SEED)
f1_group = []
for a, b in gss.split(df.text, df.y, groups=df.skel):
    if df.y.iloc[b].sum() == 0:
        continue
    p = make_pipeline("lr").fit(df.text.iloc[a], df.y.iloc[a])
    f1_group.append(f1_score(df.y.iloc[b], p.predict(df.text.iloc[b])))
say(f"F1 with the lab's random split:                  {f1_random:.3f}")
if f1_group:
    say(f"F1 when test templates are NEVER seen in train:  {np.mean(f1_group):.3f} "
        f"(mean of {len(f1_group)} splits, std {np.std(f1_group):.3f})")
    if f1_random - np.mean(f1_group) > 0.05:
        flag("LEAKAGE", f"F1 drops from {f1_random:.2f} to {np.mean(f1_group):.2f} on unseen templates")

# ------------------------------------------------------------------ figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))

    a = ax[0, 0]
    counts = df.label.value_counts().reindex(["legit", "phish"])
    a.bar(counts.index, counts.values, color=[LEGIT_C, PHISH_C], width=0.55)
    for i, v in enumerate(counts.values):
        a.text(i, v, f"{v} ({100 * v / len(df):.0f}%)", ha="center", va="bottom", color=INK)
    a.set_title("Class balance")
    a.set_ylabel("messages")

    a = ax[0, 1]
    bins = np.arange(0, df.words.max() + 2, 1)
    a.hist(df.loc[df.y == 0, "words"], bins=bins, alpha=0.75, color=LEGIT_C, label="legit")
    a.hist(df.loc[df.y == 1, "words"], bins=bins, alpha=0.75, color=PHISH_C, label="phish")
    a.set_title("Words per message")
    a.set_xlabel("words")
    a.legend(frameon=False)

    a = ax[0, 2]
    a.plot(np.arange(1, len(top) + 1), top["count"].values, color=LEGIT_C, lw=2)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_title(f"Template reuse ({n_skel} templates)")
    a.set_xlabel("template rank")
    a.set_ylabel("messages using it")

    a = ax[1, 0]
    s20 = sstat.head(15).iloc[::-1]
    a.barh([s[:45] + ("…" if len(s) > 45 else "") for s in s20.index], s20.phish_share,
           color=[PHISH_C if v >= 0.5 else LEGIT_C for v in s20.phish_share])
    a.axvline(phish_rate, color=MUTED, ls="--", lw=1)
    a.set_xlim(0, 1)
    a.set_title("15 most frequent sentences: phishing share")
    a.set_xlabel("share of messages containing it that are phishing (dashed = base rate)")
    a.tick_params(axis="y", labelsize=7)

    a = ax[1, 1]
    if len(dstat):
        d15 = dstat.head(15).iloc[::-1]
        a.barh(d15.index, d15.phish_share, color=[PHISH_C if v >= 0.5 else LEGIT_C for v in d15.phish_share])
        a.axvline(phish_rate, color=MUTED, ls="--", lw=1)
        a.set_xlim(0, 1)
        a.tick_params(axis="y", labelsize=7)
    a.set_title("Most frequent URL domain patterns: phishing share")
    a.set_xlabel("share phishing (the model cannot see this: URLs -> urltok)")

    a = ax[1, 2]
    a.hist(nn_sim, bins=np.linspace(0, 1, 41), color=LEGIT_C)
    a.axvline(0.9, color=MUTED, ls="--", lw=1)
    a.set_title("Test vs train: nearest-neighbour similarity")
    a.set_xlabel("cosine similarity to the closest training message")
    a.set_ylabel("test messages")

    fig.suptitle("messages.csv: exploratory overview", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=130)
    say(f"\nsaved {OUT / 'eda.png'}")
except ImportError:
    say("\nmatplotlib not installed: figure skipped (pip install matplotlib)")

# ------------------------------------------------------------------ summary
section("SUMMARY OF WEAKNESSES")
for sev, txt in findings:
    say(f"[{sev:9s}] {txt}")
(OUT / "report.txt").write_text("\n".join(_lines), encoding="utf-8")
print(f"\nsaved {OUT / 'report.txt'}")
