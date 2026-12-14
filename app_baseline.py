"""Lab 04 - Phish or Legit? (Streamlit UI).  Run:  streamlit run app.py

Everything that learns from data is fitted on the TRAINING split only (src/pipeline.py).
The threshold curve uses 5-fold cross-validation on the training split, so the test set
is never used to choose the threshold.
"""
import html
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.pipeline import REAL_PATH, SEED, load_data, load_real, make_pipeline, preprocess, split

# ---------------------------------------------------------------- settings
DEFAULT_THRESHOLD = 0.35  # chosen by 5-fold CV on the training split: favour recall (a human reviews every flag)
NOTICE = ("This tool supports a human decision and does not block messages by itself. "
          "The data is synthetic.")
COMBINED = "LR · synthetic + real SMS (extension)"
# name -> (classifier kind, training data)
MODELS = {"Logistic regression": ("lr", "synthetic"), "Naive Bayes": ("nb", "synthetic"),
          COMBINED: ("lr", "combined")}
HAS_REAL = Path(REAL_PATH).exists()
if not HAS_REAL:          # app still works without the real CSV: the extension is simply hidden
    MODELS.pop(COMBINED)
REAL_CREDIT = ("Real SMS: S. Mishra & D. Soni (2022), *SMS Phishing Dataset for Machine Learning and Pattern "
               "Recognition*, Mendeley Data, doi:10.17632/f45bkkt8pr.1, CC BY 4.0. "
               "Smishing → phish, ham → legit, spam dropped.")

st.set_page_config(page_title="Phish or Legit?", page_icon="🎣")


# ---------------------------------------------------------------- training (cached, runs once)
def pick_examples(pipe, Xte, yte, t):
    """Real messages from the TEST split: 2 correct phishing, 2 correct legit, 1 missed phishing, 1 flagged legit."""
    d = pd.DataFrame({"text": Xte.to_numpy(), "y": yte.to_numpy()})
    d["score"] = pipe.predict_proba(d["text"])[:, 1]
    d["pred"] = (d["score"] >= t).astype(int)
    ok_ph = d[(d.y == 1) & (d.pred == 1)].sort_values("score", ascending=False)
    ok_lg = d[(d.y == 0) & (d.pred == 0)].sort_values("score")
    fn = d[(d.y == 1) & (d.pred == 0)].sort_values("score")
    fp = d[(d.y == 0) & (d.pred == 1)].sort_values("score", ascending=False)

    ex = {}

    def add(label, frame, i):
        if len(frame) > i:
            r = frame.iloc[i]
            ex[label] = {"text": r.text, "truth": "phish" if r.y else "legit"}

    add("Phishing #1 (correctly flagged)", ok_ph, 0)
    add("Phishing #2 (correctly flagged)", ok_ph, len(ok_ph) // 2)
    add("Legit #1 (correctly passed)", ok_lg, 0)
    add("Legit #2 (correctly passed)", ok_lg, len(ok_lg) // 2)
    add("Phishing MISSED by the model (false negative)", fn, 0)
    add("Legit FLAGGED by the model (false positive)", fp, 0)
    return ex


def pick_real_examples(syn_pipe, comb_pipe, Xte, yte, t):
    """2 messages from the REAL test split: a smishing SMS the synthetic model misses but the combined
    model catches (what the extension adds), and an ordinary legit SMS."""
    d = pd.DataFrame({"text": Xte.to_numpy(), "y": yte.to_numpy()})
    d["s_syn"] = syn_pipe.predict_proba(d["text"])[:, 1]
    d["s_comb"] = comb_pipe.predict_proba(d["text"])[:, 1]
    d = d[~d["text"].str.contains("\ufffd")]          # skip messages with broken characters in the source file
    ex = {}
    gained = d[(d.y == 1) & (d.s_syn < t) & (d.s_comb >= t)].sort_values("s_syn")
    if len(gained):
        ex["Real SMS: smishing missed by the synthetic model"] = {"text": gained.iloc[0].text, "truth": "phish"}
    ham = d[(d.y == 0) & (d.s_comb < t)].sort_values("s_comb")
    if len(ham):
        ex["Real SMS: legit"] = {"text": ham.iloc[len(ham) // 2].text, "truth": "legit"}
    return ex


@st.cache_resource(show_spinner="Training the models on the training splits...")
def train():
    syn = load_data()
    Xtr, Xte, ytr, yte = split(syn)
    data = {"synthetic": (Xtr, ytr)}
    if HAS_REAL:
        Xr_tr, Xr_te, yr_tr, yr_te = split(load_real())          # same seeded 75/25 split as compare_datasets.py
        data["combined"] = (pd.concat([Xtr, Xr_tr], ignore_index=True), pd.concat([ytr, yr_tr], ignore_index=True))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {}
    for name, (kind, src) in MODELS.items():
        X, y = data[src]
        models[name] = {
            "kind": kind,
            "data": src,
            "pipe": make_pipeline(kind).fit(X, y),
            # out-of-fold scores on the training data -> used for the threshold curve
            "cv_scores": cross_val_predict(make_pipeline(kind), X, y, cv=cv, method="predict_proba")[:, 1],
            "cv_y": y.to_numpy(),
        }
    examples = pick_examples(models["Logistic regression"]["pipe"], Xte, yte, DEFAULT_THRESHOLD)
    if HAS_REAL:
        examples |= pick_real_examples(models["Logistic regression"]["pipe"], models[COMBINED]["pipe"],
                                       Xr_te, yr_te, DEFAULT_THRESHOLD)
    return models, examples


# ---------------------------------------------------------------- explanation
def explain(pipe, kind, text):
    """Contribution of each feature to the log-odds of 'phish' = tf-idf value x weight.

    Logistic regression: weight = coefficient, base = intercept.
    Multinomial NB:      weight = log P(term|phish) - log P(term|legit), base = log prior ratio.
    In both cases  base + sum(contributions) = log-odds of the score (checked below).
    """
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    if kind == "lr":
        w, base = clf.coef_[0], float(clf.intercept_[0])
    else:
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        base = float(clf.class_log_prior_[1] - clf.class_log_prior_[0])
    c = pd.DataFrame({"feature": names[x.col], "tf-idf": x.data, "weight": w[x.col]})
    c["contribution"] = c["tf-idf"] * c["weight"]
    return c.sort_values("contribution", ascending=False).reset_index(drop=True), base


def highlight(text, contrib):
    """Colour each word of the original message by its unigram contribution."""
    uni = dict(zip(contrib["feature"], contrib["contribution"]))
    out = []
    for tok in re.findall(r"\w+|\W+", text):
        safe = html.escape(tok).replace("$", "&#36;")  # '$' would otherwise start LaTeX in Streamlit
        w = uni.get(preprocess(tok).strip(), 0.0) if re.match(r"\w", tok) else 0.0
        if abs(w) >= 0.15:
            colour = "rgba(220,38,38,.22)" if w > 0 else "rgba(22,163,74,.22)"
            out.append(f'<span style="background:{colour};border-radius:4px;padding:0 2px" '
                       f'title="{w:+.2f}">{safe}</span>')
        else:
            out.append(safe)
    return "".join(out)


def pr_curve(y, s):
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = s >= t
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        rows.append({"threshold": t,
                     "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "recall": tp / (tp + fn) if tp + fn else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- page
models, EXAMPLES = train()

st.title("🎣 Phish or Legit?")
st.warning(NOTICE, icon="⚠️")
st.caption("TF-IDF (word unigrams + bigrams) on a synthetic dataset with fictional brands. "
           "Models are fitted on the 1,500-message training split only"
           + (", except the extension model, which also uses real SMS (see the bottom of the page)."
              if HAS_REAL else "."))

if "msg" not in st.session_state:
    first = next(iter(EXAMPLES.values()))
    st.session_state.msg = first["text"]
    st.session_state.truth = first["truth"]
if "submitted" not in st.session_state:
    st.session_state.submitted = None

PLACEHOLDER = "— choose an example message —"


def load_example():
    choice = st.session_state.example
    if choice in EXAMPLES:
        st.session_state.msg = EXAMPLES[choice]["text"]
        st.session_state.truth = EXAMPLES[choice]["truth"]
        st.session_state.submitted = EXAMPLES[choice]["text"]


def typed():
    st.session_state.truth = None  # the user edited the text -> true label unknown


model_name = st.radio("Classifier", list(MODELS), horizontal=True)
if model_name == COMBINED:
    y_syn, y_all = models["Logistic regression"]["cv_y"], models[COMBINED]["cv_y"]
    n_real, n_real_ph = len(y_all) - len(y_syn), int(y_all.sum() - y_syn.sum())
    st.info(f"Extension: logistic regression trained on the {len(y_syn):,} synthetic training messages **plus** "
            f"{n_real:,} real SMS ({n_real_ph} smishing). The real smishing is mostly older prize / premium-rate scams with phone numbers, "
            "and the real legit messages are casual chat, so scores on modern bank or parcel scams still rely "
            "mostly on the synthetic part.", icon="🧪")
st.selectbox("Example messages (from the test splits)", [PLACEHOLDER, *EXAMPLES], key="example",
             on_change=load_example)
st.text_area("Message", key="msg", height=110, on_change=typed)
if st.button("Classify", type="primary"):
    st.session_state.submitted = st.session_state.msg

threshold = st.slider("Decision threshold: flag as phishing when score ≥ threshold",
                      0.05, 0.95, DEFAULT_THRESHOLD, 0.01)

m = models[model_name]
text = st.session_state.submitted

if text is not None:
    if not text.strip():
        st.error("The message is empty. Paste some text to classify.")
    else:
        score = float(m["pipe"].predict_proba([text])[0, 1])
        label = "phish" if score >= threshold else "legit"
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted class", "PHISHING" if label == "phish" else "LEGIT")
        c2.metric("Classifier score", f"{score:.3f}")
        c3.metric("Threshold", f"{threshold:.2f}")
        if label == "phish":
            st.error(f"Score {score:.3f} ≥ {threshold:.2f} → flagged as **phishing** for human review.")
        else:
            st.success(f"Score {score:.3f} < {threshold:.2f} → classified as **legitimate**.")
        if st.session_state.get("truth") and text == st.session_state.msg:
            ok = st.session_state.truth == label
            st.caption(f"True label in the dataset: **{st.session_state.truth}** → "
                       + ("correct at this threshold ✅" if ok else "**misclassified at this threshold** ❌"))
        if m["kind"] == "nb":
            st.caption("Naive Bayes scores are typically over-confident: treat the score as a ranking, "
                       "not as a calibrated probability.")

        contrib, base = explain(m["pipe"], m["kind"], text)
        st.subheader("Why?")
        st.markdown(highlight(text, contrib), unsafe_allow_html=True)
        st.caption("Red words push toward phishing, green words toward legit (hover for the value). "
                   "URLs, amounts and numbers appear as the features urltok, moneytok and numtok.")

        pos = contrib[contrib.contribution > 0].head(8)
        neg = contrib[contrib.contribution < 0].sort_values("contribution").head(8)
        fmt = {"tf-idf": "{:.3f}", "weight": "{:+.2f}", "contribution": "{:+.3f}"}
        left, right = st.columns(2)
        with left:
            st.markdown("**Increased the score** (toward phishing)")
            if len(pos):
                st.dataframe(pos.style.format(fmt), hide_index=True)
            else:
                st.write("none")
        with right:
            st.markdown("**Decreased the score** (toward legit)")
            if len(neg):
                st.dataframe(neg.style.format(fmt), hide_index=True)
            else:
                st.write("none")

        logodds = base + contrib.contribution.sum()
        st.caption(f"log-odds = base {base:+.2f} + Σ contributions {contrib.contribution.sum():+.2f} "
                   f"= {logodds:+.2f} → score = 1 / (1 + e^−log-odds) = {1 / (1 + np.exp(-logodds)):.3f}")

# ---------------------------------------------------------------- threshold curve
st.divider()
st.subheader("Precision / recall vs threshold")
curve = pr_curve(m["cv_y"], m["cv_scores"])
at = curve.iloc[(curve.threshold - threshold).abs().argmin()]
k1, k2 = st.columns(2)
k1.metric("Precision at this threshold", f"{at.precision:.2f}")
k2.metric("Recall at this threshold", f"{at.recall:.2f}")
long = curve.melt("threshold", var_name="metric", value_name="value")
chart = (alt.Chart(long).mark_line().encode(
            x=alt.X("threshold:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", legend=alt.Legend(orient="bottom")))
         + alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(x="threshold:Q")
         ).properties(height=280)
st.altair_chart(chart)
st.caption(f"{model_name}, 5-fold cross-validation on its training data "
           f"({'synthetic + real' if m['data'] == 'combined' else 'synthetic'}, {len(m['cv_y']):,} messages). "
           "The test splits are not used to choose the threshold; they are kept for the final report.")

if HAS_REAL:
    st.divider()
    st.caption(REAL_CREDIT)