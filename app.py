"""Lab 04 - Phish or Legit? MLP vs RNN (Streamlit UI).  Run:  streamlit run app.py

The models are trained once by  python -m src.export_models  and loaded from models/ (the app trains nothing).
The previous version (logistic regression / Naive Bayes) is still available:  streamlit run app_baseline.py
"""
import html
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.neural import MODELS_DIR, RECALL_TARGET, Detector, occlusion

NOTICE = ("This tool supports a human decision and does not block messages by itself. "
          "The data is synthetic.")
MODELS = {"MLP": "mlp", "RNN": "rnn"}
DATASETS = {"Synthetic": "synthetic", "Synthetic + real SMS (extension)": "combined"}
DESCRIPTION = {
    "mlp": "**MLP** - TF-IDF vector (which words appear, plus pairs of neighbouring words) → 128 hidden neurons "
           "→ score. It does not see the order of the words.",
    "rnn": "**RNN** - the words in their order → word embeddings → bidirectional LSTM that reads the message "
           "word by word, in both directions → score.",
}
REAL_CREDIT = ("Real SMS: S. Mishra & D. Soni (2022), *SMS Phishing Dataset for Machine Learning and Pattern "
               "Recognition*, Mendeley Data, doi:10.17632/f45bkkt8pr.1, CC BY 4.0. Smishing → phish, ham → legit, "
               "spam dropped, phone numbers masked.")
PLACEHOLDER = "— choose an example message —"

st.set_page_config(page_title="Phish or Legit? MLP vs RNN", page_icon="🎣")


# ---------------------------------------------------------------- loading (cached, runs once)
@st.cache_resource(show_spinner="Loading the trained models...")
def load():
    detectors = {}
    for kind in MODELS.values():
        for data in DATASETS.values():
            if (MODELS_DIR / f"{kind}_{data}.pt").exists():
                detectors[(kind, data)] = Detector.load(f"{kind}_{data}")
    path = MODELS_DIR / "examples.json"
    examples = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    return detectors, examples


DETECTORS, EXAMPLES = load()
if ("mlp", "synthetic") not in DETECTORS or ("rnn", "synthetic") not in DETECTORS:
    st.error("No trained models found in `models/`. Run `python -m src.export_models` first.")
    st.stop()


# ---------------------------------------------------------------- helpers
def highlight(pieces, contrib, min_abs=0.25):
    out = []
    for i, p in enumerate(pieces):
        safe = html.escape(p).replace("$", "&#36;")          # '$' would otherwise start LaTeX in Streamlit
        w = contrib.get(i, 0.0)
        if abs(w) >= min_abs:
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
        rows.append({"threshold": t, "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "recall": tp / (tp + fn) if tp + fn else np.nan})
    return pd.DataFrame(rows)


def verdict(score, t):
    return "phish" if score >= t else "legit"


# ---------------------------------------------------------------- page
st.title("🎣 Phish or Legit? MLP vs RNN")
st.warning(NOTICE, icon="⚠️")

c1, c2 = st.columns(2)
model_name = c1.radio("Model", list(MODELS), horizontal=True)
available = [n for n, d in DATASETS.items() if (MODELS[model_name], d) in DETECTORS]
data_name = c2.radio("Trained on", available, horizontal=True)
kind, data = MODELS[model_name], DATASETS[data_name]
det = DETECTORS[(kind, data)]
other_name = "RNN" if kind == "mlp" else "MLP"
other = DETECTORS[(MODELS[other_name], data)]
st.caption(f"{DESCRIPTION[kind]} Trained on {det.info['n_train']:,} messages ({det.info['n_phish']} phishing), "
           f"{det.info['epochs']} epochs chosen by early stopping.")

if "msg" not in st.session_state:
    first = next(iter(EXAMPLES.values()), {"text": "Northbank: your account has been locked. Verify now "
                                                   "http://bit.ly/ab12cd", "truth": None})
    st.session_state.msg, st.session_state.truth = first["text"], first["truth"]
    st.session_state.submitted = None


def load_example():
    choice = st.session_state.example
    if choice in EXAMPLES:
        st.session_state.msg = EXAMPLES[choice]["text"]
        st.session_state.truth = EXAMPLES[choice]["truth"]
        st.session_state.submitted = EXAMPLES[choice]["text"]


def typed():
    st.session_state.truth = None


st.selectbox("Example messages (from the test sets)", [PLACEHOLDER, *EXAMPLES], key="example",
             on_change=load_example)
st.text_area("Message", key="msg", height=110, on_change=typed)
if st.button("Classify", type="primary"):
    st.session_state.submitted = st.session_state.msg

threshold = st.slider("Decision threshold: flag as phishing when score ≥ threshold", 0.05, 0.95,
                      float(det.threshold), 0.01, key=f"t_{kind}_{data}")
st.caption(f"Default {det.threshold:.2f} = the highest threshold that still catches {RECALL_TARGET:.0%} of the "
           "phishing messages on validation data (never the test set). Each model keeps its own threshold.")

text = st.session_state.submitted
if text is not None:
    if not text.strip():
        st.error("The message is empty. Paste some text to classify.")
    else:
        pieces, contrib, score = occlusion(det, text)
        label = verdict(score, threshold)
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted class", "PHISHING" if label == "phish" else "LEGIT")
        m2.metric(f"{model_name} score", f"{score:.3f}")
        m3.metric("Threshold", f"{threshold:.2f}")
        if label == "phish":
            st.error(f"Score {score:.3f} ≥ {threshold:.2f} → flagged as **phishing** for human review.")
        else:
            st.success(f"Score {score:.3f} < {threshold:.2f} → classified as **legitimate**.")

        s2 = float(other.score([text])[0])
        l2 = verdict(s2, other.threshold)
        agree = "they agree" if l2 == label else "**they disagree**"
        st.info(f"Second opinion - **{other_name}**: score {s2:.3f} (its threshold {other.threshold:.2f}) → "
                f"{'PHISHING' if l2 == 'phish' else 'LEGIT'}; {agree}.", icon="🔁")
        if st.session_state.get("truth") and text == st.session_state.msg:
            ok = st.session_state.truth == label
            note = next((e["note"] for e in EXAMPLES.values() if e["text"] == text and e.get("note")), "")
            st.caption(f"True label in the dataset: **{st.session_state.truth}** → "
                       + ("correct at this threshold ✅" if ok else "**misclassified at this threshold** ❌")
                       + (f"  ({note})" if note else ""))

        st.subheader("Why?")
        st.markdown(highlight(pieces, contrib), unsafe_allow_html=True)
        st.caption("Red words push toward phishing, green words toward legit (hover for the value).")
        rows = pd.DataFrame([{"word": pieces[i], "Δ log-odds": v} for i, v in contrib.items()])
        if len(rows):
            pos = rows[rows["Δ log-odds"] > 0].sort_values("Δ log-odds", ascending=False).head(8)
            neg = rows[rows["Δ log-odds"] < 0].sort_values("Δ log-odds").head(8)
            left, right = st.columns(2)
            with left:
                st.markdown("**Increased the score** (toward phishing)")
                if len(pos):
                    st.dataframe(pos.style.format({"Δ log-odds": "{:+.2f}"}), hide_index=True)
                else:
                    st.write("none")
            with right:
                st.markdown("**Decreased the score** (toward legit)")
                if len(neg):
                    st.dataframe(neg.style.format({"Δ log-odds": "{:+.2f}"}), hide_index=True)
                else:
                    st.write("none")
        st.caption("Explanation by occlusion: each word is removed in turn and the message is scored again. "
                   "The value is how much the log-odds of 'phishing' drop without that word (positive = the word "
                   "pushed toward phishing). It works for any model, but the values do not add up exactly to the "
                   "score, because a neural network combines words instead of simply adding their weights.")

        with st.expander("Does word order matter? (MLP vs RNN on the same words in another order)"):
            words = text.split()
            rng = np.random.default_rng(0)
            variants = {"original": text, "words reversed": " ".join(words[::-1]),
                        "words shuffled": " ".join(rng.permutation(words))}
            mlp, rnn = DETECTORS[("mlp", data)], DETECTORS[("rnn", data)]
            s_m, s_r = mlp.score(list(variants.values())), rnn.score(list(variants.values()))
            st.dataframe(pd.DataFrame({"MLP score": s_m, "RNN score": s_r, "message": list(variants.values())},
                                      index=list(variants)).style.format({"MLP score": "{:.3f}",
                                                                          "RNN score": "{:.3f}"}))
            st.caption("The MLP mostly sees which words are present, so its score barely moves (only the pairs of "
                       "neighbouring words change). The RNN reads the words in order, so its score can change more.")

# ---------------------------------------------------------------- threshold curve (validation data)
st.divider()
st.subheader("Precision / recall vs threshold")
y_val, s_val = det.val
curve = pr_curve(np.asarray(y_val), np.asarray(s_val))
at = curve.iloc[(curve.threshold - threshold).abs().argmin()]
k1, k2 = st.columns(2)
k1.metric("Precision at this threshold", f"{at.precision:.2f}")
k2.metric("Recall at this threshold", f"{at.recall:.2f}")
chart = (alt.Chart(curve.melt("threshold", var_name="metric", value_name="value")).mark_line().encode(
            x=alt.X("threshold:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", legend=alt.Legend(orient="bottom")))
         + alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(x="threshold:Q")
         ).properties(height=280)
st.altair_chart(chart)
st.caption(f"{model_name} trained on {data_name.lower()}: validation data ({len(y_val):,} messages held out from "
           "training). The test sets are not used here.")

with st.expander(f"Test-set results of this {model_name} at its default threshold {det.threshold:.2f}"):
    st.dataframe(pd.DataFrame(det.info["test"]).T[["precision", "recall", "f1", "pr_auc", "brier"]]
                 .style.format("{:.3f}"))
    st.caption("One trained model (seed 0). The averages over 5 seeds are in results/neural/comparison.txt.")

if ("mlp", "combined") in DETECTORS:
    st.divider()
    st.caption(REAL_CREDIT)
