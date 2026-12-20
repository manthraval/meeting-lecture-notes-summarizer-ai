"""
AI Meeting / Lecture Notes Summarizer
-------------------------------------
Two engines:
  1. IBM watsonx.ai (Granite LLM)  - generative summary, key points, action items
  2. Offline NLP engine (TF-IDF)   - works with no API key (extractive summary)

Run:  streamlit run app.py
"""
import io
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="AI Notes Summarizer", page_icon="📝", layout="wide")

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meetings_dataset.csv")
    return pd.read_csv(path)


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+|\n+", clean_text(text))
    return [p.strip() for p in parts if len(p.strip().split()) >= 4]


def read_pdf(file) -> str:
    from pypdf import PdfReader
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


# ----------------------------------------------------------------------------
# Offline NLP engine (TF-IDF sentence ranking)
# ----------------------------------------------------------------------------
ACTION_PATTERN = re.compile(
    r"\b(will|shall|need to|needs to|must|should|please|action item|follow up|"
    r"responsible|assign|deadline|submit|prepare|complete|send|confirm|review|"
    r"fix|update|share|research|create)\b",
    re.IGNORECASE,
)
TIME_PATTERN = re.compile(
    r"\b(today|tomorrow|tonight|monday|tuesday|wednesday|thursday|friday|saturday|"
    r"sunday|next week|this week|end of (the )?(day|week)|by the \w+)\b",
    re.IGNORECASE,
)


def rank_sentences(sentences):
    """Score each sentence by the mean TF-IDF weight of its words."""
    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(sentences)
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    counts = np.maximum(np.asarray((matrix > 0).sum(axis=1)).ravel(), 1)
    return sums / counts, vec, matrix


def offline_summarize(text, summary_sentences=4, key_points=5, top_keywords=10):
    sentences = split_sentences(text)
    if len(sentences) <= summary_sentences:
        return {"summary": " ".join(sentences), "key_points": sentences,
                "actions": [], "keywords": [], "sentences": sentences}

    scores, vec, matrix = rank_sentences(sentences)

    def top_n(n):
        idx = sorted(np.argsort(scores)[::-1][:n])  # keep original order
        return [sentences[i] for i in idx]

    # Action items: sentences with an action verb AND (a deadline OR a name-like cue)
    actions = [s for s in sentences if ACTION_PATTERN.search(s) and
               (TIME_PATTERN.search(s) or re.search(r"\b[A-Z][a-z]+ (will|needs|must|is responsible)", s))]

    # Keywords: highest total TF-IDF weight across the document
    weights = np.asarray(matrix.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(weights)[::-1][:top_keywords]
    keywords = list(zip(terms[order], weights[order]))

    return {
        "summary": " ".join(top_n(summary_sentences)),
        "key_points": top_n(key_points),
        "actions": actions,
        "keywords": keywords,
        "sentences": sentences,
        "scores": scores,
    }


# ----------------------------------------------------------------------------
# IBM watsonx.ai engine
# ----------------------------------------------------------------------------
def watson_summarize(text, api_key, project_id, url, model_id, doc_type):
    """Calls IBM watsonx.ai through its REST API (no IBM SDK needed)."""
    import requests

    # Step 1: exchange the IBM Cloud API key for a short-lived access token
    token_resp = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key},
        timeout=30,
    )
    token_resp.raise_for_status()
    token = token_resp.json()["access_token"]

    # Step 2: ask the Granite model to write the notes
    prompt = f"""You are an expert assistant that writes clear notes from a {doc_type} transcript.
Read the transcript and reply in Markdown using exactly these three headings:

## Summary
(3-5 sentences)

## Key Points
(5-7 short bullet points)

## Action Items
(bullet list in the form "Person - task - deadline"; write "None" if there are none)

Transcript:
\"\"\"
{text[:12000]}
\"\"\"

Notes:
"""
    resp = requests.post(
        f"{url.rstrip('/')}/ml/v1/text/generation?version=2023-05-29",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "Accept": "application/json"},
        json={
            "model_id": model_id,
            "project_id": project_id,
            "input": prompt,
            "parameters": {"decoding_method": "greedy", "max_new_tokens": 600,
                           "min_new_tokens": 60, "repetition_penalty": 1.05},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["results"][0]["generated_text"]


# ----------------------------------------------------------------------------
# Evaluation metric (ROUGE-1 F1, implemented manually)
# ----------------------------------------------------------------------------
def rouge1_f1(candidate: str, reference: str) -> float:
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    c, r = tok(candidate), tok(reference)
    if not c or not r:
        return 0.0
    from collections import Counter
    overlap = sum((Counter(c) & Counter(r)).values())
    if overlap == 0:
        return 0.0
    p, rec = overlap / len(c), overlap / len(r)
    return 2 * p * rec / (p + rec)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("📝 AI Meeting / Lecture Notes Summarizer")
st.caption("Turn long transcripts into a summary, key points and action items - "
           "powered by IBM watsonx.ai (Granite) with an offline NLP fallback.")

df = load_dataset()

with st.sidebar:
    st.header("⚙️ Settings")
    engine = st.radio("Summarization engine",
                      ["Offline NLP (TF-IDF)", "IBM watsonx.ai (Granite)"])
    doc_type = st.selectbox("Document type", ["meeting", "lecture"])

    if engine.startswith("Offline"):
        n_sum = st.slider("Summary sentences", 2, 8, 4)
        n_key = st.slider("Key points", 3, 10, 5)
    else:
        st.markdown("Get credentials from IBM Cloud → watsonx.ai.")
        api_key = st.text_input("IBM Cloud API key", type="password",
                                value=os.getenv("WATSONX_APIKEY", ""))
        project_id = st.text_input("watsonx Project ID",
                                   value=os.getenv("WATSONX_PROJECT_ID", ""))
        url = st.text_input("Service URL",
                            value=os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"))
        model_id = st.text_input("Model ID", value="ibm/granite-3-8b-instruct")

tab_input, tab_data = st.tabs(["Summarize", "Dataset & Evaluation"])

with tab_input:
    source = st.radio("Input source", ["Paste text", "Upload file (.txt / .pdf)", "Sample from dataset"],
                      horizontal=True)
    text, reference = "", None

    if source == "Paste text":
        text = st.text_area("Paste transcript here", height=250)
    elif source.startswith("Upload"):
        up = st.file_uploader("Upload a transcript", type=["txt", "pdf"])
        if up is not None:
            text = read_pdf(up) if up.name.lower().endswith(".pdf") else up.read().decode("utf-8", "ignore")
            st.text_area("Extracted text", text, height=200)
    else:
        choice = st.selectbox("Choose a sample", df["title"])
        row = df[df["title"] == choice].iloc[0]
        text, reference = row["transcript"], row["reference_summary"]
        st.text_area("Transcript", text, height=220)

    if st.button("✨ Generate Notes", type="primary"):
        if len(text.split()) < 30:
            st.warning("Please provide at least ~30 words of text.")
            st.stop()

        words = len(text.split())
        st.info(f"Input length: **{words}** words")

        if engine.startswith("Offline"):
            res = offline_summarize(text, n_sum, n_key)
            c1, c2 = st.columns([3, 2])
            with c1:
                st.subheader("📌 Summary")
                st.write(res["summary"])
                st.subheader("🔑 Key Points")
                for p in res["key_points"]:
                    st.markdown(f"- {p}")
                st.subheader("✅ Action Items")
                if res["actions"]:
                    for a in res["actions"]:
                        st.markdown(f"- {a}")
                else:
                    st.write("No action items detected.")
            with c2:
                if res["keywords"]:
                    st.subheader("🏷️ Top Keywords")
                    kdf = pd.DataFrame(res["keywords"], columns=["keyword", "weight"])
                    st.plotly_chart(px.bar(kdf.iloc[::-1], x="weight", y="keyword", orientation="h"),
                                    use_container_width=True)
            output_md = (f"# Notes\n\n## Summary\n{res['summary']}\n\n## Key Points\n" +
                         "\n".join(f"- {p}" for p in res["key_points"]) +
                         "\n\n## Action Items\n" + "\n".join(f"- {a}" for a in res["actions"]))
            summary_for_eval = res["summary"]
        else:
            if not (api_key and project_id):
                st.error("Enter your IBM API key and Project ID in the sidebar "
                         "(or switch to the Offline engine).")
                st.stop()
            with st.spinner("Calling IBM watsonx.ai ..."):
                try:
                    output_md = watson_summarize(text, api_key, project_id, url, model_id, doc_type)
                except Exception as e:  # noqa: BLE001
                    st.error(f"watsonx.ai error: {e}")
                    st.stop()
            st.markdown(output_md)
            summary_for_eval = output_md

        if reference:
            score = rouge1_f1(summary_for_eval, reference)
            st.metric("ROUGE-1 F1 vs. reference summary", f"{score:.2f}")

        st.download_button("⬇️ Download notes (.md)", output_md, file_name="notes.md")

with tab_data:
    st.subheader("Project dataset (meetings_dataset.csv)")
    st.dataframe(df, use_container_width=True)

    if st.button("Evaluate offline engine on whole dataset"):
        results = []
        for _, r in df.iterrows():
            out = offline_summarize(r["transcript"], 3)
            results.append({"title": r["title"], "type": r["type"],
                            "ROUGE-1 F1": round(rouge1_f1(out["summary"], r["reference_summary"]), 3)})
        rdf = pd.DataFrame(results)
        st.dataframe(rdf, use_container_width=True)
        st.metric("Average ROUGE-1 F1", f"{rdf['ROUGE-1 F1'].mean():.3f}")
        st.plotly_chart(px.bar(rdf, x="title", y="ROUGE-1 F1", color="type"), use_container_width=True)
