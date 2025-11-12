import streamlit as st
import pdfplumber
from transformers import pipeline
import warnings
import io

warnings.filterwarnings("ignore", message="Your input sequence length")

# Load model once
@st.cache_resource
def load_model():
    return pipeline("summarization", model="t5-base", device=0)

summarizer = load_model()

FIELD_PROMPTS = {
    "problem": "Summarize the problem this paper addresses: ",
    "approach": "Summarize the approach used: ",
    "findings": "Summarize the main findings: ",
    "limitations": "Summarize the limitations mentioned: "
}

# Streamlit UI
st.set_page_config(page_title="PDF Structured Summarizer", layout="wide")
st.title("📄 PDF Structured Summarizer")
st.write("Upload a PDF and get a structured summary extraction using T5 transformer model.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

def extract_text(pdf_bytes):
    text = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + " "
    return " ".join(text.split())

if uploaded_file is not None:
    st.info("Processing PDF...")

    pdf_bytes = uploaded_file.read()
    text = extract_text(pdf_bytes)

    if not text:
        st.error("No text could be extracted from the PDF.")
        st.stop()

    st.success("Text extracted successfully!")

    # Take first chunk (avoid model cutoff)
    chunk = text[:4500]

    results = {}

    progress = st.progress(0)
    step = 0

    for field, prompt in FIELD_PROMPTS.items():
        step += 25
        progress.progress(step)

        out = summarizer(
            prompt + chunk,
            max_length=250,
            min_length=50,
            do_sample=False
        )

        results[field] = out[0]["summary_text"]

    st.subheader("📌 Structured Summary Output")
    st.json(results)
