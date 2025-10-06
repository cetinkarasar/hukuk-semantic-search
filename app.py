# app.py
import streamlit as st
import numpy as np
from src.utils import load_legal_nli
from src.search import search_similar

st.title("Türk Hukuku İçin Semantik Arama")
query = st.text_input("Dava özet girin:")

if query:
    dataset = load_legal_nli(split="train", sample_size=1000)
    texts = [x["hypothesis"] for x in dataset]
    embeddings = np.load("data/embeddings.npy")
    results = search_similar(query, embeddings, texts)

    for i, (text, score) in enumerate(results):
        st.write(f"**{i+1}. Benzerlik: {score:.2f}**")
        st.write(text)
        st.markdown("---")