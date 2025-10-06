# Türk Hukuku İçin Semantik Arama

Bu proje, Türkçe hukuki metinler üzerinde semantik arama yapabilen bir Streamlit uygulamasıdır. Kullanıcılar doğal dilde dava özetleri girerek benzer hukuki metinleri bulabilir.

## Özellikler
- Hugging Face veri seti: `Turkish-NLI/legal_nli_TR_V1`
- Embedding modeli: `dbmdz/bert-base-turkish-cased`
- Semantic search: cosine similarity
- Arayüz: Streamlit

## Kurulum
```bash
pip install -r requirements.txt
python init_embeddings.py
python -m streamlit run app.py

----------------------------------------------
# Semantic Search for Turkish Law

This project is a Streamlit application that enables semantic search over Turkish legal texts. Users can enter case summaries in natural language and retrieve similar legal documents based on meaning.

## Features
- Hugging Face dataset: `Turkish-NLI/legal_nli_TR_V1`
- Embedding model: `dbmdz/bert-base-turkish-cased`
- Semantic search using cosine similarity
- Interactive interface built with Streamlit

## Installation
```bash
pip install -r requirements.txt
python init_embeddings.py
python -m streamlit run app.py