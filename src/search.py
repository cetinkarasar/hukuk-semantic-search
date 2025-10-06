from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from src.embedding import get_embedding

def search_similar(query, embeddings, texts, top_k=5):
    query_emb = get_embedding(query).reshape(1, -1)
    scores = cosine_similarity(query_emb, embeddings)[0]
    top_k_indices = scores.argsort()[::-1][:top_k]
    return [(texts[i], scores[i]) for i in top_k_indices]