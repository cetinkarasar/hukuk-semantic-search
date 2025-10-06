# init_embeddings.py
from src.utils import load_legal_nli, generate_embeddings

# Veri setini yükle
dataset = load_legal_nli(split="train", sample_size=1000)

# Embedding'leri üret ve kaydet
generate_embeddings(dataset, save_path="data/embeddings.npy")