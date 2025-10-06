from datasets import load_dataset
import numpy as np
from src.embedding import get_embedding

def load_legal_nli(split="train", sample_size=1000):
    dataset = load_dataset("Turkish-NLI/legal_nli_TR_V1", split=split)
    return dataset.select(range(sample_size))

def generate_embeddings(dataset, save_path="../data/embeddings.npy"):
    texts = [x["hypothesis"] for x in dataset]
    embeddings = [get_embedding(text) for text in texts]
    np.save(save_path, embeddings)
    return embeddings