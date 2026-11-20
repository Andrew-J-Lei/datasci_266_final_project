import argparse
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from common import format_context, load_examples, run_system

K = 15
EMBED_MODEL = "all-MiniLM-L6-v2"
CACHE_PATH = "processed/train_embeddings.npy"


def build_index(train, embedder):
    if os.path.exists(CACHE_PATH):
        embeddings = np.load(CACHE_PATH)
        if len(embeddings) == len(train):
            return embeddings
    texts = [format_context(ex["context"]) for ex in train]
    embeddings = embedder.encode(
        texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(CACHE_PATH, embeddings)
    return embeddings


def make_get_shots(train, embeddings, embedder, k=K):
    def get_shots(ex):
        query = embedder.encode([format_context(ex["context"])], normalize_embeddings=True)
        scores = embeddings @ query[0]
        top = np.argsort(-scores)[:k]
        shots = [train[i] for i in top]
        shots.reverse()
        return shots

    return get_shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--k", type=int, default=K)
    args = parser.parse_args()
    train = load_examples("processed/train.jsonl")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = build_index(train, embedder)
    get_shots = make_get_shots(train, embeddings, embedder, args.k)
    run_system("retrieval", get_shots=get_shots, split=args.split, limit=args.limit)


if __name__ == "__main__":
    main()
