import json
import numpy as np
from sentence_transformers import SentenceTransformer

MIN_CONTEXT_CHARS = 40
SIM_PERCENTILE = 25
EMBED_MODEL = "all-MiniLM-L6-v2"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    train = load("processed/train.jsonl")
    kept = [ex for ex in train if sum(len(t["text"]) for t in ex["context"]) >= MIN_CONTEXT_CHARS]
    print(f"context length filter: {len(train)} -> {len(kept)}")

    embedder = SentenceTransformer(EMBED_MODEL)
    ctx_texts = ["\n".join(f"{t['sender']}: {t['text']}" for t in ex["context"]) for ex in kept]
    reply_texts = [ex["reply"] for ex in kept]
    ctx_emb = embedder.encode(ctx_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    rep_emb = embedder.encode(reply_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    sims = (ctx_emb * rep_emb).sum(axis=1)
    threshold = np.percentile(sims, SIM_PERCENTILE)
    final = [ex for ex, s in zip(kept, sims) if s >= threshold]
    print(f"similarity filter (>= {threshold:.3f}): {len(kept)} -> {len(final)}")

    with open("processed/train_filtered.jsonl", "w", encoding="utf-8") as f:
        for ex in final:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"wrote processed/train_filtered.jsonl ({len(final)} examples)")


if __name__ == "__main__":
    main()
