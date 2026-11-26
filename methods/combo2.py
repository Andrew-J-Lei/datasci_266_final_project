import argparse
import json
import os

import joblib
import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer

from common import (
    OUT_DIR,
    SEED,
    build_messages,
    format_context,
    generate_reply,
    load_examples,
    load_model,
    test_subset,
)
from retrieval import EMBED_MODEL, build_index

K_SAME = 8
K_GLOBAL = 7
N_CANDIDATES = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--adapter", default="lora_adapter_run004")
    args = parser.parse_args()

    train = load_examples("processed/train.jsonl")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = build_index(train, embedder)
    conv_arr = np.array([ex["conversation"] for ex in train])
    vec, clf = joblib.load("processed/authorship.joblib")

    dev = load_examples("processed/dev.jsonl")
    dev_probs = clf.predict_proba(vec.transform([ex["reply"] for ex in dev]))[:, 1]
    rng = np.random.default_rng(SEED)

    tok, model = load_model()
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    examples = test_subset(args.split, args.limit)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "combo2.jsonl")
    torch.manual_seed(SEED)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            q = embedder.encode([format_context(ex["context"])], normalize_embeddings=True)[0]
            scores = embeddings @ q
            same = np.where(conv_arr == ex["conversation"])[0]
            other = np.where(conv_arr != ex["conversation"])[0]
            same_top = same[np.argsort(-scores[same])][:K_SAME]
            other_top = other[np.argsort(-scores[other])][:K_GLOBAL]
            idxs = list(other_top[::-1]) + list(same_top[::-1])
            shots = [train[j] for j in idxs]
            messages = build_messages(ex["context"], shots)
            candidates = [generate_reply(tok, model, messages) for _ in range(N_CANDIDATES)]
            probs = clf.predict_proba(vec.transform(candidates))[:, 1]
            target = float(rng.choice(dev_probs))
            best = candidates[int(np.argmin(np.abs(probs - target)))]
            record = {
                "system": "combo2",
                "conversation": ex["conversation"],
                "context": ex["context"],
                "real_reply": ex["reply"],
                "generated_reply": best,
                "candidates": candidates,
                "candidate_probs": [float(p) for p in probs],
                "target_p": target,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                print(f"combo2: {i + 1}/{len(examples)}")
    print(f"combo2: wrote {len(examples)} generations -> {out_path}")


if __name__ == "__main__":
    main()
