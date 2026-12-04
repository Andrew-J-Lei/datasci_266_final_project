import argparse
from peft import PeftModel
from common import load_examples, load_model, run_system
from retrieval import EMBED_MODEL, K, build_index, make_get_shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--adapter", default="lora_adapter_266")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    train = load_examples("processed/train.jsonl")
    embedder = SentenceTransformer(EMBED_MODEL)
    embeddings = build_index(train, embedder)
    get_shots = make_get_shots(train, embeddings, embedder, args.k)

    tok, model = load_model()
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    run_system("hybrid", get_shots=get_shots, tok=tok, model=model, split=args.split, limit=args.limit)


if __name__ == "__main__":
    main()
