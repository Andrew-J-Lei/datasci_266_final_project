import argparse
import random
from collections import defaultdict
from common import SEED, load_examples, run_system

K = 15


def sample_shots(train, k=K, seed=SEED):
    rng = random.Random(seed)
    by_conv = defaultdict(list)
    for ex in train:
        by_conv[ex["conversation"]].append(ex)
    convs = rng.sample(sorted(by_conv), min(k, len(by_conv)))
    shots = [rng.choice(by_conv[c]) for c in convs]
    rng.shuffle(shots)
    return shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--k", type=int, default=K)
    args = parser.parse_args()
    train = load_examples("processed/train.jsonl")
    shots = sample_shots(train, args.k)
    run_system("fewshot", get_shots=lambda ex: shots, split=args.split, limit=args.limit)


if __name__ == "__main__":
    main()
