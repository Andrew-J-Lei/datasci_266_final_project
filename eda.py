import json
import re
import statistics
from collections import Counter

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F02F\U00002700-\U000027BF\U0001F900-\U0001F9FF❤️]"
)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stats(examples, label):
    replies = [ex["reply"] for ex in examples]
    lengths = [len(r) for r in replies]
    words = [len(r.split()) for r in replies]
    emoji_rate = sum(1 for r in replies if EMOJI_RE.search(r)) / len(replies)
    lower_start = sum(1 for r in replies if r[0].islower()) / len(replies)
    multi_bubble = sum(1 for ex in examples if ex["n_bubbles"] > 1) / len(examples)
    end_punct = sum(1 for r in replies if r.rstrip().endswith((".", "!", "?"))) / len(replies)
    question = sum(1 for r in replies if "?" in r) / len(replies)

    print(f"--- {label} ({len(examples)} examples) ---")
    print(f"chars: mean {statistics.mean(lengths):.1f}, median {statistics.median(lengths)}")
    print(f"words: mean {statistics.mean(words):.1f}, median {statistics.median(words)}")
    print(f"emoji in reply: {emoji_rate:.1%}")
    print(f"starts lowercase: {lower_start:.1%}")
    print(f"ends with punctuation: {end_punct:.1%}")
    print(f"contains question mark: {question:.1%}")
    print(f"multi-bubble replies: {multi_bubble:.1%}")
    print()


def top_tokens(examples, n=30):
    counter = Counter()
    for ex in examples:
        counter.update(re.findall(r"[a-z']+", ex["reply"].lower()))
    print("top tokens:", ", ".join(w for w, _ in counter.most_common(n)))
    print()


def per_conversation(examples, n=15):
    counter = Counter(ex["conversation"] for ex in examples)
    print("top conversations by examples:")
    for conv, c in counter.most_common(n):
        print(f"  {conv}: {c}")
    print()


def main():
    train = load("processed/train.jsonl")
    dev = load("processed/dev.jsonl")
    test = load("processed/test.jsonl")

    stats(train, "train")
    stats(dev, "dev")
    stats(test, "test")
    top_tokens(train)
    per_conversation(train)

    print("sample examples:")
    for ex in train[::len(train) // 3][:3]:
        print(f"[{ex['conversation']}]")
        for t in ex["context"][-3:]:
            print(f"  {t['sender']}: {t['text'][:120]}")
        print(f"  >>> me: {ex['reply'][:200]}")
        print()


if __name__ == "__main__":
    main()
