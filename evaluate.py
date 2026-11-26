import glob
import json
import os
import re
import statistics

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF]"
)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def style_features(replies):
    n = len(replies)
    return {
        "mean_chars": statistics.mean(len(r) for r in replies),
        "median_words": statistics.median(len(r.split()) for r in replies),
        "emoji_rate": sum(1 for r in replies if EMOJI_RE.search(r)) / n,
        "lowercase_start": sum(1 for r in replies if r and r[0].islower()) / n,
        "ends_punct": sum(1 for r in replies if r.rstrip().endswith((".", "!", "?"))) / n,
        "multi_bubble": sum(1 for r in replies if "\n" in r) / n,
        "question": sum(1 for r in replies if "?" in r) / n,
    }


def main():
    paths = sorted(glob.glob("outputs/*.jsonl"))
    rows = {}
    real = None
    for path in paths:
        records = load(path)
        name = os.path.splitext(os.path.basename(path))[0]
        rows[name] = style_features([r["generated_reply"] for r in records if r["generated_reply"]])
        if real is None:
            real = style_features([r["real_reply"] for r in records])
    rows["REAL (me)"] = real

    cols = ["mean_chars", "median_words", "emoji_rate", "lowercase_start", "ends_punct", "multi_bubble", "question"]
    header = f"{'system':<12}" + "".join(f"{c:>16}" for c in cols)
    print(header)
    for name, feats in rows.items():
        line = f"{name:<12}"
        for c in cols:
            v = feats[c]
            line += f"{v:>16.1f}" if c in ("mean_chars", "median_words") else f"{v:>15.1%} "
        print(line)


if __name__ == "__main__":
    main()
