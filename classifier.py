import json
import random

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

SEED = 266


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def texts(split):
    examples = load(f"processed/{split}.jsonl")
    mine = list(dict.fromkeys(ex["reply"] for ex in examples))
    others = list(dict.fromkeys(
        t["text"] for ex in examples for t in ex["context"] if t["sender"] != "me"
    ))
    return mine, others


def balance(mine, others, rng):
    n = min(len(mine), len(others))
    return rng.sample(mine, n), rng.sample(others, n)


def main():
    rng = random.Random(SEED)
    mine, others = balance(*texts("train"), rng)
    X = mine + others
    y = [1] * len(mine) + [0] * len(others)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200000)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xv, y)

    dev_mine, dev_others = balance(*texts("dev"), rng)
    Xd = vec.transform(dev_mine + dev_others)
    yd = [1] * len(dev_mine) + [0] * len(dev_others)
    p = clf.predict_proba(Xd)[:, 1]
    print(f"train size: {len(X)}, dev size: {len(yd)}")
    print(f"dev accuracy: {accuracy_score(yd, p > 0.5):.3f}, dev auc: {roc_auc_score(yd, p):.3f}")
    joblib.dump((vec, clf), "processed/authorship.joblib")
    print("saved -> processed/authorship.joblib")


if __name__ == "__main__":
    main()
