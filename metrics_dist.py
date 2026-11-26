import argparse
import glob
import json
import os
import random

import joblib
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SEED = 266


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def discriminator_auc(real, gen):
    X = real + gen
    y = [0] * len(real) + [1] * len(gen)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(clf, Xv, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    args = parser.parse_args()

    vec, clf = joblib.load("processed/authorship.joblib")

    def pme(texts):
        return clf.predict_proba(vec.transform(texts))[:, 1]

    runs = [args.run] if args.run else sorted(os.path.basename(p) for p in glob.glob("results/run_*"))

    first = load(sorted(glob.glob(os.path.join("results", runs[0], "*.jsonl")))[0])
    real = [r["real_reply"] for r in first]
    real_p = pme(real)

    rng = random.Random(SEED)
    dev = load("processed/dev.jsonl")
    dev_real = rng.sample([ex["reply"] for ex in dev], len(real))

    print(f"{'run/system':<22}{'W(Pme)':>8}{'AUC':>7}{'|AUC-.5|':>10}")
    w0 = wasserstein_distance(real_p, pme(dev_real))
    a0 = discriminator_auc(real, dev_real)
    print(f"{'REAL control':<22}{w0:>8.3f}{a0:>7.3f}{abs(a0 - 0.5):>10.3f}")

    for run in runs:
        for path in sorted(glob.glob(os.path.join("results", run, "*.jsonl"))):
            system = os.path.splitext(os.path.basename(path))[0]
            gen = [r["generated_reply"] for r in load(path) if r["generated_reply"]]
            w = wasserstein_distance(real_p, pme(gen))
            a = discriminator_auc(real, gen)
            print(f"{run + '/' + system:<22}{w:>8.3f}{a:>7.3f}{abs(a - 0.5):>10.3f}")


if __name__ == "__main__":
    main()
