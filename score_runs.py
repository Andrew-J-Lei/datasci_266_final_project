import glob
import json
import os

import joblib
import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    vec, clf = joblib.load("processed/authorship.joblib")

    def score(replies):
        return float(np.mean(clf.predict_proba(vec.transform(replies))[:, 1]))

    real = [r["real_reply"] for r in load("results/run_001/baseline.jsonl")]
    print(f"{'run/system':<24}{'P(me)':>8}")
    print(f"{'REAL (me)':<24}{score(real):>8.3f}")
    for run_dir in sorted(glob.glob("results/run_*")):
        run = os.path.basename(run_dir)
        for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl"))):
            system = os.path.splitext(os.path.basename(path))[0]
            replies = [r["generated_reply"] for r in load(path) if r.get("generated_reply")]
            if replies:
                print(f"{run + '/' + system:<24}{score(replies):>8.3f}")


if __name__ == "__main__":
    main()
