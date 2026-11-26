import argparse
import glob
import json
import os

import joblib
import numpy as np
import sacrebleu

SEED = 266
N_BOOT = 2000


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def bootstrap_ci(values, rng):
    values = np.asarray(values)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    args = parser.parse_args()

    vec, clf = joblib.load("processed/authorship.joblib")
    rng = np.random.default_rng(SEED)
    runs = [args.run] if args.run else sorted(os.path.basename(p) for p in glob.glob("results/run_*"))

    print(f"{'run/system':<22}{'BLEU':>7}{'chrF':>7}{'P(me)':>8}{'95% CI':>18}")
    shown_real = False
    for run in runs:
        paths = sorted(glob.glob(os.path.join("results", run, "*.jsonl")))
        for path in paths:
            system = os.path.splitext(os.path.basename(path))[0]
            records = load(path)
            hyps = [r["generated_reply"] for r in records]
            refs = [r["real_reply"] for r in records]
            if not shown_real:
                probs = clf.predict_proba(vec.transform(refs))[:, 1]
                lo, hi = bootstrap_ci(probs, rng)
                print(f"{'REAL (me)':<22}{'-':>7}{'-':>7}{probs.mean():>8.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}")
                shown_real = True
            bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
            chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
            probs = clf.predict_proba(vec.transform([h for h in hyps if h]))[:, 1]
            lo, hi = bootstrap_ci(probs, rng)
            print(f"{run + '/' + system:<22}{bleu:>7.2f}{chrf:>7.2f}{probs.mean():>8.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}")


if __name__ == "__main__":
    main()
