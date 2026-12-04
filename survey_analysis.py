import json
from collections import defaultdict

from scipy.stats import binomtest

EXCLUDE_NAMES = {"Literally me"}
CLOSE = {"Family", "Close friend"}


def main():
    rows = json.load(open("outputs/survey_results.json", encoding="utf-8"))["guesses"]
    rows = [r for r in rows if r["name"] not in EXCLUDE_NAMES]
    judges = sorted({(r["name"], r["relation"]) for r in rows})
    print(f"guesses: {len(rows)}  judges: {len(judges)}")

    def table(subset, label):
        by_sys = defaultdict(lambda: [0, 0])
        for r in subset:
            by_sys[r["system"]][0] += r["picked_real"]
            by_sys[r["system"]][1] += 1
        print(f"\n{label}")
        print("system        detected    n   rate   95% CI          p (>50%)")
        for s, (c, n) in sorted(by_sys.items(), key=lambda kv: kv[1][0] / kv[1][1]):
            t = binomtest(c, n, 0.5, alternative="greater")
            ci = binomtest(c, n).proportion_ci(0.95)
            print("%-12s %7d %5d %6.2f   [%.2f, %.2f]    %.4f" % (s, c, n, c / n, ci.low, ci.high, t.pvalue))

    table(rows, "ALL JUDGES")
    table([r for r in rows if r["relation"] in CLOSE], "KNOWS ME WELL (family + close friends)")
    table([r for r in rows if r["relation"] not in CLOSE], "KNOWS ME LESS")


if __name__ == "__main__":
    main()
