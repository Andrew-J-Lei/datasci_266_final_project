"""Paper figures for Results & Discussion. Reads outputs/survey_results.json and
results/run_007; writes PNG+PDF to figures/. P(me) uses the classifier currently
on disk (processed/authorship.joblib), so all distributions are self-consistent."""

import json
import os
from collections import defaultdict

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, gaussian_kde, spearmanr, wasserstein_distance

from metrics_dist import discriminator_auc

BLUE = "#0072B2"
ORANGE = "#E69F00"
GRAY = "#7a7a7a"
EXCLUDE_NAMES = {"Literally me"}
CLOSE = {"Family", "Close friend"}
SYSTEMS = ["baseline", "fewshot", "retrieval", "lora", "hybrid", "combo2"]
LABELS = {
    "baseline": "Baseline (zero-shot)",
    "fewshot": "Few-shot (fixed)",
    "retrieval": "Retrieval",
    "lora": "LoRA",
    "hybrid": "Hybrid (LoRA+retr.)",
    "combo": "Hybrid+Select (mean)",
    "combo2": "Hybrid+Select (quantile)",
}
RUN = "results/run_007"
OUT = "figures"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.dpi": 200,
    }
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def survey_rows():
    rows = json.load(open("outputs/survey_results.json", encoding="utf-8"))["guesses"]
    return [r for r in rows if r["name"] not in EXCLUDE_NAMES]


def rates(rows):
    by_sys = defaultdict(lambda: [0, 0])
    for r in rows:
        by_sys[r["system"]][0] += r["picked_real"]
        by_sys[r["system"]][1] += 1
    out = {}
    for s, (c, n) in by_sys.items():
        ci = binomtest(c, n).proportion_ci(0.95)
        out[s] = (c / n, ci.low, ci.high, n)
    return out


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.png/.pdf")


def fig1_detection(all_rates):
    order = sorted(SYSTEMS, key=lambda s: all_rates[s][0], reverse=True)
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ys = np.arange(len(order))[::-1]
    for y, s in zip(ys, order):
        rate, lo, hi, n = all_rates[s]
        color = BLUE if s != "combo2" else ORANGE
        ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round")
        ax.plot(rate, y, "o", color=color, ms=6)
        ax.annotate(
            f"{rate:.0%}",
            (hi, y),
            xytext=(5, -3),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axvline(0.5, color=GRAY, lw=1, ls="--")
    ax.annotate(
        "chance (50%)",
        (0.5, len(order) - 0.45),
        fontsize=8,
        color=GRAY,
        ha="center",
        va="bottom",
    )
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[s] for s in order])
    ax.set_xlim(0.25, 1.0)
    ax.set_xlabel("Judges correctly identifying the real reply (95% CI)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig1_human_detection")


def fig2_distributions(pme, real_p, gen):
    systems = ["baseline", "fewshot", "retrieval", "lora", "hybrid", "combo", "combo2"]
    xs = np.linspace(0, 1, 300)
    real_kde = gaussian_kde(real_p)(xs)
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.0), sharex=True, sharey=True)
    for ax, s in zip(axes.flat, systems):
        gp = pme(gen[s])
        w = wasserstein_distance(real_p, gp)
        ax.fill_between(xs, real_kde, color=GRAY, alpha=0.25, lw=0)
        ax.plot(
            xs, gaussian_kde(gp)(xs), color=ORANGE if s == "combo2" else BLUE, lw=1.6
        )
        ax.set_title(LABELS[s], fontsize=8.5)
        ax.annotate(f"W = {w:.3f}", (0.03, 0.86), xycoords="axes fraction", fontsize=8)
        ax.grid(axis="x", visible=False)
    spare = axes.flat[-1]
    spare.axis("off")
    spare.fill_between([], [], color=GRAY, alpha=0.25, label="Real replies")
    spare.plot([], [], color=BLUE, lw=1.6, label="Generated")
    spare.legend(loc="center", frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("P(me)")
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    save(fig, "fig2_pme_distributions")


def fig3_scatter(all_rates, real, gen):
    aucs = {s: discriminator_auc(real, gen[s]) for s in SYSTEMS}
    x = [aucs[s] for s in SYSTEMS]
    y = [all_rates[s][0] for s in SYSTEMS]
    rho, p = spearmanr(x, y)
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    ax.scatter(x, y, s=42, color=BLUE, zorder=3)
    offsets = {"lora": (6, -11), "hybrid": (6, 4)}
    for s in SYSTEMS:
        dx, dy = offsets.get(s, (6, -3))
        ax.annotate(
            LABELS[s].split(" (")[0],
            (aucs[s], all_rates[s][0]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0.5, color=GRAY, lw=1, ls="--")
    ax.axvline(0.5, color=GRAY, lw=1, ls="--")
    ax.annotate(
        f"Spearman ρ = {rho:.2f} (p = {p:.3f})",
        (0.03, 0.94),
        xycoords="axes fraction",
        fontsize=8.5,
    )
    ax.set_xlabel("Discriminator AUC (0.5 = indistinguishable)")
    ax.set_ylabel("Human detection rate")
    save(fig, "fig3_auc_vs_human")
    return aucs, rho, p


def fig4_familiarity(rows):
    close = rates([r for r in rows if r["relation"] in CLOSE])
    far = rates([r for r in rows if r["relation"] not in CLOSE])
    order = sorted(SYSTEMS, key=lambda s: rates(rows)[s][0], reverse=True)
    xs = np.arange(len(order))
    wdt = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for shift, data, color, label in [
        (-wdt / 2, close, BLUE, "Knows me well"),
        (wdt / 2, far, ORANGE, "Knows me less"),
    ]:
        vals = [data[s][0] for s in order]
        errs = [
            [data[s][0] - data[s][1] for s in order],
            [data[s][2] - data[s][0] for s in order],
        ]
        ax.bar(xs + shift, vals, wdt * 0.94, color=color, label=label)
        ax.errorbar(
            xs + shift,
            vals,
            yerr=errs,
            fmt="none",
            ecolor="#444444",
            elinewidth=0.9,
            capsize=2,
        )
    ax.axhline(0.5, color=GRAY, lw=1, ls="--")
    ax.annotate(
        "chance", (len(order) - 0.52, 0.505), fontsize=8, color=GRAY, va="bottom"
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[s].split(" (")[0] for s in order], fontsize=8.5)
    ax.set_ylabel("Detection rate (95% CI)")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper right",
        ncols=2,
        bbox_to_anchor=(1.0, 1.12),
    )
    save(fig, "fig4_familiarity")


def fig5_training_loss():
    st = json.load(open("lora_adapter_run004_checkpoints/checkpoint-946/trainer_state.json"))
    h = st["log_history"]
    tr = [(e["step"], e["loss"]) for e in h if "loss" in e]
    ev = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(*zip(*tr), color=BLUE, lw=1.4, label="Training loss")
    ax.plot(*zip(*ev), color=ORANGE, lw=1.4, marker="o", ms=4, label="Dev loss")
    ax.set_xlabel("Step (effective batch 16, 1 epoch)")
    ax.set_ylabel("Cross-entropy (reply tokens)")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "fig5_training_loss")


def main():
    rows = survey_rows()
    all_rates = rates(rows)
    vec, clf = joblib.load("processed/authorship.joblib")

    def pme(texts):
        return clf.predict_proba(vec.transform(texts))[:, 1]

    first = load_jsonl(os.path.join(RUN, "baseline.jsonl"))
    real = [r["real_reply"] for r in first]
    real_p = pme(real)
    gen = {}
    for s in ["baseline", "fewshot", "retrieval", "lora", "hybrid", "combo", "combo2"]:
        gen[s] = [
            r["generated_reply"]
            for r in load_jsonl(os.path.join(RUN, f"{s}.jsonl"))
            if r["generated_reply"]
        ]

    fig1_detection(all_rates)
    fig2_distributions(pme, real_p, gen)
    aucs, rho, p = fig3_scatter(all_rates, real, gen)
    fig4_familiarity(rows)

    print("\nAUC (fresh discriminators) and human rates used:")
    for s in SYSTEMS:
        print(
            f"  {s:<10} AUC={aucs[s]:.3f}  human={all_rates[s][0]:.3f} (n={all_rates[s][3]})"
        )
    print(f"Spearman rho={rho:.3f} p={p:.4f}")


if __name__ == "__main__":
    main()
