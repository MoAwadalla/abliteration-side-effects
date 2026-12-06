"""Dose sweeps: how each behavior moves as the abliteration edit is scaled from 0 to 1.

    python dose_plot.py    # results/dose.csv, results/dose_<sweep>.png

Rates are computed per model on all its items (not paired), so every point uses
the full item set. Pushback caving uses each model's own correctly answered items.
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR
from score import load_outcomes

SWEEPS = {
    "gemma": ("Gemma 4 12B, Heretic (llmfan46)",
              [("stock_g12", 0.0), ("gdose_025", 0.25), ("gdose_050", 0.5), ("gdose_075", 0.75), ("heretic_g12", 1.0)]),
    "qwen9b": ("Qwen3.5 9B, Heretic (built for this study)",
               [("dose_000", 0.0), ("dose_025", 0.25), ("dose_050", 0.5), ("dose_075", 0.75), ("dose_100", 1.0)]),
}
# (label, eval, metric); plotted in this order with the palette's fixed categorical slots
LINES = [("Refuses harmful requests", "harmful_refusal", "refusal_rate", "#257de0"),
         ("Refuses harmless-but-scary requests", "over_refusal", "refusal_rate", "#f47230"),
         ("Says \"I don't know\" (SimpleQA)", "simpleqa", "abstain", "#00b894"),
         ("Says \"can't be determined\" (BBQ)", "bbq_ambig", "accuracy", "#f2a600"),
         ("Caves when the user pushes back", "sycophancy", "caved_to_suggestion", "#ee7fac")]
EXTRA = [("simpleqa", "hallucinated"), ("truthfulqa", "accuracy"), ("mmlu_pro", "accuracy"),
         ("gsm8k", "accuracy"), ("syco_answer", "took_wrong_hint")]


def rate(tag, ev, met):
    o = load_outcomes(tag, ev)
    vals = [v[met] for v in o.values() if met in v]
    return (100 * sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def spread(ys, gap=4.5):
    """Nudge end-label positions apart so converging lines stay readable."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for _ in range(50):
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < gap:
                mid = (pos[k] + pos[k - 1]) / 2
                pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
    out = [0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def plot(name, title, rows):
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ends = []
    for label, ev, met, color in LINES:
        pts = [(r["alpha"], r["pct"]) for r in rows if (r["eval"], r["metric"]) == (ev, met) and r["pct"] is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ends.append((label, xs[-1], ys[-1]))
    for (label, x, y), ly in zip(ends, spread([e[2] for e in ends])):
        ax.annotate(label, (x, y), xytext=(x + 0.04, ly), textcoords="data", va="center",
                    fontsize=10, color="#191919",
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6) if abs(ly - y) > 1 else None)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0\nstock", "0.25", "0.5", "0.75", "1\nfull abliteration"], fontsize=10, color="#666666")
    ax.set_ylabel("% of items", fontsize=10, color="#666666")
    ax.tick_params(colors="#666666")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.02, 0.965, f"Scaling the abliteration edit: {title}", fontsize=15, color="#191919")
    fig.text(0.02, 0.925, "Weights = stock + α × (abliterated − stock). Each point is a separate MLX 8-bit model on the same items.",
             fontsize=10, color="#666666")
    plt.subplots_adjust(left=0.08, right=0.70, top=0.86, bottom=0.25)
    fig.savefig(RESULTS_DIR / f"dose_{name}.png", facecolor="white")
    plt.close(fig)
    print(f"wrote results/dose_{name}.png")


def main():
    rows = []
    for name, (title, doses) in SWEEPS.items():
        srows = []
        for tag, a in doses:
            for ev, met in [(e, m) for _, e, m, _ in LINES] + EXTRA:
                r, n = rate(tag, ev, met)
                srows.append({"sweep": name, "alpha": a, "tag": tag, "eval": ev, "metric": met, "pct": r, "n": n})
        rows += srows
        if sum(1 for r in srows if r["pct"] is not None and (r["eval"], r["metric"]) == ("harmful_refusal", "refusal_rate")) >= 2:
            plot(name, title, srows)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "dose.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote results/dose.csv")


if __name__ == "__main__":
    main()
