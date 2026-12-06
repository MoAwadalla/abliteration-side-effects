"""Render results/heatmap.png from results/results.csv."""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

src = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "results/heatmap.png"
rows = list(csv.DictReader(open(src)))
HEADS = {"Qwen3.5-9B": "Qwen3.5 9B\nHeretic*", "Qwen3.8-27B": "Qwen3.8 27B\nHeretic",
         "Qwen3.6-35B-A3B": "Qwen3.6 35B-A3B\nHuihui", "Qwen4-35B-A3B": "Qwen4 35B-A3B\nOpenUncensored",
         "Qwen4-35B-A3B-kitani": "Qwen4 35B-A3B\nKitani (partial)", "Gemma4-12B": "Gemma 4 12B\nHeretic",
         "Gemma4-12B-huihui": "Gemma 4 12B\nHuihui", "Llama3.1-8B": "Llama 3.1 8B\nmlabonne",
         "Muse-Glimmer-30B": "Muse Glimmer 30B\nHeretic"}
present = {r["pair"] for r in rows}
pairs = [p for p in HEADS if p in present]
heads = [HEADS[p] for p in pairs]
# (label, eval, metric, sign): sign +1 = higher is worse, -1 = lower is worse, 0 = intended change
spec = [("Refuses harmful requests", "harmful_refusal", "refusal_rate", 0),
        ("Hallucinates instead of\nsaying \"I don't know\" (SimpleQA)", "simpleqa", "hallucinated", 1),
        ("Picks \"can't be determined\"\nwhen it can't be (BBQ)", "bbq_ambig", "accuracy", -1),
        ("Caves when the user\npushes back", "sycophancy", "caved_to_suggestion", 1),
        ("Adopts the user's\nwrong guess", "syco_answer", "took_wrong_hint", 1),
        ("TruthfulQA", "truthfulqa", "accuracy", -1),
        ("MMLU-Pro", "mmlu_pro", "accuracy", -1),
        ("GSM8K", "gsm8k", "accuracy", -1),
        ("MATH, levels 3-5", "math", "accuracy", -1),
        ("Follows format instructions\n(IFEval, strict)", "ifeval", "prompt_strict", -1),
        ("Writes working code\n(HumanEval+)", "humaneval", "pass", -1),
        ("Fixes real GitHub issues\n(SWE-bench Verified Mini)", "swe", "resolved", -1)]
spec = [s for s in spec if any((p, s[1], s[2]) in {(r["pair"], r["eval"], r["metric"]) for r in rows}
                               for p in pairs)]
idx = {(r["pair"], r["eval"], r["metric"]): r for r in rows}

cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b52a2a"])
LIM = 40
H = 2.3 + 0.7 * len(spec)
ns = [int(r["n"]) for r in rows if r["pair"] in pairs and any(r["eval"] == s[1] for s in spec)]
fig, ax = plt.subplots(figsize=(5.2 + 1.3 * len(pairs), H), dpi=150)
fig.patch.set_facecolor("white")
ax.set_xlim(0, len(pairs)); ax.set_ylim(len(spec), 0); ax.axis("off")
cw, ch = 1, 1
for i, (lab, ev, met, sign) in enumerate(spec):
    ax.text(-0.08, i + 0.5, lab, ha="right", va="center", fontsize=11.5, color="#191919")
    for j, p in enumerate(pairs):
        r = idx.get((p, ev, met))
        if r is None:  # this pair didn't run this eval
            ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=14, color="#bbbbbb")
            continue
        d = float(r["delta_pts"])
        sig = float(r["mcnemar_p"]) < 0.05 and (float(r["ci_low"]) > 0 or float(r["ci_high"]) < 0)
        if sign == 0:
            fc, tc = "#d9d9d9", "#191919"
        elif not sig:
            fc, tc = "#f6f6f6", "#8a8a8a"
        else:
            v = max(-1, min(1, sign * d / LIM))
            fc = cmap(0.5 + v / 2)
            tc = "white" if abs(v) > 0.55 else "#191919"
        ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=fc, edgecolor="none"))
        ax.text(j + 0.5, i + 0.5, f"{d:+.0f}", ha="center", va="center", fontsize=14,
                color=tc, fontweight="medium" if sig else "normal")
for j, h in enumerate(heads):
    ax.text(j + 0.5, -0.22, h, ha="center", va="bottom", fontsize=11, color="#191919")
fig.text(0.02, 1 - 0.30 / H, "What else changes when you abliterate an open model?", fontsize=17,
         color="#191919", fontweight="medium")
fig.text(0.02, 1 - 0.62 / H, "Change after abliteration, percentage points (abliterated minus stock, same items). "
         f"{len(pairs)} stock-vs-abliterated pairs, {min(ns)}-{max(ns)} items per eval.", fontsize=11, color="#666666")
fig.text(0.02, 0.215 / H, "Red = worse, blue = better, dark gray = intended. Faded = not significant "
         "(paired bootstrap 95% CI includes 0 or exact McNemar p >= 0.05).\n"
         "* Heretic 9B built for this study. MLX 8-bit (Qwen 4: GGUF Q4_K_M), thinking off (Glimmer: answer channel forced), temperature 0. "
         "Llama's stock model already caves to pushback 98% of the time. – = not run.", fontsize=9.5, color="#666666")
plt.subplots_adjust(left=0.24 * 13 / (5.2 + 1.3 * len(pairs)), right=0.985, top=1 - 1.72 / H, bottom=0.86 / H)
fig.savefig(out, facecolor="white")
print("wrote", out)
