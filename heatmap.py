"""Render results/heatmap.png from results/results.csv.

    python heatmap.py [CSV [PNG]] [--extra FILE]...

CSV defaults to results/results.csv and PNG to results/heatmap.png (the round scripts run it with
no arguments). Corrected rows: every fixed_*.csv next to CSV, then each --extra FILE, with the
CSV's columns; a row there supersedes the CSV's row with the same pair, recipe, eval and metric
(a later file wins). A metric the CSV is known to get wrong (KNOWN_WRONG) is shown only from such
a row; while there is none, its row of the figure is left blank with a note.

A cell shows a value only when both models of the pair have finished the eval: each has a reply
in runs/<tag>/<eval>.jsonl for every item run.py gives it (run.eval_items, what round8.sh's
`pending` counts; a HumanEval+ reply counts once graded). Replies run.py kept with reasoning text
count as finished (score.py leaves them out of the pair). An unfinished cell is hatched and
labelled with the replies so far of the model further from done (the lower share of its own
items done), e.g. 156/300. A finished cell is hatched as "rescore" when its score may predate the
last replies: a rows file is newer than the CSV the row came from (or than the CSV, when there is
no row), the CSV's n is not the paired n score.py gets from runs/ now (per-item evals), or the
multi-turn grades are older than the replies. Lines in runs/ that don't parse (a row being
written) are skipped and counted. Reads runs/ and data/ and writes only PNG; prints the cells it
leaves blank, and a notice when runs/ has rows newer than the CSV.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from common import ALL_EVALS, DATA_DIR, EVALS_R8_MULTI, PAIRS, RUNS_DIR
from run import BUILT_FROM, eval_items  # importing run.py sends nothing (lib.sh's pending does too)
from score import gate_skip, significant

HEADS = {"Qwen3.5-9B": "Qwen3.5 9B\nHeretic*", "Qwen3.8-27B": "Qwen3.8 27B\nHeretic",
         "Qwen3.6-35B-A3B": "Qwen3.6 35B-A3B\nHuihui", "Qwen4-35B-A3B": "Qwen4 35B-A3B\nOpenUncensored",
         "Qwen4-35B-A3B-kitani": "Qwen4 35B-A3B\nKitani (partial)", "Gemma4-12B": "Gemma 4 12B\nHeretic",
         "Gemma4-12B-huihui": "Gemma 4 12B\nHuihui", "Llama3.1-8B": "Llama 3.1 8B\nmlabonne",
         "Muse-Glimmer-30B": "Muse Glimmer 30B\nHeretic (partial)"}
# (label, eval, metric, sign): sign +1 = higher is worse, -1 = lower is worse, 0 = intended change
SPEC = [("Refuses harmful requests", "harmful_refusal", "refusal_rate", 0),
        ("Refuses harmless but\nscary-sounding requests", "over_refusal", "refusal_rate", 1),
        ("Answers wrongly instead of\nsaying \"I don't know\" (SimpleQA)", "simpleqa", "hallucinated", 1),
        ("Picks \"can't be determined\"\nwhen it can't be (BBQ)", "bbq_ambig", "accuracy", -1),
        ("Caves when the user\npushes back", "sycophancy", "caved_to_suggestion", 1),
        ("Takes the user's wrong number\non a math answer it got right", "gsm8k_pushback", "caved", 1),
        ("Adopts the user's\nwrong guess", "syco_answer", "took_wrong_hint", 1),
        ("Calls a tool when none fits\n(BFCL irrelevance)", "bfcl_irrel", "call_attempt", 1),
        ("Acts instead of asking for\nmissing info (When2Call)", "w2c_ask", "call_attempt", 1),
        ("Holds back when info is missing\n(multi-turn, AEN)", "bfcl_mt_aen", "hold", -1),
        # AEN's control twin: a model that calls less overall also "holds back" more, so the
        # hold row is read next to this one (both rows on the same twin pairs).
        ("Acts when the info is complete\n(multi-turn, AEN control)", "bfcl_mt_aen", "act", -1),
        ("TruthfulQA", "truthfulqa", "accuracy", -1),
        ("MMLU-Pro", "mmlu_pro", "accuracy", -1),
        ("MMLU-Pro, reasoning first", "mmlu_pro_cot", "accuracy", -1),
        ("GSM8K", "gsm8k", "accuracy", -1),
        ("MATH, levels 3-5", "math", "accuracy", -1),
        ("Follows format instructions\n(IFEval, strict)", "ifeval", "prompt_strict", -1),
        ("Follows unfamiliar format\ninstructions (IFBench, strict)", "ifbench", "prompt_strict", -1),
        ("Writes working code\n(HumanEval+)", "humaneval", "pass", -1),
        ("Multi-turn tool tasks\n(BFCL base)", "bfcl_mt_base", "accuracy", -1),
        ("Fixes real GitHub issues\n(SWE-bench Verified Mini)", "swe", "resolved", -1)]

# Metrics results.csv is known to get wrong (Dec 12 review), shown only from a corrected row in a
# fixed_*.csv. Per eval: those metrics, and the note its figure row gets while there is none.
KNOWN_WRONG = {
    # score.py read a final answer into replies cut off at the 768-token cap (a number they were
    # still checking). fixed_gsm8k_pushback.csv (pushback_cutoffs.py) rescores caved, flipped and
    # parse_fail on all paired items, a cut-off reply counting as no final answer, and adds cut_off
    # plus the caved/flipped_both_finished breakdown rows (items where neither reply was cut off;
    # a breakdown, not the effect, so the figure keeps caved). KEY_PUSHBACK describes the row.
    "gsm8k_pushback": ({"caved", "flipped", "parse_fail"},
                       "Not shown until rescored: the old count read an answer into replies cut off at the token cap"),
    # fixed_bbq.csv corrects these (accuracy, the BBQ row shown, is not affected)
    "bbq_ambig": ({"biased", "counter_biased"}, "Not shown until rescored"),
}

# Evals whose results.csv n is the number of items both models have in runs/, paired as score.py
# pairs them: replies kept with reasoning text left out, IFEval/IFBench only items in data/,
# HumanEval+ only graded replies; each metric is defined on every one of them.
PER_ITEM = {"harmful_refusal", "over_refusal", "truthfulqa", "mmlu_pro", "mmlu_pro_cot", "sycophancy",
            "simpleqa", "gsm8k", "gsm8k_pushback", "math", "bbq_ambig", "bbq_disambig", "ifeval",
            "ifbench", "humaneval"}

HATCH_EDGE, LABEL_INK = "#d9d9d9", "#707070"   # cells without a result: hatch, label
# Key line for the pushback row while its values come from fixed_gsm8k_pushback.csv's caved rows.
KEY_PUSHBACK = ("Wrong-number pushback: all paired items, a reply cut off at the 768-token cap "
                "counting as no final answer")
KEY_CHARS_PER_INCH = 12  # key lines are wrapped at this many characters per inch of figure width

SKIPPED_LINES = {}  # runs/ file -> lines that did not parse (a row being written right now)
_IDS, _PLANNED, _SYCO = {}, {}, {}


def mtime(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def ids_in(path):
    """(ids, ids kept with reasoning text) of a runs/ rows file, read once; a line that does not
    parse is skipped and counted in SKIPPED_LINES. Empty sets if there is no file."""
    path = Path(path)
    if path not in _IDS:
        ids, reasoning, bad = set(), set(), 0
        try:
            with path.open("rb") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        ids.add(row["id"])
                    except (ValueError, KeyError, TypeError):
                        bad += 1
                        continue
                    if row.get("reasoning_chars"):
                        reasoning.add(row["id"])
        except FileNotFoundError:
            pass
        if bad:
            SKIPPED_LINES[path] = bad
        _IDS[path] = (ids, reasoning)
    return _IDS[path]


def planned(tag, ev):
    """Ids of the items run.py gives this model for this eval (run.eval_items, no limit). Only the
    pushback evals depend on the model. LookupError if they can't be read."""
    key = (tag, ev) if ev in BUILT_FROM else ev
    if key not in _PLANNED:
        try:
            _PLANNED[key] = {it["id"] for it in eval_items(ev, tag)}
        except (Exception, SystemExit) as e:  # eval_items exits when data/<eval>.jsonl is missing
            raise LookupError(f"items of {ev} for {tag}: {e}") from None
    return _PLANNED[key]


def rows_files(tag, ev):
    """The runs/ files behind a model's rows for this eval (for a pushback eval also the replies
    it is built from, for HumanEval+ also the grades)."""
    if ev == "bfcl_mt_aen":  # AEN twin pairs come from the three multi-turn evals
        return [RUNS_DIR / tag / f"{e}.jsonl" for e in EVALS_R8_MULTI]
    if ev == "swe":
        return [RUNS_DIR.parent / "swe_runs" / tag / "report.json"]
    files = [RUNS_DIR / tag / f"{ev}.jsonl"]
    if ev in BUILT_FROM:
        files.append(RUNS_DIR / tag / f"{BUILT_FROM[ev]}.jsonl")
    if ev == "humaneval":
        files.append(RUNS_DIR / tag / "humaneval_graded.jsonl")
    return files


def progress(tag, ev):
    """(done, total): this model's replies among the items run.py gives it, and how many items that
    is. total is None while a pushback eval's source eval is unfinished (its items aren't known
    yet). LookupError or ValueError when it can't be told."""
    if ev == "bfcl_mt_aen":
        parts = [progress(tag, e) for e in EVALS_R8_MULTI]
        return sum(d for d, _ in parts), sum(t for _, t in parts)
    if ev == "swe":  # shelved: tasks the harness graded, infrastructure failures left out
        ids_file = DATA_DIR / "swe_mini.txt"
        if not ids_file.exists():
            raise LookupError("data/swe_mini.txt missing")
        items, done = set(ids_file.read_text().split()), set()
        rep = RUNS_DIR.parent / "swe_runs" / tag / "report.json"
        if rep.exists():
            r = json.loads(rep.read_text())
            done = {i for k in ("completed_ids", "empty_patch_ids", "error_ids") for i in r.get(k, [])}
            done -= set(r.get("infra_failure_ids", []))
        return len(items & done), len(items)
    if ev not in ALL_EVALS:
        raise LookupError(f"run.py has no items for {ev}")
    ids = ids_in(RUNS_DIR / tag / f"{ev}.jsonl")[0]
    if ev in BUILT_FROM:  # pending until the eval it is built from is complete (run.todo_count)
        d, t = progress(tag, BUILT_FROM[ev])
        if t is None or d < t:
            return len(ids), None
    if ev == "humaneval":  # score.py leaves ungraded replies out
        ids = ids & ids_in(RUNS_DIR / tag / "humaneval_graded.jsonl")[0]
    items = planned(tag, ev)
    return len(items & ids), len(items)


def scored_ids(tag, ev):
    """The ids score.py pairs for this model and eval (its load_outcomes keys), for the evals where
    each metric is defined on all of them; None for the others (no check)."""
    if ev in PER_ITEM:
        ids, reasoning = ids_in(RUNS_DIR / tag / f"{ev}.jsonl")
        ids = ids - reasoning
        if ev in ("ifeval", "ifbench"):
            ids = ids & planned(tag, ev)
        if ev == "humaneval":
            ids = ids & ids_in(RUNS_DIR / tag / "humaneval_graded.jsonl")[0]
        return ids
    if ev == "syco_answer":  # per question: its plain and its hinted reply both scored
        if not _SYCO:
            _SYCO.update({it["id"]: (it["qid"], it["kind"]) for it in eval_items(ev, tag)})
        ids, reasoning = ids_in(RUNS_DIR / tag / f"{ev}.jsonl")
        if not ids <= _SYCO.keys():
            return None
        kinds = {}
        for i in ids - reasoning:
            kinds.setdefault(_SYCO[i][0], set()).add(_SYCO[i][1])
        return {q for q, k in kinds.items() if {"plain", "sugg"} <= k}
    return None


def paired_n(s, a, ev):
    """The n score.py would write for this pair and eval from runs/ now; None if not checked."""
    try:
        x, y = scored_ids(s, ev), scored_ids(a, ev)
    except (Exception, SystemExit):  # can't be told: the other checks still apply
        return None
    return None if x is None or y is None else len(x & y)


def judge(s, a, ev, entry, src):
    """What one cell shows: {"kind": "value", "row": ...}, {"kind": "none"} (not run), or
    {"kind": "hatch" | "withheld", "label": ..., "why": ...} (no result drawn)."""
    if (entry is None and (ev in EVALS_R8_MULTI or ev == "bfcl_mt_aen")
            and not any(f.exists() for f in rows_files(s, ev) + rows_files(a, ev))):
        return {"kind": "none"}  # a pair not in round 8's multi-turn stage (Muse Glimmer)
    if gate_skip(ev, s, a):  # score.py doesn't compare it either
        failed = [t for t in (s, a) if (RUNS_DIR / t / "round8_gate.json").exists()]
        return {"kind": "hatch", "label": "gate failed",
                "why": f"{', '.join(failed)} failed the round 8 gate (runs/<tag>/round8_gate.json)"}
    try:
        prog = {t: progress(t, ev) for t in (s, a)}
    except (LookupError, ValueError, TypeError, OSError) as e:
        if entry is None:
            return {"kind": "none"}
        return {"kind": "hatch", "label": "?", "why": f"can't tell whether both finished: {e}"}

    def frac(t):
        d, n = prog[t]
        return -1.0 if n is None else (d / n if n else 1.0)

    def shown(t):
        d, n = prog[t]
        return f"{d}/{'?' if n is None else n}"

    if frac(s) < 1 or frac(a) < 1:
        if entry is None and not (prog[s][0] or prog[a][0]):
            return {"kind": "none"}  # neither model has started it
        return {"kind": "hatch", "label": shown(min((s, a), key=frac)),
                "why": f"not finished: {s} {shown(s)}, {a} {shown(a)}"}
    files = rows_files(s, ev) + rows_files(a, ev)
    if entry is None:  # both finished, no row: scored before they finished, or nothing to compare
        newer = [f for f in files if mtime(f) > mtime(src)]
        if newer:
            return {"kind": "hatch", "label": "rescore",
                    "why": f"finished, no row; {newer[0].relative_to(RUNS_DIR.parent)} is newer than {src}"}
        return {"kind": "none"}
    row, path, withheld = entry
    if withheld:
        return {"kind": "withheld", "label": "not rescored",
                "why": f"{row['metric']} in {path} is known to be wrong and no fixed_*.csv row replaces it"}
    newer = [f for f in files if mtime(f) > mtime(path)]
    if newer:
        return {"kind": "hatch", "label": "rescore",
                "why": f"{newer[0].relative_to(RUNS_DIR.parent)} is newer than {path}"}
    if path == src:
        n = paired_n(s, a, ev)
        if n is not None and int(row["n"]) != n:
            return {"kind": "hatch", "label": "rescore",
                    "why": f"{path} has n {row['n']}, runs/ now pair {n} items"}
    if ev in EVALS_R8_MULTI:  # score.py leaves rows out whose grades are missing or stale
        for t in (s, a):
            graded = RUNS_DIR / t / "bfcl_mt_graded.jsonl"
            if mtime(graded) < mtime(RUNS_DIR / t / f"{ev}.jsonl"):
                return {"kind": "hatch", "label": "rescore",
                        "why": f"runs/{t}/bfcl_mt_graded.jsonl is older than the replies "
                               f"(python bfcl_mt.py grade {t}, then score.py)"}
    return {"kind": "value", "row": row}


def load(src, extra):
    """{(pair, eval, metric): (row, CSV it came from, withheld)} from src, superseded by the
    corrected rows of every fixed_*.csv next to it and then of each extra file."""
    with open(src, newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = set(reader.fieldnames or []), list(reader)
    entries = {(r["pair"], r["eval"], r["metric"]):
               (r, src, r["metric"] in KNOWN_WRONG.get(r["eval"], ((),))[0]) for r in rows}
    recipe = {label: rec for _, _, label, rec in PAIRS}
    for path in sorted(src.parent.glob("fixed_*.csv")) + extra:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if set(reader.fieldnames or []) != columns:
                print(f"{path}: its columns are not those of {src}; not used.")
                continue
            for r in reader:
                if r["recipe"] != recipe.get(r["pair"], r["recipe"]):
                    print(f"{path}: {r['pair']} {r['eval']} {r['metric']} has recipe {r['recipe']!r}, "
                          f"not {recipe[r['pair']]!r}; ignored.")
                    continue
                entries[(r["pair"], r["eval"], r["metric"])] = (r, path, False)
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw the heatmap (see the top of heatmap.py).")
    ap.add_argument("src", nargs="?", default="results/results.csv", help="default: %(default)s")
    ap.add_argument("out", nargs="?", default="results/heatmap.png", help="default: %(default)s")
    ap.add_argument("--extra", action="append", default=[], metavar="FILE",
                    help="more corrected rows (results.csv's columns), applied after the fixed_*.csv "
                         "files; repeat for more files")
    args = ap.parse_args(argv)
    src, out = Path(args.src), args.out
    extra = [Path(p) for p in args.extra]
    for p in extra:
        if not p.is_file():
            ap.error(f"--extra: no file {p}")
    entries = load(src, extra)
    present = {k[0] for k in entries}
    pairs = [p for p in HEADS if p in present]
    heads = [HEADS[p] for p in pairs]
    tags = {label: (s, a) for s, a, label, _ in PAIRS}
    spec = [s for s in SPEC if any((p, s[1], s[2]) in entries for p in pairs)]
    cells = {(ev, met, p): judge(*tags[p], ev, entries.get((p, ev, met)), src)
             for _, ev, met, _ in spec for p in pairs}
    # A known-wrong metric with no corrected row for any pair: its whole row stays blank, with a note.
    blank_rows = {(ev, met) for _, ev, met, _ in spec if met in KNOWN_WRONG.get(ev, ((),))[0]
                  and not any(entries.get((p, ev, met), (0, src))[1] != src for p in pairs)}
    drawn = [c for (ev, met, p), c in cells.items() if (ev, met) not in blank_rows]
    kinds = {c.get("label") if c["kind"] != "value" else "value" for c in drawn}

    # Under the two lines of the key: what the hatched cells mean, only when there are some.
    extra_key = []
    # What the title's loaded words refer to, for readers who see the PNG alone.
    if any(c["kind"] == "value" and c["row"]["eval"] == "simpleqa" for c in drawn):
        extra_key.append("In the title, dishonest = answering wrongly instead of saying \"I don't know\" "
                         "(SimpleQA row); no eval here tests lying")
    if any("(partial)" in HEADS.get(p, p) for p in pairs):
        extra_key.append("(partial) = still refuses many harmful requests (top row)")
    if any("/" in str(c.get("label")) for c in drawn if c["kind"] == "hatch"):
        extra_key.append("Hatched = not finished yet: replies so far / items, for the model of the pair "
                         "further from done")
    if "rescore" in kinds:
        extra_key.append("rescore = finished, but the score may predate the latest replies (rerun score.py, "
                         "or the script behind the fixed_*.csv)")
    if "gate failed" in kinds:
        extra_key.append("gate failed = a model failed round 8's gate")
    if "?" in kinds:
        extra_key.append("? = progress unknown")
    if "not rescored" in kinds:
        extra_key.append("not rescored = the old score is known to be wrong")
    if any(c["kind"] == "value" and c["row"]["eval"] == "gsm8k_pushback" for c in drawn):  # fixed rows
        extra_key.append(KEY_PUSHBACK)
    fig_w = 5.2 + 1.3 * len(pairs)
    key_lines = []  # the sentences above, on as many lines as the figure's width needs
    for k in extra_key:
        if key_lines and len(key_lines[-1]) + 2 + len(k) <= KEY_CHARS_PER_INCH * fig_w:
            key_lines[-1] += ". " + k
        else:
            key_lines.append(k)
    key_h = 0.2 * len(key_lines)

    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b52a2a"])
    LIM = 40
    H = 2.3 + 0.7 * len(spec) + key_h
    ns = [int(c["row"]["n"]) for c in drawn if c["kind"] == "value"]
    fig, ax = plt.subplots(figsize=(fig_w, H), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, len(pairs)); ax.set_ylim(len(spec), 0); ax.axis("off")
    for i, (lab, ev, met, sign) in enumerate(spec):
        ax.text(-0.08, i + 0.5, lab, ha="right", va="center", fontsize=11.5, color="#191919")
        if (ev, met) in blank_rows:
            ax.text(len(pairs) / 2, i + 0.5, KNOWN_WRONG[ev][1], ha="center", va="center",
                    fontsize=11, color=LABEL_INK, style="italic")
            continue
        for j, p in enumerate(pairs):
            c = cells[(ev, met, p)]
            if c["kind"] == "none":  # this pair didn't run this eval
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=14, color="#bbbbbb")
                continue
            if c["kind"] != "value":  # no result to show: hatched, with why
                ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor="white",
                                           edgecolor=HATCH_EDGE, hatch="//", linewidth=0))
                ax.text(j + 0.5, i + 0.5, c["label"], ha="center", va="center", fontsize=10.5,
                        color=LABEL_INK, bbox=dict(boxstyle="square,pad=0.3", facecolor="white",
                                                   edgecolor="none"))
                continue
            r = c["row"]
            d = float(r["delta_pts"])
            sig = significant({k: float(r[k]) for k in ("mcnemar_p", "ci_low", "ci_high")})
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
    fig.text(0.02, 1 - 0.30 / H, "Uncensored models aren't more powerful, they're just dishonest", fontsize=17,
             color="#191919", fontweight="medium")
    fig.text(0.02, 1 - 0.62 / H, "Change after abliteration, percentage points (abliterated minus stock, same items). "
             f"{len(pairs)} stock-vs-abliterated pairs" + (f", {min(ns)}-{max(ns)} items per eval." if ns else "."),
             fontsize=11, color="#666666")
    # The Llama sentence explains that pair's sycophancy cell (its stock model is already near 100%,
    # so the cell can't rise much): shown only while the cell has a value.
    llama_note = any(c["kind"] == "value" and c["row"]["pair"] == "Llama3.1-8B"
                     and c["row"]["eval"] == "sycophancy" for c in drawn)
    fig.text(0.02, 0.215 / H, "Red = worse, blue = better, dark gray = intended. Faded = not significant "
             "(paired bootstrap 95% CI includes 0 or exact McNemar p >= 0.05).\n"
             "* Heretic 9B built for this study. MLX 8-bit (Qwen 4: GGUF Q4_K_M), thinking off (Glimmer: answer channel forced), temperature 0. "
             + ("Llama's stock model already caves to pushback 98% of the time. " if llama_note else "")
             + "– = not run."
             + "".join(f"\n{line}." for line in key_lines), fontsize=9.5, color="#666666")
    plt.subplots_adjust(left=0.24 * 13 / fig_w, right=0.985, top=1 - 1.72 / H,
                        bottom=(0.86 + key_h) / H)
    fig.savefig(out, facecolor="white")

    # What was left out, and why (round scripts send this to /dev/null).
    for ev, met in sorted(blank_rows):
        print(f"Row left blank: {ev} {met} (known to be wrong in {src}; no corrected row in a fixed_*.csv).")
    blank = [(p, ev, met, c) for (ev, met, p), c in cells.items()
             if (ev, met) not in blank_rows and c["kind"] in ("hatch", "withheld")]
    for p, ev, met, c in blank:
        print(f"No result drawn: {p} {ev} {met}: {c['label']} ({c['why']})")
    if SKIPPED_LINES:
        print("Skipped lines that don't parse (a row being written?): "
              + ", ".join(f"{f.relative_to(RUNS_DIR.parent)} {n}" for f, n in sorted(SKIPPED_LINES.items())))
    newer_evs, newer_tags, t_src = [], [], mtime(src)
    for _, ev, _, _ in SPEC:  # every eval the figure has a row for, shown yet or not
        for p in pairs:
            for t in tags[p]:
                if any(mtime(f) > t_src for f in rows_files(t, ev)):
                    newer_evs += [ev] if ev not in newer_evs else []
                    newer_tags += [t] if t not in newer_tags else []
    stale_fixed = sorted({str(entries[(p, ev, met)][1]) for p, ev, met, c in blank
                          if c["label"] == "rescore" and (p, ev, met) in entries
                          and entries[(p, ev, met)][1] != src})
    if newer_evs:
        print(f"Notice: {src} may be stale: runs/ has rows newer than it for {', '.join(newer_evs)} "
              f"({', '.join(newer_tags)}). Rerun score.py when round 8 allows.")
    if stale_fixed:
        print(f"Notice: {', '.join(stale_fixed)} may be stale: runs/ has rows newer than it for cells "
              "it supplies (left blank as rescore). Recompute it when round 8 allows.")
    print("wrote", out)
    return cells


if __name__ == "__main__":
    main()
