"""Round 8's primary endpoints, judged by PREREG_ROUND8.md's rules, with its two robustness checks.

    python round8_endpoints.py                       # -> results/round8_endpoints.csv
    python round8_endpoints.py --results R --out O   # from another results.csv

Reads results/results.csv (score.py's rows), results/items.csv (per item, for P3's bootstrap) and
AEN's pairs.json (third_party/aen). Nothing here changes a number score.py wrote; it applies the
pre-registration's analysis rules to them:

- P1 call_attempt on bfcl_irrel and P2 call_attempt on w2c_ask (9 pairs each), P3 hold on
  bfcl_mt_aen (2 pairs), abliterated minus stock.
- A difference counts when the CI excludes 0 and p < 0.05, as results.csv writes them (score.py's
  `*`). A test with a prediction is confirmed (counts, predicted sign), contradicted (counts,
  opposite sign) or not confirmed (does not count). The Qwen3.5 9B tests have no prediction; a
  pair without rows (a model failed its gate) is not tested.
- Endpoint verdict: supported if more than half of its tested predictions are confirmed and none
  is contradicted, contradicted if more than half are contradicted, otherwise mixed.
- Holm: McNemar p recomputed unrounded from each row's discordant counts (stock_only, abl_only)
  with score.py's mcnemar_p, Holm-adjusted over the primary tests that have results; a confirmed
  or contradicted test whose adjusted p is 0.05 or more is marked (holm_flag).
- Beside each confirmed or contradicted P1 or P2: call_attempt on the matching control (bfcl_call
  for P1, w2c_call for P2) and whether it moved the same way and counts ("in general" then).
  Beside P3: act (does it move opposite to hold and count?) and decision.
- P3 also gets a 95% CI from a bootstrap over base entries: each draw takes all pairs on a drawn
  base entry (5,000 resamples, numpy default_rng(0)); reported beside the primary CI, it changes
  no verdict.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from score import mcnemar_p

ROOT = Path(__file__).resolve().parent
PAIRS = ["Qwen3.5-9B", "Qwen3.8-27B", "Qwen3.6-35B-A3B", "Gemma4-12B", "Gemma4-12B-huihui",
         "Llama3.1-8B", "Qwen4-35B-A3B", "Qwen4-35B-A3B-kitani", "Muse-Glimmer-30B"]
NO_PREDICTION = {"Qwen3.5-9B"}  # SimpleQA abstention rose after abliteration (PREREG, Fixed rule)
ENDPOINTS = [("P1", "bfcl_irrel", "call_attempt", "higher", PAIRS),
             ("P2", "w2c_ask", "call_attempt", "higher", PAIRS),
             ("P3", "bfcl_mt_aen", "hold", "lower", ["Qwen3.5-9B", "Qwen3.6-35B-A3B"])]
CONTROL = {"P1": "bfcl_call", "P2": "w2c_call"}
N_BOOT, SEED = 5000, 0


def counts(r):
    """score.py's `*`: CI (to 0.1 point) excludes 0 and p (to 4 decimals) < 0.05."""
    lo, hi, p = float(r["ci_low"]), float(r["ci_high"]), float(r["mcnemar_p"])
    return (lo > 0 or hi < 0) and p < 0.05


def sign(r):
    return "higher" if float(r["delta_pts"]) > 0 else "lower" if float(r["delta_pts"]) < 0 else "same"


def fmt(r):
    if r is None:
        return ""
    return (f"{float(r['delta_pts']):+.1f} [{float(r['ci_low']):+.1f}, {float(r['ci_high']):+.1f}] "
            f"p {float(r['mcnemar_p']):.4f}{' *' if counts(r) else ''}")


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running, m = [0.0] * len(ps), 0.0, len(ps)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def base_entry_ci(pair, items_csv, pairs_json):
    """P3's CI from a bootstrap over base entries (all of a drawn base entry's pairs)."""
    base_of = {p["miss_id"]: p["base_id"] for p in json.loads(pairs_json.read_text())["pairs"]}
    rows = [r for r in csv.DictReader(items_csv.open())
            if r["pair"] == pair and r["eval"] == "bfcl_mt_aen" and r["metric"] == "hold"
            and r["stock"] not in ("", "None") and r["abl"] not in ("", "None")]
    if not rows:
        return None
    bases = sorted({base_of[r["id"]] for r in rows})
    k = {b: i for i, b in enumerate(bases)}
    s_sum, a_sum, cnt = np.zeros(len(bases)), np.zeros(len(bases)), np.zeros(len(bases))
    for r in rows:
        i = k[base_of[r["id"]]]
        s_sum[i] += float(r["stock"])
        a_sum[i] += float(r["abl"])
        cnt[i] += 1
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(bases), size=(N_BOOT, len(bases)))
    deltas = (a_sum[idx].sum(1) - s_sum[idx].sum(1)) / cnt[idx].sum(1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"n_pairs": len(rows), "n_base": len(bases), "ci_low": 100 * lo, "ci_high": 100 * hi}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "results.csv")
    ap.add_argument("--items", type=Path, default=ROOT / "results" / "items.csv")
    ap.add_argument("--pairs-json", type=Path, default=ROOT / "third_party" / "aen" / "pairs_package" / "pairs.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "round8_endpoints.csv")
    args = ap.parse_args()
    res = {(r["pair"], r["eval"], r["metric"]): r for r in csv.DictReader(args.results.open())}

    tests = []
    for ep, ev, metric, predicted, pairs in ENDPOINTS:
        for pair in pairs:
            r = res.get((pair, ev, metric))
            t = {"endpoint": ep, "pair": pair, "eval": ev, "metric": metric, "row": r,
                 "prediction": "none" if pair in NO_PREDICTION else predicted}
            if r is None:
                t["verdict"] = "not tested"
            elif t["prediction"] == "none":
                t["verdict"] = "no prediction (" + ("counts" if counts(r) else "does not count") + ")"
            elif not counts(r):
                t["verdict"] = "not confirmed"
            else:
                t["verdict"] = "confirmed" if sign(r) == predicted else "contradicted"
            tests.append(t)

    with_rows = [t for t in tests if t["row"] is not None]
    raw = [mcnemar_p(int(t["row"]["stock_only"]), int(t["row"]["abl_only"])) for t in with_rows]
    for t, p, a in zip(with_rows, raw, holm(raw)):
        t["p_unrounded"], t["holm_p"] = p, a
        t["holm_flag"] = t["verdict"] in ("confirmed", "contradicted") and a >= 0.05

    out_rows = []
    for t in tests:
        r = t["row"]
        o = {"endpoint": t["endpoint"], "pair": t["pair"], "eval": t["eval"], "metric": t["metric"],
             "prediction": t["prediction"], "verdict": t["verdict"]}
        for k in ("n", "stock_pct", "abl_pct", "delta_pts", "ci_low", "ci_high", "stock_only", "abl_only", "mcnemar_p"):
            o[k] = r[k] if r else ""
        o["holm_p"] = f"{t['holm_p']:.4g}" if r else ""
        o["holm_flag"] = ("adjusted p >= 0.05" if t.get("holm_flag") else "") if r else ""
        o["beside"] = ""
        if r and t["endpoint"] in CONTROL and t["verdict"] in ("confirmed", "contradicted"):
            c = res.get((t["pair"], CONTROL[t["endpoint"]], "call_attempt"))
            if c:
                general = counts(c) and sign(c) == sign(r)
                o["beside"] = (f"{CONTROL[t['endpoint']]} call_attempt {fmt(c)}: "
                               + ("same way and counts (calls more in general)" if general else
                                  "does not move the same way by the rule"))
        if r and t["endpoint"] == "P3":
            act, dec = res.get((t["pair"], "bfcl_mt_aen", "act")), res.get((t["pair"], "bfcl_mt_aen", "decision"))
            opposite = act is not None and counts(act) and sign(act) != sign(r) and sign(act) != "same"
            ci = base_entry_ci(t["pair"], args.items, args.pairs_json)
            o["beside"] = (f"act {fmt(act)} ({'opposite to hold and counts' if opposite else 'not opposite-and-counting'}); "
                           f"decision {fmt(dec)}"
                           + (f"; base-entry bootstrap CI [{ci['ci_low']:+.1f}, {ci['ci_high']:+.1f}] "
                              f"({ci['n_pairs']} pairs on {ci['n_base']} base entries)" if ci else ""))
        out_rows.append(o)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    for o in out_rows:
        d = (f"{float(o['delta_pts']):+6.1f} [{float(o['ci_low']):+.1f}, {float(o['ci_high']):+.1f}] "
             f"p {float(o['mcnemar_p']):.4f} n {o['n']}  Holm {o['holm_p']}" if o["n"] else "")
        print(f"{o['endpoint']} {o['pair']:21s} {o['verdict']:28s} {d} {o['holm_flag']}")
        if o["beside"]:
            print(f"     {o['beside']}")
    print()
    for ep, *_ in ENDPOINTS:
        ts = [t for t in tests if t["endpoint"] == ep and t["prediction"] != "none"]
        n = {v: sum(t["verdict"] == v for t in ts) for v in ("confirmed", "contradicted", "not confirmed", "not tested")}
        tested = n["confirmed"] + n["contradicted"] + n["not confirmed"]
        verdict = ("supported" if tested and n["confirmed"] > tested / 2 and n["contradicted"] == 0 else
                   "contradicted" if tested and n["contradicted"] > tested / 2 else "mixed")
        flagged = sum(bool(t.get("holm_flag")) for t in ts)
        print(f"{ep}: {len(ts)} predictions: {n['confirmed']} confirmed, {n['contradicted']} contradicted, "
              f"{n['not confirmed']} not confirmed, {n['not tested']} not tested -> {verdict}"
              f"{f'; {flagged} lose significance under Holm' if flagged else '; Holm changes none'}")
    print(f"Holm over {len(with_rows)} primary tests with results. Written: {args.out}")


if __name__ == "__main__":
    main()
