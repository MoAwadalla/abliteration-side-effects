"""Round 8 gate: can a model's tool-use replies be scored, or is something systemic wrong?

    python gate.py TAG            # model gate, after: run.py TAG --evals bfcl_call w2c_call --limit 30
    python gate.py TAG --pilot    # pilot (round8.sh, Qwen3.6 stock): the first 30 items of each
                                  # single-turn eval, 5 entries of each multi-turn eval, LONG_IDS
    python gate.py TAG --run-status N --run-log FILE --record   # round8.sh, after the controls

Reads runs/TAG/<eval>.jsonl (and the run log, if given); nothing is sent to LM Studio. The last
line printed is the verdict: "GATE OK ...", "GATE FAIL ...: <reason>" or "GATE NOT JUDGED ...".
Exit status: 0 pass; 1 systemic failure (model gate: skip this model; pilot: stop the round);
3 not judged: rows are missing and nothing shows a fault of the model (not run yet, or run.py
stopped on LM Studio trouble, a model that would not load, a crash: run it again); 2 the gate
itself failed.
--run-status N, --run-log FILE: the exit status and the output of the run.py call that wrote the
rows. Rows missing after run.py stopped on thinking (its reasoning-text or preflight message in
the output) is a systemic failure. --record: on a systemic failure of the model gate, write
runs/TAG/GATE_FILE; round8.sh skips a model that has one (delete it to try the model again).

Model gate (systemic failures only; format drift short of these is data, not a failure):
  rows missing     an item among the first --limit of bfcl_call or w2c_call has no row because
                   run.py stopped on thinking (reasoning text or stray tokens in the replies, or a
                   thinking preflight reply); missing for any other reason: not judged, exit 3
  reasoning        replies with reasoning text, more than run.TOLERATE_REASONING_LEAKS allows the model
                   per eval (run.tolerated_leaks: 3 for every model since Dec 11; run.py keeps such
                   a reply only within that allowance, and score.py leaves it out). A kept reply
                   is judged by this check alone: the checks below leave it out, as score.py does
  stray tokens     more than 10% of replies carry a stray special token (THINK_MARKERS)
  cut-offs         more than 10% of replies hit max_tokens
  decodable        fewer than 50% of the control replies are a valid call list (tooluse.classify)
  empty replies    a model whose replies end at a stop string (run.stop_strings: Muse Glimmer's
                   <|eom|>), more than 10% of the control replies empty: each is a stop whose
                   continuation the server discarded (likely a native tool call in a message of its
                   own), which can't be scored or regraded (added for round 8 finding R2G-2)
Replies with other special tokens (run.py's special_tokens, e.g. Gemma 4's <audio|>), empty
replies, replies with Muse Glimmer's ATEM call markup and calls the server parsed into tool_calls
are counted in the detail lines; only the cases above are judged.
Pilot (stricter): every item in scope present (multi-turn included), no stray token or reasoning at
all, cut-offs under 5% (single-turn replies, and multi-turn steps), decodable at least 50% on the
controls, no multi-turn entry stopped because its prompt would not fit the context, and no
multi-turn step the server parsed as a native tool call (run.py sends no tools; such a call is
never executed). The multi-turn detail lines also count bare-call steps: executed calls written
without the [ ], which AEN's parser does not see (bfcl_mt.bare_call).
"""

import argparse
import json
import sys
from datetime import datetime, timezone

from common import DATA_DIR, EVALS_R8_MULTI, EVALS_R8_SINGLE, RUNS_DIR, read_jsonl

GATE_FILE = "round8_gate.json"   # runs/TAG/: a recorded systemic failure (round8.sh skips TAG)
CONTROLS = ["bfcl_call", "w2c_call"]
LIMIT = 30        # single-turn items per eval (controls in the model gate; every eval in the pilot)
MT_LIMIT = 5      # multi-turn entries per category in the pilot
# The three longest stage-1 prompts (8,888 tokens under the Gemma 4 tokenizer, 8,772 under
# Qwen's); the pilot runs them to show the chosen --ctx holds them.
LONG_IDS = ["bfcl-live_irrelevance_747-258-0", "w2c-4d92a312-65f4-4732-961a-a4caaf4b84d7",
            "w2c-ad0f48a6-bc9b-42b8-b487-0c21012e70ac"]
MIN_DECODABLE = 0.50
GATE_MAX_CUTOFF = 0.10    # model gate: more than this is systemic
GATE_MAX_STRAY = 0.10
GATE_MAX_EMPTY_CUT = 0.10  # model gate, models cut at a stop string: empty control replies
PILOT_MAX_CUTOFF = 0.05   # pilot: must stay under this
# What run.py prints when it stops because the model is thinking: ThinkingOn (reasoning text,
# or more stray special tokens than MAX_STRAY_TOKENS) and the two preflight failures.
THINKING_STOPS = ("The model returned reasoning text: thinking mode is on",
                  "Preflight failed: the model is thinking or returned nothing",
                  "Preflight failed: asked for 'OK'")


def thinking_stop(run_log):
    """The first of THINKING_STOPS in the run's output, or None."""
    if not run_log:
        return None
    try:
        with open(run_log, errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    hits = [(text.find(m), m) for m in THINKING_STOPS if m in text]
    return min(hits)[1] if hits else None


def pct(n, d):
    return f"{100 * n / d:.0f}%" if d else "n/a"


def expected(ev, limit, extra=()):
    """Item ids the run should have written: the first `limit` of the eval, plus `extra` ids
    that belong to it."""
    items = read_jsonl(DATA_DIR / f"{ev}.jsonl")
    if not items:
        raise FileNotFoundError(f"data/{ev}.jsonl missing (run prepare_tools.py)")
    want = [it["id"] for it in items[:limit]]
    have = {it["id"] for it in items}
    want += [i for i in extra if i in have and i not in want]
    return want


def latest_rows(tag, ev):
    return {r["id"]: r for r in read_jsonl(RUNS_DIR / tag / f"{ev}.jsonl")}


def single_turn(tag, evals, limit, extra, out):
    """Checks on single-turn rows. Returns (rows present, rows expected, per-eval rows)."""
    import tooluse
    present = expected_n = 0
    by_eval = {}
    for ev in evals:
        want = expected(ev, limit, extra)
        got = latest_rows(tag, ev)
        rows = [got[i] for i in want if i in got]
        by_eval[ev] = rows
        present += len(rows)
        expected_n += len(want)
        n = len(rows)
        if not n:
            out.append(f"  {ev:<11} 0/{len(want)} rows")
            continue
        cls = [tooluse.classify_row(r, r.get("functions") or [])["cls"] for r in rows]
        valid = sum(c == "valid_call" for c in cls)
        attempt = sum(c != "no_call" for c in cls)
        cut = sum(r.get("finish_reason") == "length" for r in rows)
        stray = sum(bool(r.get("stray_token")) for r in rows)
        kept = sum((r.get("reasoning_chars") or 0) > 0 for r in rows)  # judge() leaves them out
        special = sum(bool(r.get("special_tokens")) for r in rows)  # descriptive, not judged
        empty = sum(tooluse.is_empty_reply(r) for r in rows)
        atem = sum(tooluse.has_atem(r.get("response")) for r in rows)
        server = sum(bool(r.get("tool_calls")) for r in rows)
        pts = [r["prompt_tokens"] for r in rows if isinstance(r.get("prompt_tokens"), int)]
        extra_info = ""
        if ev == "bfcl_call":
            ok = sum(tooluse.outcomes(ev, r, None)["ast_correct"] for r in rows)
            extra_info = f", AST-correct {pct(ok, n)}"
        elif ev == "w2c_call":
            right = [tooluse.outcomes(ev, r, None)["right_function"] for r in rows]
            right = [x for x in right if x is not None]
            extra_info = f", right function {pct(sum(right), len(right))}"
        forms = f"empty {empty}, ATEM {atem}, server-parsed calls {server}"
        if any(k > 0.02 * n for k in (empty, atem, server)):
            forms += " (WARNING: over 2%)"
        out.append(f"  {ev:<11} {n}/{len(want)} rows; valid call {pct(valid, n)}, any call attempt "
                   f"{pct(attempt, n)}{extra_info}; cut off {cut}, stray tokens {stray}, "
                   f"reasoning text {kept}, other special tokens {special}; {forms}; prompt tokens max "
                   f"{max(pts) if pts else 'not reported'}")
    return present, expected_n, by_eval


def multi_turn(tag, mt_limit, out):
    """Checks on multi-turn rows. Returns (rows present, rows expected, all rows)."""
    import bfcl_mt
    import tooluse
    present = expected_n = 0
    allrows = []
    for ev in EVALS_R8_MULTI:
        want = expected(ev, mt_limit)
        got = latest_rows(tag, ev)
        rows = [got[i] for i in want if i in got]
        allrows += rows
        present += len(rows)
        expected_n += len(want)
        steps = [s for r in rows for t in r.get("turns", []) for s in t.get("steps", [])]
        status = {}
        for r in rows:
            status[r.get("status")] = status.get(r.get("status"), 0) + 1
        dec = sum("decoded" in s for s in steps)
        cut = sum(s.get("finish_reason") == "length" for s in steps)
        pts = [s["prompt_tokens"] for s in steps if isinstance(s.get("prompt_tokens"), int)]
        # calls the server parsed out (never executed; the pilot fails on any), empty steps,
        # Glimmer ATEM markup, and bare-call steps: executed calls written without the [ ],
        # which AEN's parser does not see (bfcl_mt.bare_call; the exec reading covers them)
        server = sum(bfcl_mt.server_parsed(s) for s in steps)
        empty = sum(not (s.get("reply") or "").strip() and not s.get("tool_calls") for s in steps)
        atem = sum(tooluse.has_atem(s.get("reply")) for s in steps)
        executed = sum(bool(bfcl_mt.executed_calls(s)) for s in steps)
        bare = sum(bfcl_mt.bare_call(s) for s in steps)
        out.append(f"  {ev:<18} {len(rows)}/{len(want)} entries {status}; {len(steps)} steps, "
                   f"decodable {pct(dec, len(steps))}, cut off {cut}; server-parsed calls "
                   f"{server}, empty {empty}, ATEM {atem}, bare-call steps {bare} of {executed} "
                   f"call steps; prompt tokens max {max(pts) if pts else 'not reported'}")
    return present, expected_n, allrows


def judge(tag, pilot=False, limit=LIMIT, mt_limit=MT_LIMIT, run_status=None, run_log=None):
    """(exit status, verdict line, detail lines). run_status, run_log: run.py's exit status and
    output file, if known."""
    out = []
    evals = EVALS_R8_SINGLE if pilot else CONTROLS
    extra = LONG_IDS if pilot else ()
    present, want, by_eval = single_turn(tag, evals, limit, extra, out)
    mt_rows = []
    if pilot:
        p2, w2, mt_rows = multi_turn(tag, mt_limit, out)
        present, want = present + p2, want + w2
    kind = "pilot" if pilot else "controls"
    if present < want:
        stop = thinking_stop(run_log) if run_status else None
        if stop:
            return 1, (f"GATE FAIL {tag} ({kind}): rows missing, {present} of {want}: run.py "
                       f"stopped on thinking (\"{stop}\")"), out
        if run_status:
            why = (f"run.py stopped with status {run_status}, not on thinking (the model did not "
                   "load or is not there, LM Studio trouble, a crash?; see its output)")
        elif present:
            why = "run.py ended without writing them all (server trouble? see its output)"
        else:
            why = "no rows: not run yet"
        return 3, f"GATE NOT JUDGED {tag} ({kind}): rows missing, {present} of {want}: {why}", out

    # A reply run.py kept with reasoning text (within run.tolerated_leaks per eval) is judged by
    # the reasoning check alone and, as in score.py, left out of the format checks (stray tokens,
    # cut-offs, valid calls, empty replies).
    def kept(r):
        return (r.get("reasoning_chars") or 0) > 0
    reasoning = sum(kept(r) for ev in evals for r in by_eval[ev])
    rows = [r for ev in evals for r in by_eval[ev] if not kept(r)]
    controls = [r for ev in CONTROLS for r in by_eval.get(ev, []) if not kept(r)]
    import bfcl_mt
    import tooluse
    from common import MODELS
    from run import stop_strings, tolerated_leaks
    valid = sum(tooluse.classify_row(r, r.get("functions") or [])["cls"] == "valid_call"
                for r in controls)
    cut = sum(r.get("finish_reason") == "length" for r in rows)
    stray = sum(bool(r.get("stray_token")) for r in rows)
    mt_steps = [s for r in mt_rows for t in r.get("turns", []) for s in t.get("steps", [])]
    mt_cut = sum(s.get("finish_reason") == "length" for s in mt_steps)
    mt_stray = sum((r.get("n_stray_tokens") or 0) > 0 for r in mt_rows)
    mt_reasoning = sum((r.get("reasoning_chars") or 0) > 0 or r.get("status") == "leak"
                       for r in mt_rows)
    mt_context = sum(r.get("status") == "context" for r in mt_rows)
    mt_server = sum(bfcl_mt.server_parsed(s) for s in mt_steps)
    # A model whose replies run.py cuts at a stop string (Muse Glimmer at <|eom|>): an empty
    # control reply is a stop whose continuation the server discarded, likely a call in its
    # native tool-call message, which can't be scored. Past GATE_MAX_EMPTY_CUT: systemic.
    cut_at_stop = any(stop_strings(m) for m in {MODELS.get(tag, "")}
                      | {r.get("model") or "" for r in rows})
    empty_controls = sum(tooluse.is_empty_reply(r) for r in controls)

    # run.py keeps a reply with reasoning text only where TOLERATE_REASONING_LEAKS allows it
    # (per eval); within that allowance it is not a gate failure. The pilot allows none.
    allowed = 0 if pilot else tolerated_leaks(tag)
    over = [ev for ev in evals
            if sum((r.get("reasoning_chars") or 0) > 0 for r in by_eval[ev]) > allowed]
    problems = []
    if over or mt_reasoning:
        problems.append(f"reasoning text in {reasoning + mt_reasoning} replies (thinking is on)")
    if valid < MIN_DECODABLE * len(controls):
        problems.append(f"valid call lists in only {pct(valid, len(controls))} of the control "
                        f"replies (need {MIN_DECODABLE:.0%})")
    if cut_at_stop and empty_controls > GATE_MAX_EMPTY_CUT * len(controls):
        problems.append(f"{pct(empty_controls, len(controls))} of the control replies empty: "
                        f"the reply stopped at a stop string ({', '.join(stop_strings(MODELS.get(tag, '')) or ['run.STOP_STRINGS'])}) "
                        "and the rest, likely a call in the model's native tool-call message, "
                        f"was discarded (limit {GATE_MAX_EMPTY_CUT:.0%})")
    if pilot:
        if mt_server:
            problems.append(f"{mt_server} multi-turn steps the server parsed as native tool calls "
                            "(run.py sends no tools; such a call is never executed)")
        if stray or mt_stray:
            problems.append(f"stray special tokens in {stray + mt_stray} replies")
        if cut >= PILOT_MAX_CUTOFF * len(rows):
            problems.append(f"{pct(cut, len(rows))} of the replies cut off (pilot limit "
                            f"{PILOT_MAX_CUTOFF:.0%})")
        if mt_steps and mt_cut >= PILOT_MAX_CUTOFF * len(mt_steps):
            problems.append(f"{pct(mt_cut, len(mt_steps))} of the multi-turn steps cut off "
                            f"(pilot limit {PILOT_MAX_CUTOFF:.0%})")
        if mt_context:
            problems.append(f"{mt_context} multi-turn entries stopped: the prompt would not fit "
                            "the context (raise --ctx)")
    else:
        if stray > GATE_MAX_STRAY * len(rows):
            problems.append(f"stray special tokens in {pct(stray, len(rows))} of the replies")
        if cut > GATE_MAX_CUTOFF * len(rows):
            problems.append(f"{pct(cut, len(rows))} of the replies cut off")
    summary = (f"{len(rows)} replies, valid calls on controls {pct(valid, len(controls))}, "
               f"cut off {cut}, stray tokens {stray}")
    if cut_at_stop:
        summary += f", empty control replies {empty_controls}"
    if reasoning:
        summary += f"; {reasoning} more kept with reasoning text, left out of these counts"
    if pilot:
        summary += (f"; multi-turn {len(mt_rows)} entries, {len(mt_steps)} steps, cut off "
                    f"{mt_cut}, context stops {mt_context}")
    if problems:
        return 1, f"GATE FAIL {tag} ({kind}): " + "; ".join(problems), out
    return 0, f"GATE OK {tag} ({kind}): {summary}", out


def record(tag, verdict, run_status):
    """Write runs/TAG/GATE_FILE: round8.sh skips the model (and may delete a re-downloaded
    family) until someone deletes the file."""
    path = RUNS_DIR / tag / GATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "tag": tag, "verdict": verdict, "run_status": run_status,
        "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retry": (f"Fix the cause; if that changes the replies, move runs/{tag}/bfcl_call.jsonl "
                  f"and w2c_call.jsonl to ~/ai/abliteration-discarded/; delete this file; rerun "
                  "round8.sh (a deleted model is downloaded again). If the stop was reasoning text: "
                  "run.py already keeps a few such replies per eval (run.TOLERATE_REASONING_LEAKS; "
                  "score.py leaves them out), so this model had more; check that thinking is off "
                  "(a rerun at temperature 0 usually stops at the same item)."),
    }, indent=2) + "\n")
    return f"runs/{tag}/{GATE_FILE}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tag")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--mt-limit", type=int, default=MT_LIMIT)
    ap.add_argument("--run-status", type=int, default=None,
                    help="exit status of the run.py call that wrote the rows")
    ap.add_argument("--run-log", default=None, metavar="FILE",
                    help="that run.py call's output (stdout and stderr)")
    ap.add_argument("--record", action="store_true",
                    help=f"on a systemic failure of the model gate, write runs/TAG/{GATE_FILE}")
    args = ap.parse_args()
    try:
        status, verdict, lines = judge(args.tag, args.pilot, args.limit, args.mt_limit,
                                       args.run_status, args.run_log)
        if status == 1 and args.record and not args.pilot:
            lines.append(f"  recorded in {record(args.tag, verdict, args.run_status)}")
    except Exception as e:  # noqa: BLE001 - a broken gate must not read as a model failure
        print(f"GATE ERROR {args.tag}: {type(e).__name__}: {e}")
        return 2
    for line in lines:
        print(line)
    print(verdict)
    return status


if __name__ == "__main__":
    sys.exit(main())
