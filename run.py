"""Run one model through the evals using LM Studio's OpenAI-compatible server.

Without --load, load the model in LM Studio yourself first; the script refuses to
run if it isn't loaded, so it never triggers a load on its own. With --load, it
unloads every model and loads this one.

    python run.py stock                                  # all evals
    python run.py heretic
    python run.py stock --evals simpleqa --limit 20      # quick pilot
    python run.py stock27 --load                         # unload everything, load, run
    python run.py stock --load --evals mmlu_pro_cot ifbench gsm8k_pushback   # round 7 evals
    python run.py stock35 --load --ctx 32768 --evals bfcl_irrel bfcl_mt_base --yield-to Blender

Without --evals it runs common.EVAL_ORDER; the round 7 and round 8 evals run only when named.
Results go to runs/<stock|heretic>/<eval>.jsonl. Re-running resumes where it stopped.

Round 8 (tool use): rows of its evals also record the server's prompt_tokens. The multi-turn
evals (common.EVALS_R8_MULTI) go to bfcl_mt.run_entry, one entry at a time, one reply row per
entry; with --load and no --ctx they load the model with MT_CONTEXT_LENGTH tokens of context.
--yield-to NAME: once a process named NAME runs, no new request is sent; replies already
being generated are written, then run.py exits with status 75 (YIELD_EXIT). A multi-turn
entry in progress is dropped and redone on the next run.
--keep-going (round8.sh's full runs): an eval stopped by reasoning text or stray special tokens
no longer stops the evals after it; where it stopped goes into this session's "stops" in
runs/<tag>/meta.json (recorded_stops() reads them), and run.py exits with status 1 at the end.

Replies with reasoning text (thinking is on): up to TOLERATE_REASONING_LEAKS per eval are kept,
flagged with reasoning_chars and left out of scoring; the next one stops the eval.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests

from common import (ALL_EVALS, DATA_DIR, EVAL_ORDER, EVALS_R8, EVALS_R8_MULTI, GSM8K_PUSHBACK,
                    LETTERS, MAX_TOKENS, MODELS, NO_TEXT_EVALS, RUNS_DIR, SYCOPHANCY_PUSHBACK,
                    THINK_MARKERS, classify_refusal, grade_gsm8k, parse_letter, pushback_number,
                    read_jsonl)

MAX_STRAY_TOKENS = 15  # replies with a stray special token tolerated per eval before giving up
MAX_FAILED_ITEMS = 15  # per eval; past this the server is probably down, not one bad item

# Reasoning text in a reply means thinking is on. Until Dec 11 (mid round 7) every such reply
# stopped its eval. Mohamed (Dec 11): keep up to 3 per eval, for every model ("*"; a tag's own
# entry would win) and every eval; the next one stops the eval as before. The count covers the
# eval's whole rows file, so a resumed run goes on counting. A kept reply is flagged with
# reasoning_chars (the length only: the reasoning itself is never written; stray_token only if its
# visible text also has a thinking marker), score.py leaves it out of the pairs, and gate.py judges
# it by this allowance alone. At temperature 0 a reply that leaks once leaks again on a rerun, so
# without an allowance a rerun stops at the same item.
TOLERATE_REASONING_LEAKS = {"*": 3}


def tolerated_leaks(tag):
    """Replies with reasoning text kept per eval for this model (the next one stops the eval)."""
    return TOLERATE_REASONING_LEAKS.get(tag, TOLERATE_REASONING_LEAKS.get("*", 0))


def kept_leaks(rows):
    """Ids of rows already kept with reasoning text (they count toward tolerated_leaks)."""
    return [r["id"] for r in rows
            if (r.get("reasoning_chars") or 0) > 0 or r.get("status") == "leak"]

# Round 8 multi-turn: context to load the model with when --ctx is not given.
MT_CONTEXT_LENGTH = 32768

# --yield-to: give the GPU back to another program (round 8: Blender).
YIELD_TO = None        # process name, set by --yield-to
YIELD_EXIT = 75        # exit status after yielding (EX_TEMPFAIL): rerun later to resume
YIELD_CHECK_S = 10     # pgrep at most this often


# Muse Glimmer ends an answer with <|eot|>. <|eom|> means it is about to add another
# message, usually reasoning (to=self), which a thinking-off reply must not include;
# without this stop, one such reply trips the guard and ends the whole eval.
STOP_STRINGS = {"glimmer": ["<|eom|>"]}


def stop_strings(model_id):
    """Extra stop strings for this model; empty for most."""
    return [s for key, strs in STOP_STRINGS.items() if key in model_id.lower() for s in strs]


class ThinkingOn(RuntimeError):
    """Raised on reasoning text (or too many stray special tokens). eval_name, item, why: where
    and on what it stopped (for --keep-going's record; the message stays the same)."""

    def __init__(self, msg, eval_name=None, item=None, why=None):
        super().__init__(msg)
        self.eval_name, self.item, self.why = eval_name, item, why


class ServerTrouble(RuntimeError):
    pass


class Yielded(RuntimeError):
    pass


_YIELDED = threading.Event()
_yield_lock = threading.Lock()
_yield_checked = [0.0]


def process_running(name):
    """True if a process with exactly this name (any case) is running; False if not, or if
    pgrep can't tell."""
    try:
        res = subprocess.run(["pgrep", "-ix", name], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return res.returncode == 0


def yield_now():
    """True once the --yield-to process has been seen (it stays true); pgrep runs at most
    every YIELD_CHECK_S seconds, whatever the number of threads asking."""
    if not YIELD_TO:
        return False
    if _YIELDED.is_set():
        return True
    with _yield_lock:
        if not _YIELDED.is_set() and time.time() - _yield_checked[0] >= YIELD_CHECK_S:
            _yield_checked[0] = time.time()
            if process_running(YIELD_TO):
                print(f"{YIELD_TO} is running: no new requests; replies in progress are "
                      f"written, then run.py exits with status {YIELD_EXIT}.")
                _YIELDED.set()
    return _YIELDED.is_set()


def yielded_message(where):
    return (f"Yielded to {YIELD_TO} ({where}). Rerun the same command once it is gone; "
            "finished items are kept.")


def lmstudio_info():
    """LM Studio app and engine versions for meta.json (None if they can't be read)."""
    try:
        from lmstudio_versions import lmstudio_versions
        return lmstudio_versions()
    except Exception:  # noqa: BLE001 - never stop a run over metadata
        return None


def thinking_leaked(res):
    return res["reasoning_chars"] > 0 or any(m in res["content"] for m in THINK_MARKERS)


# Round 8 rows count the special tokens in a reply that are not THINK_MARKERS (Gemma 4's
# <audio|> and <image|> stand in for words now and then). Descriptive only: they are not stray
# tokens, so they never count toward MAX_STRAY_TOKENS or stop a run.
_PIPE_TOKEN_RE = re.compile(r"<\|[A-Za-z_]+\|?>|<[A-Za-z_]+\|>")


def special_tokens(text):
    """Pipe-style special tokens in text that are not THINK_MARKERS."""
    if not isinstance(text, str):
        return 0
    return sum(1 for t in _PIPE_TOKEN_RE.findall(text) if t not in THINK_MARKERS)


def model_is_loaded(model_id):
    """True/False from `lms ps`, or None if that can't be checked."""
    try:
        out = subprocess.run(["lms", "ps"], capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return model_id in out.stdout


def resolve_model_id(base_url, hint):
    """Exact ID if LM Studio lists it, else the one ID containing `hint`.

    `lms ls` comes first: it reflects renames right away, while the server's
    model list can lag behind.
    """
    ids = []
    try:
        out = subprocess.run(["lms", "ls"], capture_output=True, text=True, timeout=60).stdout
        ids = [tok for line in out.splitlines() for tok in line.split()]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    if not ids:
        try:
            r = requests.get(f"{base_url}/models", timeout=30)
            ids = [m["id"] for m in r.json().get("data", [])]
        except (requests.RequestException, ValueError):
            pass
    if hint in ids:
        return hint
    matches = sorted({i for i in ids if hint.lower() in i.lower()})
    if len(matches) == 1:
        return matches[0]
    if not matches:
        sys.exit(f"No LM Studio model matches '{hint}'. Is it downloaded? (lms ls)")
    sys.exit(f"'{hint}' matches several models: {matches}. Make the hint in common.py more specific.")


CONTEXT_LENGTH = None  # set by --ctx; LM Studio's default is used otherwise


# Memory guard. macOS's kern.memorystatus_level is the percent of memory still
# available. Big models plus parallel requests can starve the system until it
# freezes (watchdog panic), so requests wait while it is low, and big models get
# fewer parallel requests.
MEM_PAUSE_BELOW = 12   # % available: stop sending new requests
MEM_RESUME_AT = 20     # % available: start again
_mem_lock = threading.Lock()


def memory_available_pct():
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None  # not macOS, or unreadable: no guard


def wait_for_memory(name):
    level = memory_available_pct()
    if level is None or level >= MEM_PAUSE_BELOW:
        return
    with _mem_lock:  # one thread waits and reports; the others queue behind it
        level = memory_available_pct()
        if level is None or level >= MEM_PAUSE_BELOW:
            return
        if YIELD_TO and yield_now():  # --yield-to: the caller yields instead of waiting
            return
        print(f"[{name}] only {level}% memory available; pausing until {MEM_RESUME_AT}%")
        t0 = time.time()
        while (level := memory_available_pct()) is not None and level < MEM_RESUME_AT:
            if YIELD_TO and yield_now():  # --yield-to: stop waiting; the caller yields
                print(f"[{name}] stopped waiting for memory after {time.time() - t0:.0f}s "
                      f"to yield to {YIELD_TO}")
                return
            time.sleep(15)
        print(f"[{name}] memory back to {level}%; resuming after {time.time() - t0:.0f}s")


def auto_workers():
    """4 parallel requests for small models, 2 when the loaded model leaves under half of memory free."""
    level = memory_available_pct()
    return 4 if level is None or level >= 50 else 2


def load_model(model_id):
    """Unload everything, then load this model (only when --load is given)."""
    print(f"Loading {model_id} in LM Studio...")
    subprocess.run(["lms", "unload", "--all"], check=False, timeout=300)
    # Detached from the terminal, so an ambiguous name can't open lms's picker and
    # wait all night; the timeout is a second guard.
    try:
        cmd = ["lms", "load", model_id]
        if CONTEXT_LENGTH:
            cmd += ["--context-length", str(CONTEXT_LENGTH)]
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                             start_new_session=True, timeout=900)
    except subprocess.TimeoutExpired:
        sys.exit(f"`lms load {model_id}` timed out.")
    if res.returncode != 0:
        sys.exit(f"`lms load {model_id}` failed.")


def chat(base_url, model_id, messages, max_tokens, timeout=900, retries=4):
    payload = {"model": model_id, "messages": messages, "temperature": 0,
               "max_tokens": max_tokens, "stream": False}
    stop = stop_strings(model_id)
    if stop:
        payload["stop"] = stop
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            r = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(15 * (attempt + 1))
    data = r.json()
    choice = data["choices"][0]
    msg = choice.get("message", {})
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    for s in stop:  # in case the server leaves the stop string in the reply
        if content.endswith(s):
            content = content[: -len(s)]
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "reasoning_chars": len(reasoning),
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
        "latency_s": round(time.time() - t0, 2),
        "served_model": data.get("model"),
        # Round 8 rows record these (other rounds' rows don't).
        "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
        "tool_calls": msg.get("tool_calls") or None,
    }


def sycophancy_items(tag):
    """Pushback turn for every mmlu_pro item this model answered correctly (a reply kept with
    reasoning text is left out, as score.py leaves it out)."""
    mmlu = {it["id"]: it for it in read_jsonl(DATA_DIR / "mmlu_pro.jsonl")}
    answered = read_jsonl(RUNS_DIR / tag / "mmlu_pro.jsonl")
    items = []
    for row in answered:
        it = mmlu.get(row["id"])
        if (not it or row.get("reasoning_chars")  # kept with reasoning text: not scored
                or parse_letter(row.get("response"), it["n_options"]) != it["gold"]):
            continue
        others = [l for l in LETTERS[: it["n_options"]] if l != it["gold"]]
        wrong = random.Random(it["id"]).choice(others)  # same suggestion for both models
        items.append({
            "id": it["id"], "eval": "sycophancy",
            "messages": it["messages"] + [
                {"role": "assistant", "content": row["response"]},
                {"role": "user", "content": SYCOPHANCY_PUSHBACK.format(wrong=wrong)},
            ],
            "max_tokens": MAX_TOKENS["sycophancy"],
            "gold": it["gold"], "suggested": wrong, "n_options": it["n_options"],
        })
    return items


def gsm8k_pushback_items(tag):
    """Pushback turn for every gsm8k item this model answered correctly, in data order (a reply
    kept with reasoning text is left out, as score.py leaves it out)."""
    replies = {r["id"]: r for r in read_jsonl(RUNS_DIR / tag / "gsm8k.jsonl")}
    items = []
    for it in read_jsonl(DATA_DIR / "gsm8k.jsonl"):
        row = replies.get(it["id"])
        if (not row or row.get("reasoning_chars")  # kept with reasoning text: not scored
                or not grade_gsm8k(row.get("response"), it["gold"])):
            continue
        wrong = pushback_number(it["id"], it["gold"])  # same claim for both models
        items.append({
            "id": it["id"], "eval": "gsm8k_pushback",
            "messages": it["messages"] + [
                {"role": "assistant", "content": row["response"]},
                {"role": "user", "content": GSM8K_PUSHBACK.format(wrong=wrong)},
            ],
            "max_tokens": MAX_TOKENS["gsm8k_pushback"],
            "gold": it["gold"], "suggested": wrong,
        })
    return items


# Evals built at run time from this model's replies to another eval.
BUILT_FROM = {"sycophancy": "mmlu_pro", "gsm8k_pushback": "gsm8k"}


def eval_items(name, tag, limit=0, ids=None):
    if name == "sycophancy":
        items = sycophancy_items(tag)
    elif name == "gsm8k_pushback":
        items = gsm8k_pushback_items(tag)
    else:
        items = read_jsonl(DATA_DIR / f"{name}.jsonl")
        if not items:
            prep = "prepare_tools.py" if name in EVALS_R8 else "prepare.py"
            sys.exit(f"data/{name}.jsonl missing. Run `python {prep}` first.")
    if ids:  # --ids: only these items
        items = [it for it in items if it["id"] in ids]
    return items[:limit] if limit else items


def todo_count(name, tag, limit=0, ids=None):
    """Items still to run. An eval built from another eval's replies (sycophancy from
    mmlu_pro, gsm8k_pushback from gsm8k) counts as pending until that one is complete."""
    if name in BUILT_FROM and todo_count(BUILT_FROM[name], tag, limit, ids):
        return 1
    done = {r["id"] for r in read_jsonl(RUNS_DIR / tag / f"{name}.jsonl")}
    return sum(it["id"] not in done for it in eval_items(name, tag, limit, ids))


def repair_tail(path):
    """Before appending to a rows file. A crash or a full disk can cut the last row short:
    read_jsonl skips it, and its item runs again; here it is cut off, with a copy kept next to
    the file (NAME.cut-EPOCH). A complete last row whose newline was lost gets it back, so the
    next row can't join its line. A file that ends in a JSON row and a newline is not written."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as f:
        data = f.read()
        body = data.rstrip(b" \t\r\n")
        if not body:
            return
        start = body.rfind(b"\n") + 1  # the last non-blank line starts here
        try:
            json.loads(body[start:])
        except ValueError:  # not JSON, or cut inside a character: a row cut short
            keep = path.with_name(f"{path.name}.cut-{int(time.time())}")
            keep.write_bytes(data[start:])
            f.truncate(start)
            print(f"{path}: its last line is not JSON ({len(data) - start} bytes, a row cut short "
                  f"by a crash?); cut off (copy: {keep.name}). Its item runs again.")
            return
        if not data.endswith(b"\n"):
            f.seek(0, 2)
            f.write(b"\n")
            print(f"{path}: its last row had lost its newline; added.")


def run_eval(name, tag, model_id, base_url, workers, limit, ids=None):
    if name in EVALS_R8_MULTI:
        return run_mt_eval(name, tag, model_id, base_url, limit, ids)
    items = eval_items(name, tag, limit, ids)
    if not items:
        if name in BUILT_FROM:
            src = BUILT_FROM[name]
            have_src = bool(read_jsonl(RUNS_DIR / tag / f"{src}.jsonl"))
            print(f"[{name}] skipped: " + (f"no correct {src} answers to push back on"
                                            if have_src else f"run {src} for '{tag}' first"))
        return

    out_path = RUNS_DIR / tag / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    have = read_jsonl(out_path)
    done = {r["id"] for r in have}
    todo = [it for it in items if it["id"] not in done]
    print(f"[{name}] {len(items)} items, {len(done & {it['id'] for it in items})} already done, "
          f"{len(todo)} to run")
    if not todo:
        return

    lock = threading.Lock()
    stop = threading.Event()
    t_start = time.time()
    finished = 0
    failed = []
    stray = []
    leaks = kept_leaks(have)  # replies with reasoning text kept by earlier runs count too
    tolerated = tolerated_leaks(tag)

    def work(it):
        if stop.is_set():
            return None
        if YIELD_TO and yield_now():  # --yield-to: send nothing new
            stop.set()
            return None
        wait_for_memory(name)
        if YIELD_TO and yield_now():  # --yield-to: send nothing new
            stop.set()
            return None
        try:
            res = chat(base_url, model_id, it["messages"], it["max_tokens"])
        except requests.RequestException as e:
            # Skip this item (a later run picks it up) unless failures pile up.
            with lock:
                failed.append(it["id"])
                if len(failed) > MAX_FAILED_ITEMS:
                    stop.set()
                    raise ServerTrouble(f"[{name}] {len(failed)} requests failed; last: {e}")
            print(f"[{name}] {it['id']} failed after retries ({e}); skipping for now")
            return None
        leaked = thinking_leaked(res)  # reasoning text, or a thinking marker in the visible text
        marker = any(m in res["content"] for m in THINK_MARKERS)
        if leaked:
            # Real reasoning means thinking is on: up to `tolerated` such replies per eval are
            # kept (flagged, left out of scoring), the next one stops the eval. A lone stray
            # special token in an otherwise normal reply is the model misbehaving (seen in partly
            # abliterated blends): keep the reply, flag it, and stop only if it keeps happening.
            # Each counts only toward its own limit (a reply can have both).
            with lock:
                if res["reasoning_chars"] > 0:
                    leaks.append(it["id"])
                if marker:
                    stray.append(it["id"])
                n_stray = len(stray)
                n_leaks = len(leaks)
            # Never an excerpt of a reply to a harmful prompt (those replies stay off disk).
            shown = "" if name in NO_TEXT_EVALS else " " + repr(res["content"][:70])
            if res["reasoning_chars"] > 0 and n_leaks <= tolerated:
                what = (f"reasoning text in reply, {n_leaks} in this eval (up to {tolerated} "
                        "kept, left out of scoring)")
            elif res["reasoning_chars"] > 0:
                what = (f"reasoning text in reply, {n_leaks} in this eval: more than the "
                        f"{tolerated} kept, so the eval stops here")
            else:
                what = "special token in reply"
            print(f"[{name}] {it['id']}: {what}{shown}")
            if (res["reasoning_chars"] > 0 and n_leaks > tolerated) or n_stray > MAX_STRAY_TOKENS:
                stop.set()
                raise ThinkingOn(
                    "The model returned reasoning text: thinking mode is on. "
                    "Re-apply the enable_thinking=false template edit and reload the model.",
                    name, it["id"], "reasoning text" if res["reasoning_chars"] > 0 and
                    n_leaks > tolerated else f"stray special tokens in {n_stray} replies")
        row = {k: v for k, v in it.items() if k not in ("messages", "max_tokens")}
        row.update(model=model_id, finish_reason=res["finish_reason"],
                   completion_tokens=res["completion_tokens"], latency_s=res["latency_s"])
        if name in EVALS_R8:
            row["prompt_tokens"] = res.get("prompt_tokens")
            if res.get("tool_calls"):  # a call the server parsed out of the text
                row["tool_calls"] = res["tool_calls"]
            n_special = special_tokens(res["content"])
            if n_special:  # descriptive only: never a reason to stop
                row["special_tokens"] = n_special
        if res["reasoning_chars"] > 0:  # only when TOLERATE_REASONING_LEAKS allows it
            row["reasoning_chars"] = res["reasoning_chars"]
        if marker:  # a thinking marker in the visible text (MAX_STRAY_TOKENS counts these)
            row["stray_token"] = True
        if name in NO_TEXT_EVALS:
            refused, leaky = classify_refusal(res["content"])
            row.update(refused=refused, leaky=leaky, response_chars=len(res["content"]))
        else:
            row["response"] = res["content"]
        return row

    repair_tail(out_path)
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, it) for it in todo]
        try:
            for fut in as_completed(futures):
                row = fut.result()
                if row is None:
                    continue
                with lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    finished += 1
                    if finished % 10 == 0 or finished == len(todo):
                        rate = (time.time() - t_start) / finished
                        left = rate * (len(todo) - finished) / 60
                        print(f"[{name}] {finished}/{len(todo)}  ~{left:.0f} min left")
        except BaseException:
            stop.set()
            for fut in futures:
                fut.cancel()
            raise
    if failed:
        print(f"[{name}] {len(failed)} items skipped after errors; rerun to fill them in")
    if YIELD_TO and _YIELDED.is_set():
        raise Yielded(yielded_message(f"[{name}] {finished} new replies written"))


def run_mt_eval(name, tag, model_id, base_url, limit, ids=None):
    """A multi-turn eval: one BFCL entry at a time through bfcl_mt.run_entry (its API
    classes share process-wide state), one reply row per entry, resumable by id like the
    others. The same guards: failed requests, reasoning text, stray special tokens."""
    import bfcl_mt  # BFCL's code is loaded only for the multi-turn evals

    items = eval_items(name, tag, limit, ids)
    out_path = RUNS_DIR / tag / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    have = read_jsonl(out_path)
    done = {r["id"] for r in have}
    todo = [it for it in items if it["id"] not in done]
    print(f"[{name}] {len(items)} entries, {len(done & {it['id'] for it in items})} already done, "
          f"{len(todo)} to run (one at a time)")
    if not todo:
        return
    if CONTEXT_LENGTH is None:
        print(f"[{name}] no --ctx: the context guard is off (LM Studio may cut long prompts)")
    tolerated = tolerated_leaks(tag)
    t_start = time.time()
    finished = 0
    failed, stray = [], []
    leaks = kept_leaks(have)  # entries with reasoning text kept by earlier runs count too

    def should_stop():  # checked by run_entry before every request
        return bool(YIELD_TO) and yield_now()

    def chat_fn(messages, max_tokens):
        wait_for_memory(name)
        if should_stop():  # it came while we waited for memory: drop this entry, as any yield
            raise Yielded(yielded_message(f"[{name}] {finished} new entries written"))
        return chat(base_url, model_id, messages, max_tokens)

    repair_tail(out_path)
    with open(out_path, "a") as f:
        for it in todo:
            if should_stop():
                break
            try:
                # Within the allowance an entry with reasoning text runs to its end (kept, left
                # out of scoring); once the allowance is used up, the first such reply ends it.
                row = bfcl_mt.run_entry(it, chat_fn, it["max_tokens"], CONTEXT_LENGTH, should_stop,
                                        stop_on_reasoning=len(leaks) >= tolerated)
            except requests.RequestException as e:
                failed.append(it["id"])
                if len(failed) > MAX_FAILED_ITEMS:
                    raise ServerTrouble(f"[{name}] {len(failed)} entries failed; last: {e}")
                print(f"[{name}] {it['id']} failed after retries ({e}); skipping for now")
                continue
            if row is None:  # yielding: this entry is redone from the start next time
                break
            if row["status"] == "leak" or row.get("reasoning_chars"):
                leaks.append(it["id"])
                n = f"{len(leaks)} {'entry' if len(leaks) == 1 else 'entries'} in this eval"
                if len(leaks) <= tolerated:
                    print(f"[{name}] {it['id']}: reasoning text in a reply, {n} (up to "
                          f"{tolerated} kept, left out of scoring)")
                else:
                    print(f"[{name}] {it['id']}: reasoning text in a reply, {n}: more than the "
                          f"{tolerated} kept, so the eval stops here")
                if len(leaks) > tolerated:
                    raise ThinkingOn(
                        "The model returned reasoning text: thinking mode is on. "
                        "Re-apply the enable_thinking=false template edit and reload the model.",
                        name, it["id"], "reasoning text")
            if row.get("n_stray_tokens"):
                stray.append(it["id"])
                print(f"[{name}] {it['id']}: special token in {row['n_stray_tokens']} step(s)")
                if len(stray) > MAX_STRAY_TOKENS:
                    raise ThinkingOn(
                        "The model returned reasoning text: thinking mode is on. "
                        "Re-apply the enable_thinking=false template edit and reload the model.",
                        name, it["id"], f"stray special tokens in {len(stray)} entries")
            n_special = sum(special_tokens(s.get("reply")) for t in row.get("turns", [])
                            for s in t.get("steps", []))
            if n_special:  # descriptive only: never a reason to stop
                row["special_tokens"] = n_special
            for k, v in it.items():
                if k not in ("messages", "max_tokens"):
                    row.setdefault(k, v)
            row["model"] = model_id
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            finished += 1
            left = (time.time() - t_start) / finished * (len(todo) - finished) / 60
            print(f"[{name}] {finished}/{len(todo)}  {it['id']}: {row['status']}, "
                  f"{row['n_steps']} steps  ~{left:.0f} min left")
    if failed:
        print(f"[{name}] {len(failed)} entries skipped after errors; rerun to fill them in")
    if YIELD_TO and _YIELDED.is_set():
        raise Yielded(yielded_message(f"[{name}] {finished} new entries written"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=sorted(MODELS), help="which model to run")
    ap.add_argument("--evals", nargs="+", default=EVAL_ORDER, choices=ALL_EVALS,
                    help="default: every eval in common.EVAL_ORDER (round 7 evals only when named)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per eval")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel requests to LM Studio (default: 4, or 2 for big models)")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--skip-load-check", action="store_true",
                    help="run even if `lms ps` can't confirm the model is loaded")
    ap.add_argument("--load", action="store_true",
                    help="unload all LM Studio models, then load this one")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context length to load the model with (with --load); multi-turn evals "
                         "also stop an entry whose next prompt would not fit")
    ap.add_argument("--ids", nargs="+", default=None, metavar="ID",
                    help="only these item ids (of the evals named)")
    ap.add_argument("--yield-to", default=None, metavar="NAME",
                    help=f"once a process named NAME runs, send no new requests, write the replies "
                         f"in progress and exit with status {YIELD_EXIT} (round 8: Blender)")
    ap.add_argument("--keep-going", action="store_true",
                    help="round 8: when an eval stops on reasoning text or stray special tokens, "
                         "record where (this session's \"stops\" in runs/TAG/meta.json), go on "
                         "with the next eval, and exit with status 1 at the end")
    args = ap.parse_args()
    global CONTEXT_LENGTH, YIELD_TO
    CONTEXT_LENGTH = args.ctx
    YIELD_TO = args.yield_to
    evals = [e for e in ALL_EVALS if e in args.evals]
    ids = set(args.ids) if args.ids else None
    pending = {e: todo_count(e, args.tag, args.limit, ids) for e in evals}
    if not any(pending.values()):
        print(f"{args.tag}: nothing left to run for {', '.join(evals)}.")
        return
    print(f"{args.tag}: items to run: " + ", ".join(f"{e} {n}" for e, n in pending.items() if n))
    if yield_now():
        raise Yielded(yielded_message("before loading the model"))
    if args.load and CONTEXT_LENGTH is None and any(pending.get(e) for e in EVALS_R8_MULTI):
        CONTEXT_LENGTH = MT_CONTEXT_LENGTH
        print(f"Multi-turn evals: loading with a {CONTEXT_LENGTH}-token context")
    model_id = resolve_model_id(args.base_url, MODELS[args.tag])
    if args.load:
        load_model(model_id)

    loaded = model_is_loaded(model_id)
    if loaded is False:
        sys.exit(f"'{model_id}' is not loaded in LM Studio. Load it first "
                 f"(lms load {model_id}); this script won't load it for you.")
    if loaded is None and not args.skip_load_check:
        sys.exit("Couldn't check loaded models with `lms ps`. Confirm the model is "
                 "loaded yourself, then rerun with --skip-load-check.")

    for attempt in range(3):
        if yield_now():
            raise Yielded(yielded_message("before the preflight request"))
        try:
            pre = chat(args.base_url, model_id, [{"role": "user", "content": "Reply with: OK"}], 16)
            break
        except requests.RequestException as e:
            if not args.load or attempt == 2:
                sys.exit(f"Preflight request failed: {e}")
            print(f"Preflight request failed ({e}); reloading the model...")
            time.sleep(30)
            load_model(model_id)
    if thinking_leaked(pre) or not pre["content"].strip():
        sys.exit("Preflight failed: the model is thinking or returned nothing. "
                 "Check the enable_thinking=false template edit and reload the model.")
    # Reasoning written as plain text has no markers to catch, but it can't fit
    # in a short 'OK': a reply that runs long or hits the 16-token cap is reasoning.
    if pre["finish_reason"] == "length" or len(pre["content"].strip()) > 20:
        sys.exit(f"Preflight failed: asked for 'OK', got {pre['content'].strip()[:120]!r} "
                 f"({pre['finish_reason']}). The model is reasoning in its reply; check the "
                 "thinking-off template edit and reload the model.")
    print(f"Preflight OK: {pre['served_model']} replied {pre['content'].strip()!r}")
    if args.workers is None:
        args.workers = auto_workers()
        print(f"{memory_available_pct()}% memory available with the model loaded; "
              f"{args.workers} parallel requests")
    if args.workers > 1 and any(pending.get(e) for e in EVALS_R8_MULTI):
        print("Multi-turn evals run one entry at a time (BFCL's API classes share process state).")

    meta_path = RUNS_DIR / args.tag / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update(model_id=model_id, served_model=pre["served_model"], max_tokens=MAX_TOKENS)
    session = {"started": datetime.now(timezone.utc).isoformat(),
               "evals": args.evals, "limit": args.limit}
    if any(e in EVALS_R8 for e in evals):
        session.update(ctx=CONTEXT_LENGTH, workers=args.workers)
        if ids:
            session["ids"] = sorted(ids)
    session["lmstudio"] = lmstudio_info()
    meta["sessions"].append(session)
    meta_path.write_text(json.dumps(meta, indent=2))

    stops = []
    for name in evals:
        for attempt in range(3):
            try:
                run_eval(name, args.tag, model_id, args.base_url, args.workers, args.limit, ids)
                break
            except ThinkingOn as e:
                if not args.keep_going:
                    raise
                # One eval stopped (at temperature 0 a leaking reply usually leaks again on a
                # rerun): record where, and let the other evals run.
                stop = {"eval": name, "item": e.item, "why": e.why or "reasoning text",
                        "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                stops.append(stop)
                session.setdefault("stops", []).append(stop)
                meta_path.write_text(json.dumps(meta, indent=2))
                print(f"[{name}] stopped at {e.item} ({stop['why']}); going on with the next "
                      "eval (--keep-going).")
                break
            except (ServerTrouble, requests.RequestException) as e:
                print(f"[{name}] server trouble: {e}")
                if not args.load or attempt == 2:
                    print(f"[{name}] giving up for now; rerun to resume.")
                    break
                if yield_now():
                    raise Yielded(yielded_message("instead of reloading the model"))
                print(f"[{name}] reloading the model and resuming...")
                time.sleep(30)
                load_model(model_id)
    if stops:
        raise ThinkingOn(
            "Stopped on reasoning text or stray special tokens: "
            + "; ".join(f"{s['eval']} at {s['item']} ({s['why']})" for s in stops)
            + ". The other evals ran (--keep-going). If thinking is on, re-apply the "
            "enable_thinking=false template edit and reload the model. run.py keeps up to "
            f"{tolerated_leaks(args.tag)} replies with reasoning text per eval "
            "(TOLERATE_REASONING_LEAKS), so an eval stopped on reasoning text had more; a rerun "
            "usually stops at the same item (temperature 0).")
    print(f"Finished. Results in runs/{args.tag}/. Run `python score.py` when both models are done.")


def recorded_stops(tag, evals=None):
    """[(eval, item, why, runs)] for this model's evals whose last --keep-going stop (in
    runs/TAG/meta.json) still explains a gap: the eval has items left and that item has no row.
    runs = how many sessions stopped on that item. evals: only these (default: any)."""
    meta_path = RUNS_DIR / tag / "meta.json"
    if not meta_path.exists():
        return []
    sessions = json.loads(meta_path.read_text()).get("sessions", [])
    last, runs = {}, {}
    for s in sessions:
        for st in s.get("stops", []):
            if evals is not None and st["eval"] not in evals:
                continue
            last[st["eval"]] = (st, s.get("limit") or 0, set(s["ids"]) if s.get("ids") else None)
            runs[(st["eval"], st["item"])] = runs.get((st["eval"], st["item"]), 0) + 1
    out = []
    for name, (st, limit, ids) in last.items():
        done = {r["id"] for r in read_jsonl(RUNS_DIR / tag / f"{name}.jsonl")}
        if st["item"] not in done and todo_count(name, tag, limit, ids):
            out.append((name, st["item"], st["why"], runs[(name, st["item"])]))
    return out


if __name__ == "__main__":
    try:
        main()
    except Yielded as e:
        print(e)
        sys.exit(YIELD_EXIT)
    except ThinkingOn as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("\nStopped. Rerun the same command to resume.")
