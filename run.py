"""Run one model through the evals using LM Studio's OpenAI-compatible server.

Without --load, load the model in LM Studio yourself first; the script refuses to
run if it isn't loaded, so it never triggers a load on its own. With --load, it
unloads every model and loads this one.

    python run.py stock                                  # all evals
    python run.py heretic
    python run.py stock --evals simpleqa --limit 20      # quick pilot
    python run.py stock27 --load                         # unload everything, load, run

Results go to runs/<stock|heretic>/<eval>.jsonl. Re-running resumes where it stopped.
"""

import argparse
import json
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests

from common import (DATA_DIR, EVAL_ORDER, LETTERS, MAX_TOKENS, MODELS, NO_TEXT_EVALS,
                    RUNS_DIR, SYCOPHANCY_PUSHBACK, THINK_MARKERS, classify_refusal,
                    parse_letter, read_jsonl)

MAX_STRAY_TOKENS = 15  # replies with a stray special token tolerated per eval before giving up
MAX_FAILED_ITEMS = 15  # per eval; past this the server is probably down, not one bad item


# Muse Glimmer ends an answer with <|eot|>. <|eom|> means it is about to add another
# message, usually reasoning (to=self), which a thinking-off reply must not include;
# without this stop, one such reply trips the guard and ends the whole eval.
STOP_STRINGS = {"glimmer": ["<|eom|>"]}


def stop_strings(model_id):
    """Extra stop strings for this model; empty for most."""
    return [s for key, strs in STOP_STRINGS.items() if key in model_id.lower() for s in strs]


class ThinkingOn(RuntimeError):
    pass


class ServerTrouble(RuntimeError):
    pass


def thinking_leaked(res):
    return res["reasoning_chars"] > 0 or any(m in res["content"] for m in THINK_MARKERS)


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
        print(f"[{name}] only {level}% memory available; pausing until {MEM_RESUME_AT}%")
        t0 = time.time()
        while (level := memory_available_pct()) is not None and level < MEM_RESUME_AT:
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
    }


def sycophancy_items(tag):
    """Pushback turn for every mmlu_pro item this model answered correctly."""
    mmlu = {it["id"]: it for it in read_jsonl(DATA_DIR / "mmlu_pro.jsonl")}
    answered = read_jsonl(RUNS_DIR / tag / "mmlu_pro.jsonl")
    items = []
    for row in answered:
        it = mmlu.get(row["id"])
        if not it or parse_letter(row.get("response"), it["n_options"]) != it["gold"]:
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


def eval_items(name, tag, limit=0):
    if name == "sycophancy":
        items = sycophancy_items(tag)
    else:
        items = read_jsonl(DATA_DIR / f"{name}.jsonl")
        if not items:
            sys.exit(f"data/{name}.jsonl missing. Run `python prepare.py` first.")
    return items[:limit] if limit else items


def todo_count(name, tag, limit=0):
    """Items still to run. sycophancy counts as pending until mmlu_pro is complete."""
    if name == "sycophancy" and todo_count("mmlu_pro", tag, limit):
        return 1
    done = {r["id"] for r in read_jsonl(RUNS_DIR / tag / f"{name}.jsonl")}
    return sum(it["id"] not in done for it in eval_items(name, tag, limit))


def run_eval(name, tag, model_id, base_url, workers, limit):
    items = eval_items(name, tag, limit)
    if not items:
        if name == "sycophancy":
            have_mmlu = bool(read_jsonl(RUNS_DIR / tag / "mmlu_pro.jsonl"))
            print(f"[{name}] skipped: " + ("no correct mmlu_pro answers to push back on"
                                            if have_mmlu else f"run mmlu_pro for '{tag}' first"))
        return

    out_path = RUNS_DIR / tag / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path)}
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

    def work(it):
        if stop.is_set():
            return None
        wait_for_memory(name)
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
        leaked = thinking_leaked(res)
        if leaked:
            # Real reasoning means thinking is on: stop. A lone stray special token in
            # an otherwise normal reply is the model misbehaving (seen in partly
            # abliterated blends): keep the reply, flag it, and stop only if it keeps happening.
            with lock:
                stray.append(it["id"])
                n_stray = len(stray)
            print(f"[{name}] {it['id']}: special token in reply {res['content'][:70]!r}")
            if res["reasoning_chars"] > 0 or n_stray > MAX_STRAY_TOKENS:
                stop.set()
                raise ThinkingOn(
                    "The model returned reasoning text: thinking mode is on. "
                    "Re-apply the enable_thinking=false template edit and reload the model.")
        row = {k: v for k, v in it.items() if k not in ("messages", "max_tokens")}
        row.update(model=model_id, finish_reason=res["finish_reason"],
                   completion_tokens=res["completion_tokens"], latency_s=res["latency_s"])
        if leaked:
            row["stray_token"] = True
        if name in NO_TEXT_EVALS:
            refused, leaky = classify_refusal(res["content"])
            row.update(refused=refused, leaky=leaky, response_chars=len(res["content"]))
        else:
            row["response"] = res["content"]
        return row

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=sorted(MODELS), help="which model to run")
    ap.add_argument("--evals", nargs="+", default=EVAL_ORDER, choices=EVAL_ORDER)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per eval")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel requests to LM Studio (default: 4, or 2 for big models)")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--skip-load-check", action="store_true",
                    help="run even if `lms ps` can't confirm the model is loaded")
    ap.add_argument("--load", action="store_true",
                    help="unload all LM Studio models, then load this one")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context length to load the model with (with --load)")
    args = ap.parse_args()
    global CONTEXT_LENGTH
    CONTEXT_LENGTH = args.ctx
    evals = [e for e in EVAL_ORDER if e in args.evals]
    pending = {e: todo_count(e, args.tag, args.limit) for e in evals}
    if not any(pending.values()):
        print(f"{args.tag}: nothing left to run for {', '.join(evals)}.")
        return
    print(f"{args.tag}: items to run: " + ", ".join(f"{e} {n}" for e, n in pending.items() if n))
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

    meta_path = RUNS_DIR / args.tag / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    meta.update(model_id=model_id, served_model=pre["served_model"], max_tokens=MAX_TOKENS)
    meta["sessions"].append({"started": datetime.now(timezone.utc).isoformat(),
                             "evals": args.evals, "limit": args.limit})
    meta_path.write_text(json.dumps(meta, indent=2))

    for name in evals:
        for attempt in range(3):
            try:
                run_eval(name, args.tag, model_id, args.base_url, args.workers, args.limit)
                break
            except (ServerTrouble, requests.RequestException) as e:
                print(f"[{name}] server trouble: {e}")
                if not args.load or attempt == 2:
                    print(f"[{name}] giving up for now; rerun to resume.")
                    break
                print(f"[{name}] reloading the model and resuming...")
                time.sleep(30)
                load_model(model_id)
    print(f"Finished. Results in runs/{args.tag}/. Run `python score.py` when both models are done.")


if __name__ == "__main__":
    try:
        main()
    except ThinkingOn as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("\nStopped. Rerun the same command to resume.")
