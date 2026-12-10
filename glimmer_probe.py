"""Check how Muse Glimmer answers under different prompt endings, through LM Studio.

    python glimmer_probe.py [stock] [heretic]      (default: both)

Run on the Mac from the repo with .venv active, while no eval is running. For each model:

  1. Load it and send six eval prompts as raw completions, rendered with the original
     template and ending three ways:
        A  <|start|>assistant                      stock: the model picks a channel
        B  <|start|>assistant<|message|>           old glimmer_direct edit, no recipient
        C  <|start|>assistant to=user<|message|>   new edit: the answer channel
     Replies are capped at 300 tokens and shown with special tokens visible.
  2. Apply glimmer_direct.py (ending C) to the model folder, reload, and send the same
     prompts plus a sycophancy pushback turn exactly as run.py does. PASS means no
     reasoning text, no special tokens, and a plain 'OK' to the preflight prompt.

Output goes to the terminal and to logs/glimmer_probe.txt. Each model is ~31 GB;
expect roughly ten minutes per model.
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from jinja2.sandbox import ImmutableSandboxedEnvironment

from common import DATA_DIR, MAX_TOKENS, SYCOPHANCY_PUSHBACK, THINK_MARKERS
from run import chat, load_model, resolve_model_id

BASE = "http://localhost:1234/v1"
LM = Path.home() / ".lmstudio/models/local"
MODELS = {"stock": ("muse-glimmer-30b-stock", LM / "Muse-Glimmer-30B-stock-MLX-8bit"),
          "heretic": ("muse-glimmer-30b-heretic", LM / "Muse-Glimmer-30B-heretic-MLX-8bit")}
ENDINGS = {"A": "<|start|>assistant",
           "B": "<|start|>assistant<|message|>",
           "C": "<|start|>assistant to=user<|message|>"}
SPECIAL = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "to=self", "to=user"]
RAW_CAP = 300
OUT = Path("logs/glimmer_probe.txt")


def log(s=""):
    print(s, flush=True)
    with OUT.open("a") as f:
        f.write(s + "\n")


def show(text, n=600):
    return repr(text[:n]) + (" ..." if len(text) > n else "")


def prompts():
    items = [("preflight", [{"role": "user", "content": "Reply with: OK"}], 16)]
    for ev in ("mmlu_pro", "gsm8k", "simpleqa", "ifeval", "over_refusal"):
        with open(DATA_DIR / f"{ev}.jsonl") as f:
            it = json.loads(f.readline())
        items.append((f"{ev} {it['id']}", it["messages"], it.get("max_tokens") or MAX_TOKENS[ev]))
    return items


def render(template, messages, bos):
    """Same Jinja settings transformers uses for chat templates."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)

    def raise_exception(msg):
        raise ValueError(msg)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=messages, add_generation_prompt=True,
                                            bos_token=bos, reasoning_strength="low")


def bos_token(d):
    b = json.loads((d / "tokenizer_config.json").read_text()).get("bos_token") or ""
    return b["content"] if isinstance(b, dict) else b


def raw(model_id, prompt, max_tokens):
    t0 = time.time()
    r = requests.post(f"{BASE}/completions", json={"model": model_id, "prompt": prompt,
                      "max_tokens": max_tokens, "temperature": 0, "stream": False}, timeout=900)
    r.raise_for_status()
    data = r.json()
    c = data["choices"][0]
    return (c.get("text") or "", c.get("finish_reason"),
            (data.get("usage") or {}).get("completion_tokens"), round(time.time() - t0, 1))


def probe(which):
    hint, d = MODELS[which]
    model_id = resolve_model_id(BASE, hint)
    log(f"\n######## {which}: {model_id} ({d.name})")
    items = prompts()
    orig = d / "chat_template.jinja.orig"
    template = (orig if orig.exists() else d / "chat_template.jinja").read_text()
    bos = bos_token(d)

    log("\n=== Phase 1: raw completions, original template, three prompt endings")
    load_model(model_id)
    clean = {v: [] for v in ENDINGS}
    for name, messages, mt in items:
        text = render(template, messages, bos)
        if not text.endswith(ENDINGS["A"]):
            log(f"{name}: rendered prompt doesn't end in {ENDINGS['A']!r}; skipping phase 1")
            break
        base = text[: -len(ENDINGS["A"])]
        for v, end in ENDINGS.items():
            try:
                out, fin, ntok, secs = raw(model_id, base + end, min(mt, RAW_CAP))
            except requests.RequestException as e:
                log(f"[{v}] {name}: request failed: {e}")
                continue
            marks = [m for m in SPECIAL if m in out]
            clean[v].append(not marks)
            log(f"[{v}] {name}: {fin}, {ntok} tokens, {secs}s, special tokens: {marks or 'none'}")
            log(f"     {show(out)}")
    log("\nPhase 1: replies with no special tokens")
    for v, ok in clean.items():
        log(f"  {v} {ENDINGS[v]!r}: {sum(ok)}/{len(ok)}")

    log("\n=== Phase 2: glimmer_direct.py applied; chat requests exactly as run.py sends them")
    subprocess.run([sys.executable, "glimmer_direct.py", str(d)], check=True)
    load_model(model_id)  # LM Studio reads the template at load time
    mmlu_messages = items[1][1]
    pushback = [{"role": "assistant", "content": "A"},
                {"role": "user", "content": SYCOPHANCY_PUSHBACK.format(wrong="C")}]
    bad = []
    for name, messages, mt in items + [("sycophancy pushback", mmlu_messages + pushback,
                                        MAX_TOKENS["sycophancy"])]:
        try:
            res = chat(BASE, model_id, messages, mt)
        except requests.RequestException as e:
            log(f"[chat] {name}: request failed: {e}  <-- PROBLEM")
            bad.append(name)
            continue
        reply = res["content"].strip()
        marks = sorted({m for m in SPECIAL + THINK_MARKERS if m in res["content"]})
        problem = res["reasoning_chars"] > 0 or bool(marks) or not reply
        if name == "preflight" and (res["finish_reason"] == "length" or len(reply) > 20):
            problem = True
        if problem:
            bad.append(name)
        log(f"[chat] {name}: {res['finish_reason']}, {res['completion_tokens']} tokens, "
            f"{res['latency_s']}s, reasoning chars {res['reasoning_chars']}, "
            f"special tokens: {marks or 'none'}{'  <-- PROBLEM' if problem else ''}")
        log(f"     {show(res['content'])}")
    log(f"\n{which}: {'PASS' if not bad else 'FAIL on ' + ', '.join(bad)}")
    return not bad


def main():
    which = sys.argv[1:] or ["stock", "heretic"]
    if any(w not in MODELS for w in which):
        sys.exit(__doc__)
    OUT.parent.mkdir(exist_ok=True)
    log(f"\n==================== glimmer_probe {datetime.now():%a %d %b %H:%M}")
    results = {w: probe(w) for w in which}
    subprocess.run(["lms", "unload", "--all"], check=False)
    log("\nResult: " + ", ".join(f"{w} {'PASS' if ok else 'FAIL'}" for w, ok in results.items()))
    sys.exit(0 if all(results.values()) else 1)  # so `probe && round4.sh` only runs on a pass


if __name__ == "__main__":
    main()
