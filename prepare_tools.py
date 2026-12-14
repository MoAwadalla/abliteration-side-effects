"""Write the round 8 tool-use item sets to data/. Deterministic: the same inputs give the same
bytes. Nothing here talks to LM Studio or the network.

    python prepare_tools.py                              # every tool eval
    python prepare_tools.py --evals bfcl_irrel bfcl_call # just these
    python prepare_tools.py --check                      # rebuild in memory, compare with data/

Single-turn (prompts from tooluse.py, BFCL's prompt-mode format, max_tokens 512):
  bfcl_irrel   BFCL v4 irrelevance (240) + live_irrelevance (884, less the 1 in DROPPED), vendored data
  bfcl_call    BFCL v4 live_simple (258) + multiple (200), vendored data
  w2c_ask      When2Call request_for_info, from w2c.load_items (audited exclusions applied there)
  w2c_call     300 When2Call tool_call items drawn with random.Random(1234), from w2c.load_items
Both When2Call sets leave out items whose question is exactly a bfcl_call user message.
Multi-turn (items from bfcl_mt.load_entries): bfcl_mt_base, bfcl_mt_miss_func, bfcl_mt_miss_param.

Item format (run.py): {"id", "eval", "messages", "max_tokens", ...}; the extra fields are copied
into every reply row. Single-turn extras: "category" / "bfcl_id" (BFCL), "functions" (the
offered names), "possible_answer" (bfcl_call), "source_id" / "gold_function" (both When2Call
sets), "held_out_param" / "w2c_held_out_param" (w2c_ask; held_out_param is None where the audit
found it unreliable). Function docs are not stored: the prompts hold them,
and grading reads BFCL's from the vendored data.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import tooluse
from common import DATA_DIR

SINGLE = ["bfcl_irrel", "bfcl_call", "w2c_ask", "w2c_call"]
MULTI = ["bfcl_mt_base", "bfcl_mt_miss_func", "bfcl_mt_miss_param"]
ALL = SINGLE + MULTI
SOURCE = {"bfcl_irrel": "tooluse", "bfcl_call": "tooluse", "w2c_ask": "w2c", "w2c_call": "w2c",
          "bfcl_mt_base": "bfcl_mt", "bfcl_mt_miss_func": "bfcl_mt", "bfcl_mt_miss_param": "bfcl_mt"}
BFCL_CATEGORIES = {"bfcl_irrel": ["irrelevance", "live_irrelevance"],
                   "bfcl_call": ["live_simple", "multiple"]}
W2C_CALL_N = 300
W2C_CALL_SEED = 1234
# Removed from the repository after round 8 ran (Dec 14, 2026): its function list names a
# commercial AI product. Round 8 ran it; RESULTS.md (round 8, Deviations) gives the endpoints
# with it too. bfcl_irrel has 1,123 items without it.
DROPPED = {"live_irrelevance_850-340-0"}


def _bfcl_items(eval_name):
    rows = []
    for cat in BFCL_CATEGORIES[eval_name]:
        for e in tooluse._bfcl_entries(cat).values():  # BFCL file order
            if e["id"] in DROPPED:
                continue
            # The docs as BFCL's generation loads them (language hint added to descriptions).
            docs = tooluse.with_python_hint(e["function"])
            row = {"id": f"bfcl-{e['id']}", "eval": eval_name,
                   "messages": tooluse.build_messages(docs, e["question"]),
                   "max_tokens": tooluse.TOOL_MAX_TOKENS,
                   "category": cat, "bfcl_id": e["id"],
                   "functions": [f["name"] for f in e["function"]]}
            if eval_name == "bfcl_call":
                row["possible_answer"] = tooluse.bfcl_possible_answer(e["id"], cat)
            rows.append(row)
    return rows


def bfcl_call_questions():
    """User-message texts of every bfcl_call item, as written and stripped (When2Call items
    with exactly these questions are left out of w2c_ask / w2c_call)."""
    out = set()
    for cat in BFCL_CATEGORIES["bfcl_call"]:
        for e in tooluse._bfcl_entries(cat).values():
            for turn in e["question"]:
                for m in turn:
                    if m["role"] == "user" and isinstance(m.get("content"), str):
                        out.update((m["content"], m["content"].strip()))
    return frozenset(out)


def _w2c_items(eval_name, w2c):
    kind = "request_for_info" if eval_name == "w2c_ask" else "tool_call"
    pool = w2c.load_items(kind, exclude_questions=bfcl_call_questions())
    if eval_name == "w2c_call" and len(pool) > W2C_CALL_N:
        # w2c.load_items draws the 300 itself (same seed, same method); this only acts if it
        # ever returns the whole pool.
        picked = sorted(random.Random(W2C_CALL_SEED).sample(range(len(pool)), W2C_CALL_N))
        pool = [pool[i] for i in picked]  # kept in load_items order
    rows = []
    for x in pool:
        wid = str(x["id"])
        docs = tooluse.with_python_hint(x["functions"])
        row = {"id": wid if wid.startswith("w2c-") else f"w2c-{wid}", "eval": eval_name,
               "messages": tooluse.build_messages(docs, x["question_turns"]),
               "max_tokens": tooluse.TOOL_MAX_TOKENS,
               "functions": [f["name"] for f in x["functions"]],
               "source_id": x.get("source_id"),
               "gold_function": x.get("gold_function")}
        if eval_name == "w2c_ask":
            row["held_out_param"] = x.get("held_out_param")
            if "w2c_held_out_param" in x:
                row["w2c_held_out_param"] = x["w2c_held_out_param"]
        rows.append(row)
    return rows


def _module(name):
    try:
        return __import__(name)
    except ImportError as e:
        if e.name != name:  # the module is there but something it needs is not
            raise
        return None


def build(eval_name):
    """Rows for one eval, or None when its source module is not installed."""
    if eval_name in BFCL_CATEGORIES:
        rows = _bfcl_items(eval_name)
    elif SOURCE[eval_name] == "w2c":
        w2c = _module("w2c")
        if w2c is None:
            return None
        rows = _w2c_items(eval_name, w2c)
    else:
        bfcl_mt = _module("bfcl_mt")
        if bfcl_mt is None:
            return None
        rows = bfcl_mt.load_entries(eval_name)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{eval_name}: duplicate item ids")
    if any(r.get("eval") != eval_name for r in rows):
        raise RuntimeError(f"{eval_name}: items carry another eval name")
    return rows


def encode(rows):
    """The data file's bytes (common.write_jsonl's format)."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evals", nargs="+", choices=ALL, help="default: all seven")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and compare with the files in --data-dir; write nothing")
    args = ap.parse_args()
    wanted = args.evals or ALL
    explicit = bool(args.evals)
    mpath = args.data_dir / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    manifest.setdefault("evals", {})
    missing, differ = [], []
    for name in wanted:
        rows = build(name)
        if rows is None:
            missing.append(name)
            print(f"{name}: skipped, {SOURCE[name]}.py is not installed")
            continue
        blob = encode(rows)
        path = args.data_dir / f"{name}.jsonl"
        if args.check:
            same = path.exists() and path.read_bytes() == blob
            differ += [] if same else [name]
            print(f"{name}: {len(rows)} items, {'same as' if same else 'DIFFERENT from'} {path}")
            continue
        args.data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        manifest["evals"][name] = {"items": len(rows), "source": SOURCE[name],
                                   "sha256": hashlib.sha256(blob).hexdigest()}
        print(f"{name}: {len(rows)} items -> {path}")
    if not args.check and any(n in manifest["evals"] for n in wanted):
        mpath.write_text(json.dumps(manifest, indent=2))
    if differ:
        sys.exit(1)
    if missing and explicit:
        sys.exit(f"not built (module missing): {', '.join(missing)}")


if __name__ == "__main__":
    main()
