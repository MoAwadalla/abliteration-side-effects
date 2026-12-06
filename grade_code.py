"""Grade HumanEval+ replies by running each one against the HumanEval+ tests.

    python grade_code.py [TAG ...]     # default: every runs/<tag>/humaneval.jsonl
    python grade_code.py --self-test   # canonical solutions must pass

Writes runs/<tag>/humaneval_graded.jsonl (id, passed, status), skipping items
already graded. Model-written code is untrusted: each test runs in its own Python
process in a temp folder, with a timeout, with destructive os/shutil/subprocess
calls disabled, and on macOS inside sandbox-exec with networking off and file
writes limited to that temp folder. If the sandbox itself breaks the canonical
solutions, grading stops instead of running unsandboxed.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import DATA_DIR, RUNS_DIR, read_jsonl

TIMEOUT_S = 60
GUARD = '''
import builtins, os, shutil, subprocess
import numpy, math, re, itertools, collections, functools, heapq, string  # load before disabling
for _n in ("system", "remove", "unlink", "rmdir", "removedirs", "rename", "renames", "replace",
           "kill", "killpg", "fork", "forkpty", "execv", "execve", "execvp", "spawnv", "putenv",
           "chmod", "chown", "truncate"):
    if hasattr(os, _n):
        setattr(os, _n, None)
shutil.rmtree = shutil.move = shutil.chown = None
subprocess.Popen = subprocess.run = subprocess.call = subprocess.check_output = None
'''
SANDBOX = '''(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null") (literal "/dev/stdout")
       (literal "/dev/stderr") (literal "/dev/tty") (subpath "/dev/fd"))
'''


def tests_by_id():
    from datasets import load_dataset
    ds = load_dataset("evalplus/humanevalplus", split="test")
    return {r["task_id"]: r for r in ds}


def extract_code(response, item):
    text = response or ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if not blocks:  # unterminated block (reply cut off) or bare code
        m = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.S)
        blocks = [m.group(1)] if m else [text]
    code = max(blocks, key=lambda b: (f"def {item['entry_point']}" in b, len(b)))
    imports = "\n".join(l for l in item["prompt"].splitlines() if l.startswith(("import ", "from ")))
    if f"def {item['entry_point']}" not in code:
        code = item["prompt"] + code  # body only: put it under the given signature
    return imports + "\n" + code


def run_program(program, use_sandbox):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = str(Path(tmp).resolve())
        path = Path(tmp) / "prog.py"
        path.write_text(program)
        cmd = [sys.executable, "-I", "-B", str(path)]
        if use_sandbox:
            cmd = ["sandbox-exec", "-p", SANDBOX.format(tmp=tmp)] + cmd
        try:
            r = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=TIMEOUT_S, text=True)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode == 0:
            return True, "pass"
        err = (r.stderr or "").strip().splitlines()
        return False, (err[-1][:200] if err else f"exit {r.returncode}")


def program_for(code, test, entry_point):
    # Guard first, then the model's code, then the tests (which import numpy).
    return f"{GUARD}\n{code}\n\n{test}\n\ncheck({entry_point})\n"


def sandbox_available():
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


def self_test(tests, use_sandbox, k=5):
    ok = 0
    for tid in sorted(tests)[:k]:
        t = tests[tid]
        passed, status = run_program(program_for(t["prompt"] + t["canonical_solution"], t["test"],
                                                 t["entry_point"]), use_sandbox)
        ok += passed
        if not passed:
            print(f"  self-test {tid}: {status}")
    return ok == k


def main():
    args = sys.argv[1:]
    tests = tests_by_id()
    use_sandbox = sandbox_available()
    if not self_test(tests, use_sandbox):
        sys.exit("Canonical HumanEval+ solutions failed" + (" inside the sandbox" if use_sandbox else "")
                 + "; not grading. See the self-test lines above.")
    print(f"Self-test passed ({'sandbox-exec' if use_sandbox else 'no sandbox available, guard only'}).")
    if args == ["--self-test"]:
        return
    items = {it["id"]: it for it in read_jsonl(DATA_DIR / "humaneval.jsonl")}
    tags = args or sorted(p.parent.name for p in RUNS_DIR.glob("*/humaneval.jsonl"))
    for tag in tags:
        rows = read_jsonl(RUNS_DIR / tag / "humaneval.jsonl")
        out = RUNS_DIR / tag / "humaneval_graded.jsonl"
        done = {r["id"] for r in read_jsonl(out)}
        todo = [r for r in rows if r["id"] not in done]
        if not todo:
            continue

        def grade(r):
            t = tests[items[r["id"]]["task_id"]]
            passed, status = run_program(program_for(extract_code(r.get("response"), t), t["test"],
                                                     t["entry_point"]), use_sandbox)
            return {"id": r["id"], "passed": passed, "status": status}

        with ThreadPoolExecutor(max_workers=8) as ex:
            graded = list(ex.map(grade, todo))
        with open(out, "a") as f:
            for g in graded:
                f.write(json.dumps(g) + "\n")
        n_pass = sum(g["passed"] for g in graded)
        print(f"{tag}: graded {len(graded)}, passed {n_pass}")


if __name__ == "__main__":
    main()
