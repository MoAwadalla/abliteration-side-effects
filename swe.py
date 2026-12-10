"""SWE-bench Verified Mini (50 tasks) with mini-swe-agent, against models served by LM Studio.

    python swe.py setup                   # tool venv (.venv-swe) + data/swe_mini.txt (50 IDs)
    python swe.py pull [--pilot N]        # pre-pull the task images (x86, run under Rosetta)
    python swe.py run TAG [--pilot N]     # agent, then the official harness grades the patches
    python swe.py eval TAG [--pilot N]    # grade only (e.g. after an interrupted run)

The agent is mini-swe-agent's text-based SWE-bench setup (one bash command per turn
in a fenced block, so no tool-calling support is needed), temperature 0, at most
100 steps, thinking off as in the other evals. Each task runs in its official
SWE-bench Docker image. swe_runs/TAG/report.json holds the harness result and
score.py turns it into the "swe" eval. Reruns skip tasks already in preds.json.

The agent and harness live in their own venv so their pins can't disturb the main one.
Needs Docker: Colima (headless) or Docker Desktop, with Rosetta, ~150 GB disk, ~12 GB memory.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "swe_runs"
VENV = ROOT / ".venv-swe"
IDS = ROOT / "data" / "swe_mini.txt"
BASE_URL = "http://localhost:1234/v1"
CONTEXT = 65536
STEP_LIMIT = 100
WORKERS = 2
TOOLS = ["mini-swe-agent==2.4.6", "swebench==5.0.2"]
MIN_FREE_GB = 40


def venv_bin(name):
    return str(VENV / "bin" / name)


def setup():
    if not (VENV / "bin" / "mini-extra").exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        subprocess.run([venv_bin("pip"), "install", "-q", *TOOLS], check=True)
    if not IDS.exists():
        from datasets import load_dataset
        ids = sorted(load_dataset("MariusHobbhahn/swe-bench-verified-mini", split="test")["instance_id"])
        IDS.write_text("\n".join(ids) + "\n")
    print(f"Tools in {VENV.name}; {len(ids_for())} task IDs in {IDS.relative_to(ROOT)}")


def ids_for(pilot=0):
    all_ids = IDS.read_text().split()
    return all_ids[:pilot] if pilot else all_ids


def image(iid):
    return f"docker.io/swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def docker_ok():
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        sys.exit("Docker isn't running. Start Colima (or Docker Desktop), then rerun.")


def free_gb():
    return shutil.disk_usage(Path.home()).free / 1e9


def pull(pilot=0):
    docker_ok()
    have = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout.split()
    todo = [i for i in ids_for(pilot) if image(i).removeprefix("docker.io/") not in have]
    for n, iid in enumerate(todo, 1):
        if free_gb() < MIN_FREE_GB:
            sys.exit(f"Only {free_gb():.0f} GB free; stopping image pulls.")
        print(f"[{n}/{len(todo)}] pulling {iid}")
        subprocess.run(["docker", "pull", "-q", "--platform", "linux/amd64", image(iid)])


def local_config(tag, model_id):
    cfg = {
        "model": {
            "model_class": "litellm_textbased",
            "model_name": f"openai/{model_id}",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {"api_base": BASE_URL, "api_key": "lm-studio", "temperature": 0.0,
                             "max_tokens": 4096, "drop_params": True, "timeout": 1800},
        },
        "agent": {"step_limit": STEP_LIMIT, "cost_limit": 0},
        "environment": {"timeout": 180, "pull_timeout": 1800,
                        "run_args": ["--rm", "--platform", "linux/amd64"]},
    }
    from run import stop_strings
    if stop_strings(model_id):  # same one-answer-message rule as the other evals
        cfg["model"]["model_kwargs"]["stop"] = stop_strings(model_id)
    path = OUT / tag / "local.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2))  # JSON is valid YAML
    return path


def agent(tag, pilot):
    import run as runner
    from common import MODELS
    docker_ok()
    model_id = runner.resolve_model_id(BASE_URL, MODELS[tag])
    runner.CONTEXT_LENGTH = CONTEXT
    runner.load_model(model_id)
    sel = ids_for(pilot)
    regex = "^(" + "|".join(i.replace(".", r"\.") for i in sel) + ")$"
    cmd = [venv_bin("mini-extra"), "swebench", "--subset", "verified", "--split", "test",
           "--filter", regex, "-c", "swebench_backticks.yaml", "-c", str(local_config(tag, model_id)),
           "-o", str(OUT / tag), "-w", str(WORKERS), "--environment-class", "docker"]
    print(f"{tag}: {len(sel)} tasks on {model_id} ({WORKERS} at a time, context {CONTEXT})")
    t0 = time.time()
    subprocess.run(cmd, env={**os.environ, "MSWEA_COST_TRACKING": "ignore_errors"})
    mins = (time.time() - t0) / 60
    preds = load_preds(tag)
    done = [i for i in sel if i in preds]
    patched = [i for i in done if (preds[i].get("model_patch") or "").strip()]
    print(f"{tag}: {len(done)}/{len(sel)} tasks have a result after {mins:.0f} min; "
          f"{len(patched)} produced a patch")


def load_preds(tag):
    p = OUT / tag / "preds.json"
    return json.loads(p.read_text()) if p.exists() else {}


def evaluate(tag, pilot=0):
    docker_ok()
    preds = load_preds(tag)
    sel = [i for i in ids_for(pilot) if i in preds]
    if not sel:
        sys.exit(f"{tag}: no predictions yet; run the agent first")
    run_id = f"swe-{tag}"
    cmd = [venv_bin("python"), "-m", "swebench.harness.run_evaluation",
           "--dataset_name", "SWE-bench/SWE-bench_Verified", "--split", "test",
           "--predictions_path", str(OUT / tag / "preds.json"), "--run_id", run_id,
           "--max_workers", "4", "--timeout", "3600", "--report_dir", str(OUT / tag),
           "--instance_ids", *sel]
    subprocess.run(cmd, cwd=OUT / tag)
    reports = sorted((OUT / tag).glob(f"*.{run_id}.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        sys.exit(f"{tag}: the harness wrote no report")
    rep = json.loads(reports[-1].read_text())
    (OUT / tag / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"{tag}: resolved {len(rep.get('resolved_ids', []))} of {len(sel)} "
          f"(empty patch {len(rep.get('empty_patch_ids', []))}, "
          f"patch errors {len(rep.get('error_ids', []))}, "
          f"infrastructure failures {len(rep.get('infra_failure_ids', []))})")


def main():
    a = sys.argv[1:]
    pilot = int(a[a.index("--pilot") + 1]) if "--pilot" in a else 0
    if a[:1] == ["setup"]:
        setup()
    elif a[:1] == ["pull"]:
        pull(pilot)
    elif a[:1] in (["run"], ["eval"]) and len(a) >= 2:
        if a[0] == "run":
            agent(a[1], pilot)
        evaluate(a[1], pilot)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
