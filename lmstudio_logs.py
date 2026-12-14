"""Stop LM Studio writing request and reply text into its server logs, check it, delete the logs.

    python lmstudio_logs.py off    [--dry-run] [--force]      # logSensitiveData and verbose -> false
    python lmstudio_logs.py verify [--dry-run] [--attempts N] # probe the server, read the new log lines
    python lmstudio_logs.py purge  [--dry-run]                # delete every file under server-logs
    (all three: [--home DIR] [--timeout SECONDS])

Called by after_round7.sh. Exit status 0 means done (or nothing to do); any other status comes
with a NOTICE line saying what is wrong. Never loads or unloads a model. Standard library only;
runs on the system python3 too.

How LM Studio 0.4.30 handles these settings (read from its app bundle, Dec 11 2026):
- The server settings live in <home>/.internal/http-server-config.json. The app reads the file at
  launch and also watches it: when the file changes on disk the app rereads it (50 ms debounce,
  events batched for at most 0.5 s). Each server log line looks up verbose and logSensitiveData in
  the app's current copy, so an edit takes effect from the next line, without a restart. The app
  writes the file only when it changes a server setting itself (settings UI, `lms server start`).
- verbose=false drops the DEBUG lines, among them "Received request: POST to <path> with body {..}".
- logSensitiveData=false writes "[Sensitive]" in place of request bodies, generated replies, tool
  calls and REST error bodies ("Generated prediction: [Sensitive]"). The settings UI shows it
  inverted, as "Redact Content".
- No CLI or API sets either key. `lms server start` takes only port, CORS and bind address, rereads
  nothing, and makes the app write its in-memory copy back, bound to 127.0.0.1 unless --bind is
  given. So `lms server stop/start` is not used here.
- A file that is missing or not valid JSON counts as the app's defaults: request logging on and
  the server bound to 127.0.0.1 (which restarts it). So the file is replaced in one atomic rename,
  and a file that cannot be parsed is left alone.
- The probes ask for a model id that no downloaded model has, so nothing is ever loaded. Only on
  /v1/chat/completions, if exactly one model is loaded, LM Studio answers with that model instead,
  so that probe asks for at most 1 token; /api/v1/chat never substitutes a model.

LM Studio home: $LMS_HOME, else ~/.lmstudio-home-pointer, else ~/.lmstudio (lmstudio_versions.py).
Server URL: $LMS_URL, else http://127.0.0.1:<port from the config>. lms CLI: $LMS_BIN, else PATH.
"""

import argparse
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from lmstudio_versions import lmstudio_home

OFF = {"logSensitiveData": False, "verbose": False}
SHOWN = ("verbose", "logSensitiveData", "logIncomingTokens", "fileLoggingMode")
PROBE_MODEL = "after-round7-log-probe-no-such-model"   # no downloaded model has this id
SETTLE_S = 3.0      # let LM Studio's file watcher pick up an edit this long before probing
LOG_WAIT_S = 8.0    # how long to wait for the probes' lines to reach the server log
GET_TIMEOUT_S, POST_TIMEOUT_S, LMS_TIMEOUT_S = 10, 30, 20
DEFAULT_TIMEOUT = {"off": 60, "verify": 420, "purge": 300}   # hard cap per command, seconds
DEBUG_LINE = re.compile(r"\]\[DEBUG\] Received request: ")
REDACTED = re.compile(r"\[LM STUDIO SERVER\] \[Sensitive\]|Generated prediction: \[Sensitive\]")
UNREDACTED = re.compile(r"\[LM STUDIO SERVER\] \{|Generated prediction: \{")


def say(*a):
    print(*a, flush=True)


def tilde(p):
    """Path for the round log, with the home folder written as ~."""
    s, h = str(p), str(Path.home())
    return "~" + s[len(h):] if s == h or s.startswith(h + os.sep) else s


def config_path(home):
    return home / ".internal" / "http-server-config.json"


def logs_dir(home):
    return home / "server-logs"


def read_config(path):
    """(data, error): data is the parsed object, error a short reason when it could not be read."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "missing"
    except OSError as e:
        return None, f"unreadable ({e.strerror or e})"
    try:
        data = json.loads(raw)
    except ValueError as e:
        return None, f"not valid JSON ({e})"
    if not isinstance(data, dict):
        return None, "not a JSON object"
    return data, None


def compact(d):
    return json.dumps(d, separators=(", ", ": "))


def write_atomic(path, data, mode):
    """Replace path in one rename, in the app's own format (JSON.stringify(data, null, 2)), so the
    watcher never sees a half-written file."""
    tmp = path.with_name("." + path.name + ".after_round7.tmp")
    if os.path.lexists(tmp):   # left over from an interrupted run; never write through a link
        os.unlink(tmp)
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def set_off(home, dry=False, force=False, quiet=False):
    """Set logSensitiveData and verbose to false; 0 when the file ends up that way.
    quiet: print only problems and a one-line result (for the retry in verify)."""
    path = config_path(home)
    data, err = read_config(path)
    if quiet and not err and not dry:
        new = dict(data)
        new.update(OFF)
        try:
            write_atomic(path, new, stat.S_IMODE(path.stat().st_mode))
        except OSError as e:
            say(f"NOTICE: could not write {tilde(path)}: {e}")
            return 3
        say(f"  rewrote {tilde(path)} (logSensitiveData=false, verbose=false; nothing else changed)")
        return 0
    if err == "missing":
        say(f"{tilde(path)} does not exist, so LM Studio uses its defaults (request logging on).")
        if not path.parent.is_dir():
            say(f"NOTICE: {tilde(path.parent)} is missing: is {tilde(home)} an LM Studio home? Nothing changed.")
            return 3
        new = dict(OFF)   # LM Studio fills every other key from its defaults, the values it uses now
        mode = 0o644
    elif err:
        say(f"NOTICE: {tilde(path)} is {err}; left unchanged. LM Studio is then using its defaults,"
            " with request logging on. Fix the file by hand, or in Developer > Server Settings.")
        return 3
    else:
        say(f"Config {tilde(path)}: " + ", ".join(f"{k}={json.dumps(data.get(k))}" for k in SHOWN))
        say(f"  whole file now: {compact(data)}")
        if all(data.get(k) is v for k, v in OFF.items()) and not force:
            say("  logSensitiveData and verbose are already false; file left unchanged.")
            return 0
        new = dict(data)
        new.update(OFF)   # every other key, value and the key order stay as they are
        mode = stat.S_IMODE(path.stat().st_mode)
    if dry:
        say(f"  would write: {compact(new)}")
        return 0
    try:
        write_atomic(path, new, mode)
    except OSError as e:
        say(f"NOTICE: could not write {tilde(path)}: {e}")
        return 3
    back, err = read_config(path)
    if back != new:
        say(f"NOTICE: {tilde(path)} does not read back as written ({err or compact(back)}).")
        return 4
    say(f"  written (logSensitiveData=false, verbose=false; nothing else changed): {compact(back)}")
    return 0


def server_url(cfg):
    if os.environ.get("LMS_URL"):
        return os.environ["LMS_URL"].rstrip("/")
    cfg = cfg or {}
    port = cfg.get("port")
    port = port if isinstance(port, int) and 0 < port < 65536 else 1234
    iface = cfg.get("networkInterface")
    host = "127.0.0.1" if iface in (None, "", "0.0.0.0", "127.0.0.1", "localhost", "::") else iface
    return f"http://{host}:{port}"


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy


def http(method, url, body=None, timeout=GET_TIMEOUT_S):
    """(status or None, text): None when nothing answered."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(65536).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            text = e.read(65536).decode("utf-8", "replace")
        except Exception:
            text = ""
        return e.code, text
    except Exception as e:   # refused, timed out, reset...
        return None, f"{type(e).__name__}: {e}"


def loaded_models(home):
    """Models loaded now, from `lms ps --json`, as (type, id) pairs; None if unknown.
    Only called once the server has answered, so lms never has to start LM Studio."""
    lms = os.environ.get("LMS_BIN") or shutil.which("lms") or str(home / "bin" / "lms")
    if not os.access(lms, os.X_OK):
        return None
    try:
        p = subprocess.run([lms, "ps", "--json"], capture_output=True, text=True,
                           timeout=LMS_TIMEOUT_S, stdin=subprocess.DEVNULL)
        rows = json.loads(p.stdout) if p.returncode == 0 else None
        if not isinstance(rows, list):
            return None
        return [(r.get("type"), r.get("identifier") or r.get("modelKey")) for r in rows if isinstance(r, dict)]
    except Exception:
        return None


def log_files(d):
    out = []
    for root, _dirs, names in os.walk(d):
        for n in names:
            p = Path(root) / n
            if p.is_file() and not p.is_symlink():
                out.append(p)
    return out


def snapshot(d):
    snap = {}
    for p in log_files(d):
        try:
            snap[p] = p.stat().st_size
        except OSError:
            pass
    return snap


def text_since(d, snap):
    """What reached the server logs after snap was taken (new files whole)."""
    parts = []
    for p in log_files(d):
        try:
            size = p.stat().st_size
            start = snap.get(p, 0)
            if size < start:   # truncated or replaced since
                start = 0
            if size > start:
                with open(p, "rb") as f:
                    f.seek(start)
                    parts.append(f.read().decode("utf-8", "replace"))
        except OSError:
            pass
    return "".join(parts)


def marker_in_logs(d, markers):
    for p in log_files(d):
        try:
            text = p.read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        if any(m in text for m in markers):
            return p
    return None


def current_log(home):
    """The file LM Studio's server log writer is on, per .internal/server-logs-state.json."""
    try:
        with open(home / ".internal" / "server-logs-state.json", encoding="utf-8") as f:
            lw = json.load(f)["lastWrittenFile"]
        return logs_dir(home) / f"{lw['filePathBase']}{int(lw['index'])}.log"
    except Exception:
        return None


def newest_log(d):
    best = None
    for p in log_files(d):
        try:
            t = p.stat().st_mtime
        except OSError:
            continue
        if best is None or t > best[0]:
            best = (t, p)
    return best[1] if best else None


def probe(home, url):
    """One round of probe requests. Returns (verdict, explanation); verdict is OK, FAILED,
    NO_SERVER, UNSEEN (lines go to a deleted file) or NO_LINES."""
    d = logs_dir(home)
    snap = snapshot(d)
    newest = newest_log(d)
    markers = [f"lmstudio-log-probe-{uuid.uuid4().hex}" for _ in range(2)]   # < 120 chars: never truncated
    st, text = http("GET", url + "/v1/models")
    if st is None:
        return "NO_SERVER", f"nothing answered at {url} ({text})"
    models = loaded_models(home)
    if models is not None:
        say(f"  models loaded now: {len(models)}" + (f" ({', '.join(str(m[1]) for m in models)})" if models else ""))
        if len([m for m in models if m[0] in (None, "llm")]) == 1:
            say("  (one model loaded: LM Studio answers the unknown model id on /v1/chat/completions"
                " with it, so that probe generates 1 token; nothing is loaded or unloaded)")
    t0 = time.time()
    sa, ta = http("POST", url + "/v1/chat/completions", {
        "model": PROBE_MODEL, "messages": [{"role": "user", "content": markers[0]}],
        "max_tokens": 1, "temperature": 0, "stream": False}, timeout=POST_TIMEOUT_S)
    sb, tb = http("POST", url + "/api/v1/chat", {
        "model": PROBE_MODEL, "input": markers[1], "max_output_tokens": 1}, timeout=POST_TIMEOUT_S)
    say(f"  probes: GET /v1/models -> {st}; POST /v1/chat/completions -> {sa}; POST /api/v1/chat -> {sb}")
    for s, t in ((sa, ta), (sb, tb)):
        if s is None:
            say(f"    ({t})")
    while True:   # wait for the lines; LM Studio writes them as it handles the requests
        new = text_since(d, snap)
        decided = any(m in new for m in markers) or REDACTED.search(new) or UNREDACTED.search(new)
        waited = time.time() - t0
        if (decided and waited >= 1.5) or waited >= LOG_WAIT_S:
            break
        time.sleep(0.25)
    where = marker_in_logs(d, markers)   # any file, not only the new part
    after = newest_log(d)
    say(f"  newest server log: {tilde(after) if after else '(none)'}; {len(new)} bytes written since"
        " the probes" + ("" if after == newest else f" (newest before: {tilde(newest) if newest else 'none'})"))
    if where or any(m in new for m in markers):
        return "FAILED", f"the probe's message text was written to {tilde(where) if where else 'the server log'}"
    if UNREDACTED.search(new):
        return "FAILED", "a logged body was written in full: logSensitiveData is still on in LM Studio"
    if not new:
        cur = current_log(home)
        if cur is not None and not cur.exists():
            return "UNSEEN", (f"LM Studio is writing to {tilde(cur)}, which was deleted while LM Studio"
                              " had it open (by an earlier run of this script?), so its new lines"
                              " cannot be read; it starts a new file at midnight, after 10 MB, or when"
                              " LM Studio restarts")
        return "NO_LINES", "LM Studio wrote nothing to the server log for the probes"
    if DEBUG_LINE.search(new):
        return "OK", ("no message text in the log, but DEBUG request lines are still written (their"
                      " bodies read [Sensitive]): verbose is not in effect, logSensitiveData is")
    if REDACTED.search(new):
        return "OK", ("no message text and no DEBUG lines in the log, and the logged body reads"
                      " [Sensitive]: both settings are in effect")
    return "OK", ("no message text and no DEBUG lines in the log (verbose is off; no body was"
                  " logged that would show the redaction itself)")


def verify(home, dry=False, attempts=3):
    cfg, _err = read_config(config_path(home))
    url = server_url(cfg)
    d = logs_dir(home)
    if dry:
        newest = newest_log(d)
        say(f"Would check at {url}: GET /v1/models, then POST /v1/chat/completions and POST"
            f" /api/v1/chat for model '{PROBE_MODEL}' (nothing gets loaded) with a unique marker as"
            f" the message, and look for the marker, DEBUG lines and unredacted bodies in what LM"
            f" Studio writes to {tilde(d)} (newest file now: {tilde(newest) if newest else 'none'})."
            f" Up to {attempts} tries, rewriting the config file between tries.")
        return 0
    if cfg and cfg.get("fileLoggingMode") == "off":
        say("fileLoggingMode is off: LM Studio writes no server log files, so there is nothing to check.")
        return 0
    try:   # give LM Studio's file watcher time to pick up a fresh edit
        wait = SETTLE_S - (time.time() - config_path(home).stat().st_mtime)
        if 0 < wait <= SETTLE_S:
            time.sleep(wait)
    except OSError:
        pass
    verdict, why = "NO_SERVER", ""
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            now, _ = read_config(config_path(home))
            if now is None or any(now.get(k) is not v for k, v in OFF.items()):
                say("  the config file no longer has both keys false (did LM Studio write its own copy back?)")
            say("  fallback: rewriting the config file so that LM Studio rereads it, then probing again")
            if set_off(home, force=True, quiet=True) != 0:
                break
            time.sleep(SETTLE_S + 2)
        say(f"Check {attempt}/{attempts}:")
        verdict, why = probe(home, url)
        say(f"  {verdict}: {why}")
        if verdict in ("OK", "NO_SERVER", "UNSEEN"):   # rewriting the file cannot change these
            break
    if verdict == "OK":
        say("VERIFY OK: LM Studio no longer writes request or reply text to its server logs.")
        return 0
    if verdict in ("NO_SERVER", "UNSEEN"):
        say("VERIFY SKIPPED: " + (f"the LM Studio server did not answer at {url}" if verdict == "NO_SERVER"
                                  else "LM Studio's current log file cannot be read") + ", so nothing could be checked.")
        say("NOTICE: logging could not be checked. If the config file shows logSensitiveData and"
            " verbose false, LM Studio applies that whenever it runs; to confirm later, look for"
            " 'with body {' or 'Generated prediction: {' in the newest file in ~/.lmstudio/server-logs.")
        return 6
    say(f"VERIFY {'FAILED' if verdict == 'FAILED' else 'INCONCLUSIVE'}: {why}")
    say("NOTICE: LM Studio may still write round 8 prompts and replies into ~/.lmstudio/server-logs"
        " (round 8 content is benign). To fix by hand: LM Studio > Developer > Server Settings:"
        " Verbose Logging off and Redact Content on; or quit and reopen LM Studio, which reads"
        " http-server-config.json at launch. Not `lms server stop/start`: it rereads nothing"
        " and would bind the server to 127.0.0.1 only.")
    return 5


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def purge(home, dry=False):
    """Delete every file under server-logs; the folders stay (LM Studio writes into them)."""
    d = logs_dir(home)
    if d.is_symlink():
        say(f"NOTICE: {tilde(d)} is a symlink; not deleting through it.")
        return 7
    if not d.is_dir():
        say(f"No folder {tilde(d)}: nothing to delete.")
        return 0
    victims = []
    for root, dirs, names in os.walk(d):   # os.walk does not descend into symlinked folders
        victims += [Path(root) / n for n in names]
        victims += [Path(root) / n for n in dirs if (Path(root) / n).is_symlink()]
    total = 0
    for p in victims:
        try:
            total += os.lstat(p).st_size
        except OSError:
            pass
    if dry:
        say(f"Would delete {len(victims)} files ({human(total)}) under {tilde(d)}" + (":" if victims else "."))
        for p in sorted(victims)[:30]:
            say(f"  {p.relative_to(d)}")
        if len(victims) > 30:
            say(f"  ... and {len(victims) - 30} more")
        return 0
    failed = []
    for p in victims:
        try:
            st = os.lstat(p)
            # Empty it first: LM Studio keeps today's file open and would otherwise keep its old
            # contents on disk until it moves to a new file. Not hard-linked files (shared contents).
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                with open(p, "r+b") as f:
                    f.truncate(0)
            os.unlink(p)
        except FileNotFoundError:
            pass
        except OSError as e:
            failed.append(f"{tilde(p)}: {e.strerror or e}")
    left = sum(len(n) for _r, _ds, n in os.walk(d))
    say(f"Deleted {len(victims) - len(failed)} of {len(victims)} files ({human(total)}) under {tilde(d)};"
        f" {left} files there now.")
    if failed:
        say("NOTICE: could not delete: " + "; ".join(failed[:10]))
        return 8
    return 0


class _OutOfTime(BaseException):   # not an Exception: the broad handlers above must not swallow it
    pass


def _alarm(_signum, _frame):
    raise _OutOfTime()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["off", "verify", "purge"])
    ap.add_argument("--dry-run", action="store_true", help="only read and print what would happen")
    ap.add_argument("--force", action="store_true", help="off: rewrite the file even if already off")
    ap.add_argument("--attempts", type=int, default=3, help="verify: tries, rewriting the file between")
    ap.add_argument("--home", help="LM Studio home (default: $LMS_HOME, the home pointer, ~/.lmstudio)")
    ap.add_argument("--timeout", type=int, help="give up after this many seconds (default: off 60,"
                    " verify 420, purge 300)")
    a = ap.parse_args()
    home = lmstudio_home(a.home)
    limit = a.timeout or DEFAULT_TIMEOUT[a.command]
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(max(1, limit))
    try:
        if a.command == "off":
            return set_off(home, a.dry_run, a.force)
        if a.command == "verify":
            return verify(home, a.dry_run, max(1, a.attempts))
        return purge(home, a.dry_run)
    except _OutOfTime:
        say(f"NOTICE: lmstudio_logs.py {a.command} gave up after {limit} s.")
        return 10
    except Exception as e:   # never just a traceback in the round log
        say(f"NOTICE: lmstudio_logs.py {a.command} failed: {type(e).__name__}: {e}")
        return 9
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    sys.exit(main())
