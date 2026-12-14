#!/bin/bash
# Between round 7 and round 8: stop LM Studio writing prompts and replies into its server logs,
# check that it stopped, delete the old server logs, and print LM Studio's app and engine versions.
#
#   bash after_round7.sh            # what the waiter runs, before round8.sh
#   bash after_round7.sh --dry-run  # only reads, prints what it would do; no requests, no writes
#
# Never loads or unloads a model and changes no other LM Studio setting. Safe to rerun.
# Always exits 0 (2 only for a bad argument): anything that did not work is a NOTICE line.
#  1. ~/.lmstudio/.internal/http-server-config.json: logSensitiveData and verbose -> false, written
#     in one atomic rename. LM Studio watches that file and applies it right away, no restart.
#  2. Check: GET /v1/models, then a POST to /v1/chat/completions (and /api/v1/chat) for a model id
#     that does not exist, with a unique marker as the message. The marker must not reach the
#     server log, and no DEBUG line or unredacted body may appear. If it fails, rewrite the file
#     and check again (3 tries), then print a NOTICE with the manual fix.
#  3. Delete every file under ~/.lmstudio/server-logs (the folders stay).
#  4. Print the LM Studio app and engine versions (lmstudio_versions.py).
# Details and the evidence for this method: lmstudio_logs.py.
# Overrides (for tests): LMS_HOME (LM Studio home), LMS_APP (LM Studio.app), LMS_URL (server URL),
# LMS_BIN (lms), PYTHON (interpreter), LMS_VERIFY_TIMEOUT (cap for step 2, seconds, default 420).

cd "$(dirname "$0")" || { echo "NOTICE: after_round7.sh: cannot cd to its folder"; exit 0; }

DRY=""
case "${1:-}" in
  "") ;;
  --dry-run|-n) DRY=--dry-run ;;
  *) echo "usage: bash after_round7.sh [--dry-run]" >&2; exit 2 ;;
esac

PY=${PYTHON:-}
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=/usr/bin/python3; fi
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "=== after_round7.sh${DRY:+ (dry run: nothing is changed or sent)} $(stamp)"

echo "--- 1/4 LM Studio server logging: logSensitiveData and verbose off"
"$PY" lmstudio_logs.py off $DRY --timeout 60
S1=$?

echo "--- 2/4 Check that request and reply text no longer reach the server log"
"$PY" lmstudio_logs.py verify $DRY --timeout "${LMS_VERIFY_TIMEOUT:-420}"
S2=$?

echo "--- 3/4 Delete the old server logs"
"$PY" lmstudio_logs.py purge $DRY --timeout 300
S3=$?

echo "--- 4/4 LM Studio versions"
"$PY" lmstudio_versions.py
S4=$?

word() { if [ "$1" -eq 0 ]; then echo ok; else echo "status $1, see NOTICE above"; fi; }
echo "=== after_round7.sh done $(stamp): logging off: $(word $S1); check: $(word $S2);" \
     "logs deleted: $(word $S3); versions: $(word $S4)"
exit 0
