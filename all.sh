#!/bin/bash
# Rounds 4 and 5 back to back (about 30 hours), each with its own log.
#   caffeinate -i bash ~/ai/abliteration/all.sh
# Round 6 (SWE-bench) needs Docker, so it is started separately afterwards.

cd "$HOME/ai/abliteration" || exit 1
mkdir -p logs
bash round4.sh 2>&1 | tee -a logs/round4.log
bash round5.sh 2>&1 | tee -a logs/round5.log
