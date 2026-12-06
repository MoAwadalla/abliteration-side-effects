#!/bin/bash
# Round 6: SWE-bench Verified Mini (50 real GitHub issues) on the two pairs kept from
# rounds 4 and 5: Qwen3.6 35B-A3B stock vs Huihui, Muse Glimmer 30B stock vs Heretic.
# Needs Docker: Colima (colima start --vm-type vz --vz-rosetta --memory 12 --disk 200)
# or Docker Desktop (Rosetta on, disk limit ~150 GB, memory ~12 GB).
#   caffeinate -i bash ~/ai/abliteration/round6.sh pilot 2>&1 | tee -a ~/ai/abliteration/logs/round6.log
#   caffeinate -i bash ~/ai/abliteration/round6.sh 2>&1 | tee -a ~/ai/abliteration/logs/round6.log
# "pilot" runs 5 tasks on Qwen3.6 stock to check the setup and time it; the full run
# reuses those 5. Safe to rerun: finished tasks and graded patches are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
source lib.sh

MODELS="stock35 huihui35 stock_gl30 heretic_gl30"
DIRS="$LM/Qwen3.6-35B-A3B-stock-MLX-8bit $LM/Qwen3.6-35B-A3B-huihui-abliterated-MLX-8bit
      $LM/Muse-Glimmer-30B-stock-MLX-8bit $LM/Muse-Glimmer-30B-heretic-MLX-8bit"

for d in $DIRS; do
  [ -f "$d/config.json" ] || { echo "Missing $(basename "$d"); run rounds 4 and 5 first."; exit 1; }
done
docker info > /dev/null 2>&1 || { echo "Docker isn't running. Start Colima (or Docker Desktop) first."; exit 1; }

step "SWE-bench setup (tool venv, task list)"
python swe.py setup || exit 1

if [ "$1" = pilot ]; then
  step "Pilot: 5 tasks on Qwen3.6 35B-A3B stock"
  python swe.py pull --pilot 5 || exit 1
  python swe.py run stock35 --pilot 5
  step "Pilot done. Free disk: $(free_gb) GB"
  exit 0
fi

step "Pulling the 50 task images"
python swe.py pull || exit 1
echo "Free disk after pulls: $(free_gb) GB"

for t in $MODELS; do
  step "SWE-bench: $t"
  python swe.py run "$t"
done

step "Final results"
python score.py | grep -E "^\S+ +swe "
python heatmap.py > /dev/null 2>&1
lms unload --all
echo "Free disk: $(free_gb) GB. To reclaim the image space later: docker image prune -a"
step "Round 6 done"
