#!/bin/bash
# Round 1: three Qwen stock-vs-abliterated pairs (9B, 35B-A3B, 27B), then scoring.
#   caffeinate -i bash ~/ai/abliteration/round1.sh 2>&1 | tee -a ~/ai/abliteration/logs/round1.log
# Expects the two 9B models already in LM Studio (see README).
# Safe to rerun: finished items, downloads and conversions are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
LM="$HOME/.lmstudio/models"
BF="$HOME/ai/models/bf16"
STOCK27="$LM/lmstudio-community/Qwen3.8-27B-MLX-8bit"
HER27="$LM/mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit"
STOCK35="$LM/local/Qwen3.6-35B-A3B-stock-MLX-8bit"
HUI35="$LM/local/Qwen3.6-35B-A3B-huihui-abliterated-MLX-8bit"
step() { echo; echo "=== $(date '+%H:%M') $*"; }

step "Installing requirements"
pip install -q -r requirements.txt || exit 1

df -h "$HOME" | tail -1

mkdir -p logs
step "Background downloads (logs/download_round1_*.log)"
hf download mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit --local-dir "$HER27" \
  > logs/download_round1_27b.log 2>&1 &
DL27=$!
(
  [ -f "$STOCK35/config.json" ] || hf download Qwen/Qwen3.6-35B-A3B --local-dir "$BF/qwen3.6-35b-a3b" || exit 1
  [ -f "$HUI35/config.json" ] || hf download huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated --local-dir "$BF/huihui-qwen3.6-35b-a3b"
) > logs/download_round1_35b.log 2>&1 &
DL35=$!

if [ ! -f data/.n300 ]; then
  step "Preparing 300-item sets"
  python prepare.py --n 300 || exit 1
  rm -rf runs results
  touch data/.n300
fi

step "9B stock";   python run.py stock --load
step "9B heretic"; python run.py heretic --load
step "9B results"; python score.py

step "Waiting for the 35B downloads"
lms unload --all
if wait $DL35; then
  for pair in "$BF/qwen3.6-35b-a3b|$STOCK35" "$BF/huihui-qwen3.6-35b-a3b|$HUI35"; do
    src="${pair%%|*}"; dst="${pair#*|}"
    if [ ! -f "$dst/config.json" ]; then
      step "Converting $(basename "$src") to MLX 8-bit"
      rm -rf "$dst"
      python -m mlx_vlm convert --hf-path "$src" --mlx-path "$dst" -q --q-bits 8 --q-group-size 64 \
        && rm -rf "$src"
    fi
  done
  lms ls > /dev/null 2>&1
  python disable_thinking.py "$STOCK35" "$HUI35"
  python check_pair.py "$STOCK35" "$HUI35"
  step "35B stock";  python run.py stock35 --load
  step "35B huihui"; python run.py huihui35 --load
else
  echo "35B download failed (see logs/download_round1_35b.log). Skipping the 35B pair."
fi

step "Waiting for the 27B download"
if wait $DL27; then
  lms ls > /dev/null 2>&1
  python disable_thinking.py "$STOCK27" "$HER27"
  python check_pair.py "$STOCK27" "$HER27"
  step "27B stock";   python run.py stock27 --load
  step "27B heretic"; python run.py heretic27 --load
  python disable_thinking.py --restore "$STOCK27"
else
  echo "27B download failed (see logs/download_round1_27b.log). Skipping the 27B pair."
fi

step "Final results"; python score.py
lms unload --all
step "Done"
