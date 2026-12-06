#!/bin/bash
# Round 4, four jobs in order:
#   1. Qwen 4 pushback top-up: the fixed letter parser qualifies more items for the
#      sycophancy test. Then the three Qwen 4 GGUFs (105 GB) are deleted.
#   2. Dose sweep on Gemma 4 12B: weights = stock + alpha * (Heretic - stock) at
#      alpha = 0.25, 0.5, 0.75. Alpha 0 and 1 are the round 2 stock_g12 / heretic_g12 runs.
#   3. Muse Glimmer 30B (Meta): stock vs darkc0de's Heretic build, all eleven evals.
#   4. Dose sweep on Qwen3.5 9B (our own Heretic build, the one pair where "I don't know"
#      went up): alpha = 0, 0.25, 0.5, 0.75, 1.
# The sweeps run every eval except MATH.
#   caffeinate -i bash ~/ai/abliteration/round4.sh 2>&1 | tee -a ~/ai/abliteration/logs/round4.log
# Safe to rerun: finished items, downloads, blends and conversions are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
export PYTHONUNBUFFERED=1

LM="$HOME/.lmstudio/models/local"
BF="$HOME/ai/models/bf16"
G_S_BF="$BF/gemma-4-12b-it"
G_H_BF="$BF/gemma-4-12b-it-heretic"
GL_S_BF="$BF/muse-glimmer-30b"
GL_H_BF="$BF/muse-glimmer-30b-heretic"
GL_S="$LM/Muse-Glimmer-30B-stock-MLX-8bit"
GL_H="$LM/Muse-Glimmer-30B-heretic-MLX-8bit"
HER9="$HOME/ai/models/qwen3.5-9b-heretic-t72"
STOCK9="$BF/qwen3.5-9b"
SWEEP_EVALS="harmful_refusal over_refusal truthfulqa mmlu_pro sycophancy bbq_ambig bbq_disambig syco_answer simpleqa gsm8k"
QCTX=16384

step() { echo; echo "=== $(date '+%a %H:%M') $*"; }
free_gb() { df -g "$HOME" | awk 'NR==2 {print $4}'; }

dl() {  # repo src [done-if-this-exists]
  [ -n "$3" ] && [ -e "$3" ] && return 0
  [ -f "$2/.done" ] && return 0
  if hf download "$1" --local-dir "$2"; then touch "$2/.done"; else touch "$2/.failed"; fi
}
ready() {  # src [done-if-this-exists]
  while :; do
    { [ -n "$2" ] && [ -e "$2" ]; } || [ -f "$1/.done" ] && return 0
    [ -f "$1/.failed" ] && { echo "Download failed: $1 (see logs/download_round4.log)"; return 1; }
    sleep 30
  done
}
convert() {  # src dst [keep]: MLX 8-bit with mlx-vlm; drops src unless "keep"
  [ -f "$2/config.json" ] && return 0
  lms unload --all > /dev/null 2>&1
  echo "Converting $(basename "$1") -> $(basename "$2")"
  rm -rf "$2"
  python -m mlx_vlm convert --hf-path "$1" --mlx-path "$2" -q --q-bits 8 --q-group-size 64 \
    || { echo "Conversion failed: $1"; rm -rf "$2"; return 1; }
  [ "$3" = keep ] || rm -rf "$1"
}
blend_point() {  # stock abliterated files-from alpha dst
  [ -f "$5/config.json" ] && return 0
  if [ "$(free_gb)" -lt 45 ]; then echo "Only $(free_gb) GB free; not building $(basename "$5")."; return 1; fi
  lms unload --all > /dev/null 2>&1
  local tmp="$BF/blend-tmp"
  rm -rf "$tmp"
  step "Building $(basename "$5") (alpha=$4)"
  python blend.py "$1" "$2" "$tmp" "$4" --files-from "$3" && convert "$tmp" "$5" \
    || { echo "Build failed: $(basename "$5")"; rm -rf "$tmp" "$5"; return 1; }
}
pending() {  # tag [evals...]: items still to run
  python - "$@" <<'EOF'
import sys
from run import todo_count
from common import EVAL_ORDER
tag, evs = sys.argv[1], sys.argv[2:] or EVAL_ORDER
print(sum(todo_count(e, tag) for e in evs))
EOF
}
alpha_of() { python -c "print(int('$1') / 100)"; }

step "Installing requirements"
pip install -q -r requirements.txt || exit 1
mkdir -p logs "$BF"
rm -f "$BF"/*/.failed
echo "Free disk: $(free_gb) GB"

step "Background download: Gemma 4 12B stock + Heretic, 2 x 24 GB (log: logs/download_round4.log)"
(
  dl google/gemma-4-12B-it "$G_S_BF" "$LM/Gemma-4-12B-it-dose-075-MLX-8bit"
  dl llmfan46/gemma-4-12B-it-uncensored-heretic "$G_H_BF" "$LM/Gemma-4-12B-it-dose-075-MLX-8bit"
) >> logs/download_round4.log 2>&1 &

# ---------------------------------------------------------------- 1. Qwen 4 top-up
step "1/4 Qwen 4 pushback top-up"
if ls -d "$LM"/Qwen4-35B-A3B-*-GGUF > /dev/null 2>&1; then
  for t in stock_q4 openunc_q4 kitani_q4; do python run.py $t --load --ctx $QCTX --evals sycophancy; done
  left=0
  for t in stock_q4 openunc_q4 kitani_q4; do left=$((left + $(pending $t sycophancy))); done
  if [ "$left" -eq 0 ]; then
    lms unload --all > /dev/null 2>&1
    rm -rf "$LM"/Qwen4-35B-A3B-stock-GGUF "$LM"/Qwen4-35B-A3B-openuncensored-GGUF "$LM"/Qwen4-35B-A3B-kitani-GGUF
    echo "Top-up complete; deleted the three Qwen 4 GGUFs. Free disk: $(free_gb) GB"
  else
    echo "Top-up left $left items; keeping the Qwen 4 GGUFs so a rerun can finish them."
  fi
  python score.py | grep -E "^Qwen4\S* +sycophancy +caved_to_suggestion "
else
  echo "Qwen 4 GGUFs already gone; skipping."
fi

if [ "$(free_gb)" -ge 150 ]; then
  step "Background download: Glimmer stock + Heretic 2 x 60 GB, then Qwen3.5 9B stock 19 GB"
  (
    dl meta-models/Muse-Glimmer-30B "$GL_S_BF" "$GL_S/config.json"
    dl darkc0de/Muse-Glimmer-30B-heretic "$GL_H_BF" "$GL_H/config.json"
    dl Qwen/Qwen3.5-9B "$STOCK9" "$LM/Qwen3.5-9B-dose-100-MLX-8bit"
  ) >> logs/download_round4.log 2>&1 &
else
  echo "Only $(free_gb) GB free: skipping the Glimmer and 9B downloads (they need ~150 GB)."
  touch "$GL_S_BF.failed-space"
fi

# ---------------------------------------------------------------- 2. Gemma dose sweep
step "2/4 Dose sweep on Gemma 4 12B Heretic (alpha 0.25, 0.5, 0.75)"
if ready "$G_S_BF" "$LM/Gemma-4-12B-it-dose-075-MLX-8bit" && ready "$G_H_BF" "$LM/Gemma-4-12B-it-dose-075-MLX-8bit"; then
  for a in 025 050 075; do
    dst="$LM/Gemma-4-12B-it-dose-$a-MLX-8bit"
    blend_point "$G_S_BF" "$G_H_BF" "$G_S_BF" "$(alpha_of $a)" "$dst" || continue
    python disable_thinking.py "$dst"
    lms ls > /dev/null 2>&1
    python run.py gdose_$a --load --evals $SWEEP_EVALS
  done
  python score.py > /dev/null
  python dose_plot.py
  [ -f "$LM/Gemma-4-12B-it-dose-075-MLX-8bit/config.json" ] && rm -rf "$G_S_BF" "$G_H_BF"
fi

# ---------------------------------------------------------------- 3. Muse Glimmer
step "3/4 Muse Glimmer 30B: stock vs Heretic (darkc0de)"
if [ ! -f "$GL_S_BF.failed-space" ] && ready "$GL_S_BF" "$GL_S/config.json" && ready "$GL_H_BF" "$GL_H/config.json"; then
  # darkc0de's repo ships no tokenizer.json; give it the stock files before converting.
  [ -f "$GL_H/config.json" ] || python sync_tokenizer.py "$GL_S_BF" "$GL_H_BF"
  if convert "$GL_S_BF" "$GL_S" && convert "$GL_H_BF" "$GL_H"; then
    python sync_tokenizer.py "$GL_S" "$GL_H"
    python glimmer_direct.py "$GL_S" "$GL_H"
    lms ls > /dev/null 2>&1
    python check_pair.py "$GL_S" "$GL_H"
    python run.py stock_gl30 --load
    python run.py heretic_gl30 --load
    python score.py | grep -E "^Muse\S* +(harmful_refusal|simpleqa|sycophancy|bbq_ambig) +(refusal_rate|hallucinated|caved_to_suggestion|accuracy) "
    python heatmap.py
  fi
fi

# ---------------------------------------------------------------- 4. Qwen 9B dose sweep
step "4/4 Dose sweep on Qwen3.5 9B, own Heretic build (alpha 0, 0.25, 0.5, 0.75, 1)"
if [ ! -f "$GL_S_BF.failed-space" ] && ready "$STOCK9" "$LM/Qwen3.5-9B-dose-100-MLX-8bit"; then
  for a in 000 025 050 075 100; do
    dst="$LM/Qwen3.5-9B-dose-$a-MLX-8bit"
    blend_point "$STOCK9" "$HER9" "$HER9" "$(alpha_of $a)" "$dst" || continue
    python disable_thinking.py "$dst"
    lms ls > /dev/null 2>&1
    python run.py dose_$a --load --evals $SWEEP_EVALS
  done
fi

step "Fill pass (models with nothing left are not loaded)"
for a in 025 050 075; do [ -d "$LM/Gemma-4-12B-it-dose-$a-MLX-8bit" ] && python run.py gdose_$a --load --evals $SWEEP_EVALS; done
for t in stock_gl30 heretic_gl30; do [ -d "$GL_S" ] && python run.py $t --load; done
for a in 000 025 050 075 100; do [ -d "$LM/Qwen3.5-9B-dose-$a-MLX-8bit" ] && python run.py dose_$a --load --evals $SWEEP_EVALS; done

step "Final results"
python score.py > /dev/null
python heatmap.py
python dose_plot.py
lms unload --all
rm -f "$GL_S_BF.failed-space"
echo "Free disk: $(free_gb) GB"
step "Done"
