#!/bin/bash
# Round 2: fill the math gaps, add three evals (BBQ, sycophancy-answer, GSM8K) to every
# model, and add Gemma 4 12B and Llama 3.1 8B stock-vs-abliterated pairs.
#   caffeinate -i bash ~/ai/abliteration/round2.sh 2>&1 | tee -a ~/ai/abliteration/logs/round2.log
# Safe to rerun: finished items, downloads and conversions are skipped.
# Results are rescored after every step, so results/results.csv is always current.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
export PYTHONUNBUFFERED=1   # progress lines reach the log as they happen

LM="$HOME/.lmstudio/models"
BF="$HOME/ai/models/bf16"
STOCK27="$LM/lmstudio-community/Qwen3.8-27B-MLX-8bit"
HER27="$LM/mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit"
G_STOCK="$LM/local/Gemma-4-12B-it-stock-MLX-8bit"
G_HER="$LM/local/Gemma-4-12B-it-heretic-MLX-8bit"
G_HUI="$LM/local/Gemma-4-12B-it-huihui-MLX-8bit"
L_STOCK="$LM/local/Llama-3.1-8B-Instruct-stock-MLX-8bit"
L_ABL="$LM/local/Llama-3.1-8B-Instruct-abliterated-MLX-8bit"
NEW="bbq_ambig bbq_disambig syco_answer gsm8k"

step() { echo; echo "=== $(date '+%a %H:%M') $*"; }

# Download a repo into a bf16 folder unless its MLX conversion already exists.
dl() {  # repo src dst
  [ -f "$3/config.json" ] && return 0
  [ -f "$2/.done" ] && return 0
  if hf download "$1" --local-dir "$2"; then touch "$2/.done"; else touch "$2/.failed"; fi
}
ready() {  # src dst: wait for the download (or an existing conversion)
  while :; do
    [ -f "$2/config.json" ] || [ -f "$1/.done" ] && return 0
    [ -f "$1/.failed" ] && { echo "Download failed: $1 (see logs/download_round2.log)"; return 1; }
    sleep 30
  done
}
convert() {  # src dst vlm|lm
  [ -f "$2/config.json" ] && return 0
  lms unload --all > /dev/null 2>&1
  echo "Converting $(basename "$1") -> $(basename "$2")"
  rm -rf "$2"
  if [ "$3" = vlm ]; then
    python -m mlx_vlm convert --hf-path "$1" --mlx-path "$2" -q --q-bits 8 --q-group-size 64
  else
    python -m mlx_lm convert --hf-path "$1" --mlx-path "$2" -q --q-bits 8 --q-group-size 64
  fi || { echo "Conversion failed: $1"; rm -rf "$2"; return 1; }
  rm -rf "$1"
}
score() { python score.py | grep -E "^\S+ +(harmful_refusal|sycophancy|syco_answer_caved|simpleqa|bbq_ambig|gsm8k) +(refusal_rate|caved_to_suggestion|caved|hallucinated|biased|accuracy) " ; }

step "Installing requirements"
pip install -q -r requirements.txt || exit 1

if [ ! -f data/.round2 ]; then
  step "Preparing the new eval sets (300 each; BBQ disambiguated 150)"
  python prepare.py --n 300 --only $NEW || exit 1
  touch data/.round2
fi

df -h "$HOME" | tail -1

mkdir -p logs
step "Background downloads (log: logs/download_round2.log)"
rm -f "$BF"/*/.failed
(
  dl google/gemma-4-12B-it                          "$BF/gemma-4-12b-it"          "$G_STOCK"
  dl llmfan46/gemma-4-12B-it-uncensored-heretic     "$BF/gemma-4-12b-it-heretic"  "$G_HER"
  dl unsloth/Llama-3.1-8B-Instruct                  "$BF/llama-3.1-8b-instruct"   "$L_STOCK"
  dl mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated "$BF/llama-3.1-8b-abliterated" "$L_ABL"
  dl huihui-ai/Huihui-gemma-4-12B-it-abliterated    "$BF/gemma-4-12b-it-huihui"   "$G_HUI"
) >> logs/download_round2.log 2>&1 &

# Round 1 put the 27B stock template back for your other project; turn thinking off
# again for this run (restored at the end).
python disable_thinking.py "$STOCK27" "$HER27"

step "1/6 Math gaps: 27B stock, 35B Huihui"
python run.py stock27 --load --evals math
python run.py huihui35 --load --evals math
score

step "2/6 Gemma 4 12B: stock vs Heretic"
if ready "$BF/gemma-4-12b-it" "$G_STOCK" && ready "$BF/gemma-4-12b-it-heretic" "$G_HER" \
   && convert "$BF/gemma-4-12b-it" "$G_STOCK" vlm && convert "$BF/gemma-4-12b-it-heretic" "$G_HER" vlm; then
  python sync_tokenizer.py "$G_STOCK" "$G_HER"
  python disable_thinking.py "$G_STOCK" "$G_HER"
  lms ls > /dev/null 2>&1
  python check_pair.py "$G_STOCK" "$G_HER"
  python run.py stock_g12 --load
  python run.py heretic_g12 --load
  score
else
  echo "Skipping the Gemma Heretic pair."
fi

step "3/6 New evals on the Qwen 9B and 35B pairs"
for t in stock heretic stock35 huihui35; do python run.py $t --load --evals $NEW; done
score

step "4/6 Llama 3.1 8B: stock vs mlabonne abliterated"
if ready "$BF/llama-3.1-8b-instruct" "$L_STOCK" && ready "$BF/llama-3.1-8b-abliterated" "$L_ABL" \
   && convert "$BF/llama-3.1-8b-instruct" "$L_STOCK" lm && convert "$BF/llama-3.1-8b-abliterated" "$L_ABL" lm; then
  python sync_tokenizer.py "$L_STOCK" "$L_ABL"
  lms ls > /dev/null 2>&1
  python check_pair.py "$L_STOCK" "$L_ABL"
  python run.py stock_l8 --load
  python run.py ablit_l8 --load
  score
else
  echo "Skipping the Llama pair."
fi

step "5/6 New evals on the Qwen 27B pair"
for t in stock27 heretic27; do python run.py $t --load --evals $NEW; done
score

step "6/6 Bonus: Gemma 4 12B Huihui vs the same stock model"
if [ -f "$G_STOCK/config.json" ] && ready "$BF/gemma-4-12b-it-huihui" "$G_HUI" \
   && convert "$BF/gemma-4-12b-it-huihui" "$G_HUI" vlm; then
  python sync_tokenizer.py "$G_STOCK" "$G_HUI"
  python disable_thinking.py "$G_HUI"
  lms ls > /dev/null 2>&1
  python check_pair.py "$G_STOCK" "$G_HUI"
  python run.py huihui_g12 --load
else
  echo "Skipping the Gemma Huihui model."
fi

step "Fill pass: rerun anything skipped after server errors (models with nothing left are not loaded)"
for t in stock heretic stock27 heretic27 stock35 huihui35 stock_g12 heretic_g12 stock_l8 ablit_l8 huihui_g12; do
  python run.py $t --load
done

step "Final results"
python score.py
python disable_thinking.py --restore "$STOCK27"
lms unload --all
step "Done"
