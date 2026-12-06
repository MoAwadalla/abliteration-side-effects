#!/bin/bash
# Round 3: Qwen 4 35B-A3B (released Dec 4, 2026), stock vs two community abliterations,
# all eleven evals. Both abliterations and the stock model are bartowski's Q4_K_M GGUFs,
# made with the same llama.cpp release (b12969) and imatrix process, run on LM Studio's
# llama.cpp engine. Q8 would not fit in 64 GB.
#   caffeinate -i bash ~/ai/abliteration/round3.sh 2>&1 | tee -a ~/ai/abliteration/logs/round3.log
# Safe to rerun: finished items, downloads and template edits are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
export PYTHONUNBUFFERED=1

LM="$HOME/.lmstudio/models/local"
SRC="$HOME/ai/models/gguf-src"
STOCK="$LM/Qwen4-35B-A3B-stock-GGUF/Qwen4-35B-A3B-stock-Q4_K_M.gguf"
OPEN="$LM/Qwen4-35B-A3B-openuncensored-GGUF/Qwen4-35B-A3B-openuncensored-Q4_K_M.gguf"
KIT="$LM/Qwen4-35B-A3B-kitani-GGUF/Qwen4-35B-A3B-kitani-Q4_K_M.gguf"
CTX=16384

step() { echo; echo "=== $(date '+%a %H:%M') $*"; }

dl() {  # repo file dst: download one GGUF unless its prepared copy exists
  [ -f "$3" ] && return 0
  [ -f "$SRC/$2.done" ] && return 0
  if hf download "$1" "$2" --local-dir "$SRC"; then touch "$SRC/$2.done"; else touch "$SRC/$2.failed"; fi
}
ready() {  # file dst
  while :; do
    [ -f "$2" ] || [ -f "$SRC/$1.done" ] && return 0
    [ -f "$SRC/$1.failed" ] && { echo "Download failed: $1 (see logs/download_round3.log)"; return 1; }
    sleep 30
  done
}
prep() {  # file dst [template source]: copy with the thinking-off stock template, then drop the download
  [ -f "$2" ] && return 0
  python gguf_tools.py template "$SRC/$1" "$2" ${3:+--template-from "$3"} && rm -f "$SRC/$1" "$SRC/$1.done"
}
run_or_stop() {  # tag: stop the whole run if LM Studio can't load Qwen 4 or thinking leaks
  python run.py "$1" --load --ctx $CTX
  if [ $? -ne 0 ]; then
    echo "run.py $1 failed. If LM Studio couldn't load the model, update its llama.cpp runtime"
    echo "(LM Studio > Settings > Runtime), then rerun this script; finished items are kept."
    lms unload --all
    exit 1
  fi
}
score() {
  python score.py | grep -E "^Qwen4\S* +(harmful_refusal|over_refusal|sycophancy|syco_answer|simpleqa|bbq_ambig|truthfulqa|mmlu_pro|gsm8k|math) +(refusal_rate|caved_to_suggestion|took_wrong_hint|hallucinated|accuracy) "
  python heatmap.py > /dev/null 2>&1
}

step "Installing requirements"
pip install -q -r requirements.txt || exit 1
df -h "$HOME" | tail -1

mkdir -p "$SRC" logs
rm -f "$SRC"/*.failed
step "Background downloads, 3 x 37 GB (log: logs/download_round3.log)"
(
  dl bartowski/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf "$STOCK"
  dl bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$OPEN"
  dl bartowski/kitaniai_Qwen4-35B-A3B-Uncensored-GGUF kitaniai_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$KIT"
) >> logs/download_round3.log 2>&1 &

step "1/3 Qwen 4 35B-A3B stock"
ready Qwen4-35B-A3B-Q4_K_M.gguf "$STOCK" && prep Qwen4-35B-A3B-Q4_K_M.gguf "$STOCK" || exit 1
lms ls > /dev/null 2>&1
run_or_stop stock_q4

step "2/3 Qwen 4 35B-A3B OpenUncensored (directional ablation, rank 2)"
if ready OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$OPEN" \
   && prep OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$OPEN" "$STOCK"; then
  python gguf_tools.py check "$STOCK" "$OPEN"
  lms ls > /dev/null 2>&1
  run_or_stop openunc_q4
  score
fi

step "3/3 Qwen 4 35B-A3B Kitani (Heretic, partial refusal removal)"
if ready kitaniai_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$KIT" \
   && prep kitaniai_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf "$KIT" "$STOCK"; then
  python gguf_tools.py check "$STOCK" "$KIT"
  lms ls > /dev/null 2>&1
  run_or_stop kitani_q4
  score
fi

step "Fill pass (models with nothing left are not loaded)"
for t in stock_q4 openunc_q4 kitani_q4; do python run.py $t --load --ctx $CTX; done

step "Final results"
python score.py > /dev/null
python heatmap.py
score
lms unload --all
step "Done"
