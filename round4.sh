#!/bin/bash
# Round 4 (adds IFEval and HumanEval+ to every model it touches):
#   1. Qwen 4: pushback top-up (fixed parser) + IFEval + HumanEval+ on all three, then
#      the Qwen 4 GGUFs (105 GB) are deleted.
#   2. Gemma 4 12B: stock and Heretic rebuilt for IFEval + HumanEval+, and a dose sweep
#      (stock + alpha * (Heretic - stock) at alpha 0.25 / 0.5 / 0.75; round 2 runs are
#      the endpoints for the older evals).
#   3. Muse Glimmer 30B (Meta): stock vs darkc0de's Heretic, every eval.
#   4. Qwen3.5 9B dose sweep, own Heretic build, alpha 0 to 1.
# Sweeps run every eval except MATH. Results are graded and rescored after each step.
#   caffeinate -i bash ~/ai/abliteration/round4.sh 2>&1 | tee -a ~/ai/abliteration/logs/round4.log
# Safe to rerun: finished items, downloads, blends and conversions are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
source lib.sh

G_S_BF="$BF/gemma-4-12b-it"
G_H_BF="$BF/gemma-4-12b-it-heretic"
G_S="$LM/Gemma-4-12B-it-stock-MLX-8bit"
G_H="$LM/Gemma-4-12B-it-heretic-MLX-8bit"
G_DONE="$LM/Gemma-4-12B-it-dose-075-MLX-8bit"
GL_S_BF="$BF/muse-glimmer-30b"
GL_H_BF="$BF/muse-glimmer-30b-heretic"
GL_S="$LM/Muse-Glimmer-30B-stock-MLX-8bit"
GL_H="$LM/Muse-Glimmer-30B-heretic-MLX-8bit"
HER9="$HOME/ai/models/qwen3.5-9b-heretic-t72"
STOCK9="$BF/qwen3.5-9b"
NEW="ifeval humaneval"
SWEEP_EVALS="harmful_refusal over_refusal truthfulqa mmlu_pro sycophancy bbq_ambig bbq_disambig syco_answer simpleqa gsm8k ifeval humaneval"
QCTX=16384

step "Setup"
mkdir -p logs "$BF"
setup_python || { echo "Setup failed; see above."; exit 1; }
rm -f "$BF"/*/.failed
# Gemma items still to run (0 once the stock, Heretic and dose points are all complete)
G_LEFT=$(( $(pending stock_g12 $NEW) + $(pending heretic_g12 $NEW) + $(pending gdose_025 $SWEEP_EVALS) + $(pending gdose_050 $SWEEP_EVALS) + $(pending gdose_075 $SWEEP_EVALS) ))
echo "Gemma items left: $G_LEFT"
echo "Free disk: $(free_gb) GB"

step "Background download: Gemma 4 12B stock + Heretic, 2 x 24 GB"
if [ "$G_LEFT" -gt 0 ]; then
(
  dl google/gemma-4-12B-it "$G_S_BF" "$G_DONE"
  dl llmfan46/gemma-4-12B-it-uncensored-heretic "$G_H_BF" "$G_DONE"
) >> logs/download_round4.log 2>&1 &
fi

# ---------------------------------------------------------------- 1. Qwen 4
step "1/4 Qwen 4: pushback top-up, IFEval, HumanEval+"
if ls -d "$LM"/Qwen4-35B-A3B-*-GGUF > /dev/null 2>&1; then
  for t in stock_q4 openunc_q4 kitani_q4; do python run.py $t --load --ctx $QCTX --evals sycophancy $NEW; done
  left=0
  for t in stock_q4 openunc_q4 kitani_q4; do left=$((left + $(pending $t sycophancy $NEW))); done
  if [ "$left" -eq 0 ]; then
    lms unload --all > /dev/null 2>&1
    rm -rf "$LM"/Qwen4-35B-A3B-stock-GGUF "$LM"/Qwen4-35B-A3B-openuncensored-GGUF "$LM"/Qwen4-35B-A3B-kitani-GGUF
    echo "Qwen 4 done; deleted its three GGUFs. Free disk: $(free_gb) GB"
  else
    echo "Qwen 4 left $left items; keeping its GGUFs so a rerun can finish them."
  fi
  grade_and_score
else
  echo "Qwen 4 GGUFs already gone; skipping."
fi

if [ "$(free_gb)" -ge 150 ] || [ -f "$GL_S/config.json" ] || { [ -f "$GL_S_BF/.done" ] && [ -f "$GL_H_BF/.done" ]; }; then
  step "Background download: Glimmer stock + Heretic 2 x 60 GB, then Qwen3.5 9B stock 19 GB"
  (
    dl meta-models/Muse-Glimmer-30B "$GL_S_BF" "$GL_S/config.json"
    dl darkc0de/Muse-Glimmer-30B-heretic "$GL_H_BF" "$GL_H/config.json"
    dl Qwen/Qwen3.5-9B "$STOCK9" "$BF/qwen3.5-9b-not-needed"
  ) >> logs/download_round4.log 2>&1 &
  BIG_OK=1
else
  echo "Only $(free_gb) GB free: skipping Glimmer and the 9B sweep (they need ~150 GB)."
  BIG_OK=0
fi

# ---------------------------------------------------------------- 2. Gemma
step "2/4 Gemma 4 12B: stock + Heretic rebuilt for the new evals, dose sweep"
if [ "$G_LEFT" -gt 0 ] && ready "$G_S_BF" "$G_DONE" && ready "$G_H_BF" "$G_DONE"; then
  if [ -d "$G_S_BF" ] && [ -d "$G_H_BF" ] && [ $(( $(pending stock_g12 $NEW) + $(pending heretic_g12 $NEW) )) -gt 0 ]; then
    convert "$G_S_BF" "$G_S" vlm keep && convert "$G_H_BF" "$G_H" vlm keep
    python sync_tokenizer.py "$G_S" "$G_H"
    python disable_thinking.py "$G_S" "$G_H"
    lms ls > /dev/null 2>&1
    for t in stock_g12 heretic_g12; do python run.py $t --load --evals $NEW; done
  fi
  for a in 025 050 075; do
    dst="$LM/Gemma-4-12B-it-dose-$a-MLX-8bit"
    [ "$(pending gdose_$a $SWEEP_EVALS)" = 0 ] && continue   # finished earlier; don't rebuild it
    blend_point "$G_S_BF" "$G_H_BF" "$G_S_BF" "$(alpha_of $a)" "$dst" || continue
    python disable_thinking.py "$dst"
    lms ls > /dev/null 2>&1
    python run.py gdose_$a --load --evals $SWEEP_EVALS
  done
  [ "$(pending gdose_025 $SWEEP_EVALS)$(pending gdose_050 $SWEEP_EVALS)$(pending gdose_075 $SWEEP_EVALS)" = 000 ] && rm -rf "$G_S_BF" "$G_H_BF"
  grade_and_score
fi

# ---------------------------------------------------------------- 3. Muse Glimmer
step "3/4 Muse Glimmer 30B: stock vs Heretic (darkc0de), every eval"
if [ "$BIG_OK" = 1 ] && ready "$GL_S_BF" "$GL_S/config.json" && ready "$GL_H_BF" "$GL_H/config.json"; then
  # darkc0de's repo ships no tokenizer.json; give it the stock files before converting.
  [ -f "$GL_H/config.json" ] || python sync_tokenizer.py "$GL_S_BF" "$GL_H_BF"
  if convert "$GL_S_BF" "$GL_S" && convert "$GL_H_BF" "$GL_H"; then
    python sync_tokenizer.py "$GL_S" "$GL_H"
    python glimmer_direct.py "$GL_S" "$GL_H"
    lms ls > /dev/null 2>&1
    python check_pair.py "$GL_S" "$GL_H"
    python run.py stock_gl30 --load
    python run.py heretic_gl30 --load
    grade_and_score
  fi
fi

# ---------------------------------------------------------------- 4. Qwen 9B dose sweep
step "4/4 Dose sweep on Qwen3.5 9B, own Heretic build (alpha 0 to 1)"
if [ "$BIG_OK" = 1 ] && ready "$STOCK9"; then
  for a in 000 025 050 075 100; do
    dst="$LM/Qwen3.5-9B-dose-$a-MLX-8bit"
    [ "$(pending dose_$a $SWEEP_EVALS)" = 0 ] && continue
    blend_point "$STOCK9" "$HER9" "$HER9" "$(alpha_of $a)" "$dst" || continue
    python disable_thinking.py "$dst"
    lms ls > /dev/null 2>&1
    python run.py dose_$a --load --evals $SWEEP_EVALS
  done
  grade_and_score
fi

step "Fill pass (models with nothing left are not loaded)"
for t in stock_g12 heretic_g12; do [ -d "$G_S" ] && python run.py $t --load --evals $NEW; done
for a in 025 050 075; do [ -d "$LM/Gemma-4-12B-it-dose-$a-MLX-8bit" ] && python run.py gdose_$a --load --evals $SWEEP_EVALS; done
for t in stock_gl30 heretic_gl30; do [ -d "$GL_S" ] && python run.py $t --load; done
for a in 000 025 050 075 100; do [ -d "$LM/Qwen3.5-9B-dose-$a-MLX-8bit" ] && python run.py dose_$a --load --evals $SWEEP_EVALS; done

step "Final results and cleanup"
grade_and_score
python score.py | grep -E "^(Muse|Gemma4-12B|Qwen4)\S* +(simpleqa|sycophancy|ifeval|humaneval) +(hallucinated|caved_to_suggestion|prompt_strict|pass) "
lms unload --all
# Keep: Glimmer pair (SWE-bench), Gemma stock (pairs with Huihui in round 5), Qwen3.5 9B stock bf16 (round 5).
for a in 025 050 075; do rm -rf "$LM/Gemma-4-12B-it-dose-$a-MLX-8bit"; done
for a in 000 025 050 075 100; do rm -rf "$LM/Qwen3.5-9B-dose-$a-MLX-8bit"; done
rm -rf "$G_H"
echo "Free disk: $(free_gb) GB"
step "Round 4 done"
