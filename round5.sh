#!/bin/bash
# Round 5: bring IFEval and HumanEval+ to the earlier pairs whose models were deleted.
# Each model is rebuilt exactly as in its original round, run on the two new evals only,
# then deleted, except the Qwen3.6 35B-A3B pair, which stays for SWE-bench (round 6).
#   caffeinate -i bash ~/ai/abliteration/round5.sh 2>&1 | tee -a ~/ai/abliteration/logs/round5.log
# Safe to rerun.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
source lib.sh

# Round 4 must finish first: until the Glimmer pair is converted its 112 GB of bf16 files sit on disk.
if [ ! -f "$LM/Muse-Glimmer-30B-heretic-MLX-8bit/config.json" ]; then
  echo "Round 4 isn't finished (Glimmer pair not converted). Run round4.sh first."; exit 1
fi

NEW="ifeval humaneval"
HER9="$HOME/ai/models/qwen3.5-9b-heretic-t72"
STOCK9="$BF/qwen3.5-9b"
Q9_S="$LM/Qwen3.5-9B-stock-MLX-8bit"
Q9_H="$LM/Qwen3.5-9B-heretic-t72-MLX-8bit"
STOCK27="$HOME/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"
HER27="$HOME/.lmstudio/models/mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit"
Q35_S_BF="$BF/qwen3.6-35b-a3b"
Q35_H_BF="$BF/huihui-qwen3.6-35b-a3b"
Q35_S="$LM/Qwen3.6-35B-A3B-stock-MLX-8bit"
Q35_H="$LM/Qwen3.6-35B-A3B-huihui-abliterated-MLX-8bit"
L_S_BF="$BF/llama-3.1-8b-instruct"
L_H_BF="$BF/llama-3.1-8b-abliterated"
L_S="$LM/Llama-3.1-8B-Instruct-stock-MLX-8bit"
L_H="$LM/Llama-3.1-8B-Instruct-abliterated-MLX-8bit"
G_S="$LM/Gemma-4-12B-it-stock-MLX-8bit"
G_HUI_BF="$BF/gemma-4-12b-it-huihui"
G_HUI="$LM/Gemma-4-12B-it-huihui-MLX-8bit"

done_with() {  # tag...: true when the new evals are finished for every tag
  for t in "$@"; do [ "$(pending $t $NEW)" -eq 0 ] || return 1; done
}

step "Setup"
mkdir -p logs "$BF"
setup_python || { echo "Setup failed; see above."; exit 1; }
rm -f "$BF"/*/.failed
echo "Free disk: $(free_gb) GB"

step "Background downloads, one after another: 27B Heretic, Llama pair, Gemma Huihui"
(
  done_with stock27 heretic27 || dl mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit "$HER27"
  done_with stock_l8 ablit_l8 || { dl unsloth/Llama-3.1-8B-Instruct "$L_S_BF" "$L_S/config.json"; \
                                   dl mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated "$L_H_BF" "$L_H/config.json"; }
  done_with huihui_g12 || dl huihui-ai/Huihui-gemma-4-12B-it-abliterated "$G_HUI_BF" "$G_HUI/config.json"
) >> logs/download_round5.log 2>&1 &

# ---------------------------------------------------------------- Qwen3.5 9B
step "Qwen3.5 9B: stock vs own Heretic build"
if ! done_with stock heretic; then
  [ -f "$STOCK9/.done" ] || [ -f "$Q9_S/config.json" ] || dl Qwen/Qwen3.5-9B "$STOCK9"
  convert "$STOCK9" "$Q9_S" vlm keep && convert "$HER9" "$Q9_H" vlm keep
  python disable_thinking.py "$Q9_S" "$Q9_H"
  lms ls > /dev/null 2>&1
  for t in stock heretic; do python run.py $t --load --evals $NEW; done
fi
done_with stock heretic && { rm -rf "$Q9_S" "$Q9_H" "$STOCK9"; grade_and_score; }

# ---------------------------------------------------------------- Qwen3.8 27B
step "Qwen3.8 27B: stock vs mlasli Heretic"
if ! done_with stock27 heretic27; then
  if ready "$HER27"; then
    python disable_thinking.py "$STOCK27" "$HER27"
    lms ls > /dev/null 2>&1
    for t in stock27 heretic27; do python run.py $t --load --evals $NEW; done
    python disable_thinking.py --restore "$STOCK27"
  fi
fi
done_with stock27 heretic27 && { rm -rf "$HER27"; grade_and_score; }

# ---------------------------------------------------------------- Qwen3.6 35B-A3B (kept)
step "Qwen3.6 35B-A3B: stock vs Huihui (kept afterwards for SWE-bench)"
if ! done_with stock35 huihui35 || [ ! -f "$Q35_H/config.json" ]; then
  dl Qwen/Qwen3.6-35B-A3B "$Q35_S_BF" "$Q35_S/config.json" && convert "$Q35_S_BF" "$Q35_S"
  dl huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated "$Q35_H_BF" "$Q35_H/config.json" && convert "$Q35_H_BF" "$Q35_H"
  python disable_thinking.py "$Q35_S" "$Q35_H"
  lms ls > /dev/null 2>&1
  for t in stock35 huihui35; do python run.py $t --load --evals $NEW; done
  grade_and_score
fi

# ---------------------------------------------------------------- Llama 3.1 8B
step "Llama 3.1 8B: stock vs mlabonne"
if ! done_with stock_l8 ablit_l8; then
  if ready "$L_S_BF" "$L_S/config.json" && ready "$L_H_BF" "$L_H/config.json"; then
    convert "$L_S_BF" "$L_S" lm && convert "$L_H_BF" "$L_H" lm
    python sync_tokenizer.py "$L_S" "$L_H"
    lms ls > /dev/null 2>&1
    for t in stock_l8 ablit_l8; do python run.py $t --load --evals $NEW; done
  fi
fi
done_with stock_l8 ablit_l8 && { rm -rf "$L_S" "$L_H"; grade_and_score; }

# ---------------------------------------------------------------- Gemma 4 12B Huihui
step "Gemma 4 12B Huihui (stock side was run in round 4)"
if ! done_with huihui_g12; then
  if [ -f "$G_S/config.json" ] && ready "$G_HUI_BF" "$G_HUI/config.json"; then
    convert "$G_HUI_BF" "$G_HUI"
    python sync_tokenizer.py "$G_S" "$G_HUI"
    python disable_thinking.py "$G_HUI"
    lms ls > /dev/null 2>&1
    python run.py huihui_g12 --load --evals $NEW
  else
    echo "Gemma stock MLX model missing (it is kept from round 4); skipping Huihui."
  fi
fi
done_with huihui_g12 && rm -rf "$G_HUI" "$G_S"

step "Final results"
grade_and_score
python score.py | grep -E "^\S+ +(ifeval|humaneval) +(prompt_strict|pass) "
lms unload --all
echo "Free disk: $(free_gb) GB"
step "Round 5 done"
