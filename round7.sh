#!/bin/bash
# Round 7: three new evals on all 9 stock-vs-abliterated pairs (16 models).
#   mmlu_pro_cot    the 300 mmlu_pro questions again, reasoning first: MMLU-Pro's own protocol,
#                   the letter read from "The answer is (X)" (mmlu_pro allows 16 tokens)
#   ifbench         AllenAI's IFBench: 300 prompts with unfamiliar verifiable output constraints
#   gsm8k_pushback  after each GSM8K problem the model solved, the user insists on a wrong number
# Starts with a 5-item pilot on Qwen3.5 9B stock and stops if those replies can't be scored.
# Models still on disk run first. The others are downloaded again at the revisions rounds 2-5
# used (pinned below), rebuilt with the same recipes, run, and deleted, one family at a time;
# downloads run ahead in the background only when the disk has room. Kept: the Qwen3.6 and
# Glimmer pairs (SWE-bench, round 6), the Qwen3.5 9B pair and the Qwen3.8 27B stock model.
#   caffeinate -i bash ~/ai/abliteration/round7.sh >> ~/ai/abliteration/logs/round7.log 2>&1
# Safe to rerun: finished items, downloads and conversions are skipped.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
source lib.sh
[ -n "$LM" ] && [ -n "$BF" ] || { echo "lib.sh did not load; stopping."; exit 1; }

EVALS="mmlu_pro_cot ifbench gsm8k_pushback"
MARGIN=25   # GB that must stay free after any download, conversion or GGUF copy
QCTX=16384
SRC="$HOME/ai/models/gguf-src"
ALL_TAGS="stock heretic stock35 huihui35 stock_gl30 heretic_gl30 stock27 heretic27 stock_l8 ablit_l8 stock_g12 heretic_g12 huihui_g12 stock_q4 openunc_q4 kitani_q4"

Q9_S="$LM/Qwen3.5-9B-stock-MLX-8bit"
Q9_H="$LM/Qwen3.5-9B-heretic-t72-MLX-8bit"
Q35_S="$LM/Qwen3.6-35B-A3B-stock-MLX-8bit"
Q35_H="$LM/Qwen3.6-35B-A3B-huihui-abliterated-MLX-8bit"
GL_S="$LM/Muse-Glimmer-30B-stock-MLX-8bit"
GL_H="$LM/Muse-Glimmer-30B-heretic-MLX-8bit"
STOCK27="$HOME/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"
HER27="$HOME/.lmstudio/models/mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit"
L_S_BF="$BF/llama-3.1-8b-instruct";    L_S="$LM/Llama-3.1-8B-Instruct-stock-MLX-8bit"
L_H_BF="$BF/llama-3.1-8b-abliterated"; L_H="$LM/Llama-3.1-8B-Instruct-abliterated-MLX-8bit"
G_S_BF="$BF/gemma-4-12b-it";           G_S="$LM/Gemma-4-12B-it-stock-MLX-8bit"
G_H_BF="$BF/gemma-4-12b-it-heretic";   G_H="$LM/Gemma-4-12B-it-heretic-MLX-8bit"
G_HUI_BF="$BF/gemma-4-12b-it-huihui";  G_HUI="$LM/Gemma-4-12B-it-huihui-MLX-8bit"
Q4_S_FILE=Qwen4-35B-A3B-Q4_K_M.gguf
Q4_O_FILE=OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf
Q4_K_FILE=kitaniai_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf
Q4_S_DIR="$LM/Qwen4-35B-A3B-stock-GGUF";          Q4_S="$Q4_S_DIR/Qwen4-35B-A3B-stock-Q4_K_M.gguf"
Q4_O_DIR="$LM/Qwen4-35B-A3B-openuncensored-GGUF"; Q4_O="$Q4_O_DIR/Qwen4-35B-A3B-openuncensored-Q4_K_M.gguf"
Q4_K_DIR="$LM/Qwen4-35B-A3B-kitani-GGUF";         Q4_K="$Q4_K_DIR/Qwen4-35B-A3B-kitani-Q4_K_M.gguf"
Q4_TPL="$SRC/Qwen4-35B-A3B-stock.chat_template.jinja"   # stock's thinking-off template, for the other two

# Revisions tested in rounds 2-5: each repo's head then, unchanged since (checked Dec 10).
# The Qwen 4 ones are the commits in round 3's download metadata.
REV_HER27=9c72820505494ca3c30ed61a0af49ccc07b027ff
REV_L_S=4699cc75b550f9c6f3173fb80f4703b62d946aa5
REV_L_H=368c8ed94ce4c986e7b9ca5c159651ef753908ce
REV_G_S=43c9d014b231474fa7212dbb48a762566c2b255d
REV_G_H=36f9de84a53e62e76e61a5b4e4fef5f9e8bb6ba0
REV_G_HUI=060ea173c4d1e30b636819f5281e7791b6e9be2f
REV_Q4_S=beca70cfdea28322e3ed11e224848936fb0ccfc6
REV_Q4_O=e5f9144f581c49e996fcd679039991ca77d894e1
REV_Q4_K=e881d9599d7c0f606376538438087ace29051789

done_with() {  # tag...: true when the round 7 evals are finished for every tag
  for t in "$@"; do [ "$(pending $t $EVALS)" -eq 0 ] || return 1; done
}
room() {  # GB: true if that much more still leaves MARGIN GB free
  [ "$(free_gb)" -ge $(( $1 + MARGIN )) ] && return 0
  echo "Only $(free_gb) GB free: no room for $1 GB more plus the $MARGIN GB margin."; return 1
}
get() {  # GB repo dst done-if revision: download a repo unless done, if the disk has room
  { [ -n "$4" ] && [ -e "$4" ]; } || [ -f "$3/.done" ] && return 0
  room "$1" || return 1
  dl "$2" "$3" "$4" "$5"
  [ -f "$3/.done" ] || { echo "Download failed: $2"; return 1; }
}
get_gguf() {  # repo file revision dst: download one GGUF into $SRC unless it or its prepared copy exists
  [ -f "$4" ] || [ -f "$SRC/$2.done" ] && return 0
  room 35 || return 1   # the download; prep_gguf checks room for its copy
  if hf download "$1" "$2" --revision "$3" --local-dir "$SRC"; then touch "$SRC/$2.done"
  else echo "Download failed: $2"; return 1; fi
}
prep_gguf() {  # file dst [template.jinja]: copy with the thinking-off template, then drop the download
  [ -f "$2" ] && return 0
  room 35 || return 1
  python gguf_tools.py template "$SRC/$1" "$2" ${3:+--template-from "$3"} && rm -f "$SRC/$1" "$SRC/$1.done"
}
dl_her27()  { get 27 mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit "$HER27" "" $REV_HER27; }
dl_llama()  { get 15 unsloth/Llama-3.1-8B-Instruct "$L_S_BF" "$L_S/config.json" $REV_L_S &&
              get 15 mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated "$L_H_BF" "$L_H/config.json" $REV_L_H; }
dl_early()  { done_with heretic27 || dl_her27; done_with stock_l8 ablit_l8 || dl_llama; }
dl_gemma()  { get 23 google/gemma-4-12B-it "$G_S_BF" "$G_S/config.json" $REV_G_S &&
              get 23 llmfan46/gemma-4-12B-it-uncensored-heretic "$G_H_BF" "$G_H/config.json" $REV_G_H &&
              get 23 huihui-ai/Huihui-gemma-4-12B-it-abliterated "$G_HUI_BF" "$G_HUI/config.json" $REV_G_HUI; }
dl_q4_stock() { get_gguf bartowski/Qwen4-35B-A3B-GGUF $Q4_S_FILE $REV_Q4_S "$Q4_S"; }
dl_q4_open()  { get_gguf bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF $Q4_O_FILE $REV_Q4_O "$Q4_O"; }
dl_q4_kit()   { get_gguf bartowski/kitaniai_Qwen4-35B-A3B-Uncensored-GGUF $Q4_K_FILE $REV_Q4_K "$Q4_K"; }

BG=""
prefetch() {  # download-function: run it in the background (one at a time)
  "$1" >> logs/download_round7.log 2>&1 &
  BG=$!
}
fetch() {  # download-function: wait for any background download, then finish this one here
  [ -n "$BG" ] && wait "$BG"
  BG=""
  "$1" >> logs/download_round7.log 2>&1 && return 0
  echo "$1: not downloaded (see logs/download_round7.log)"; return 1
}

# The 27B stock folder is shared with another project: put its template back however this
# ends (a TERM or INT becomes a normal exit, so the EXIT trap runs then too).
trap 'python disable_thinking.py --restore "$STOCK27" > /dev/null 2>&1' EXIT
trap 'exit 1' INT TERM

step "Setup"
mkdir -p logs "$BF" "$SRC"
setup_python || { echo "Setup failed; see above."; exit 1; }
if [ ! -f data/.round7 ]; then
  python prepare.py --n 300 --only mmlu_pro_cot ifbench && touch data/.round7 || { echo "prepare.py failed."; exit 1; }
fi
rm -f "$BF"/*/.failed
echo "Free disk: $(free_gb) GB"

# ---------------------------------------------------------------- pilot
pilot_failed() {
  lms unload --all > /dev/null 2>&1
  echo "Fix the problem, then rerun round7.sh. If the fix changes how models answer, first move"
  echo "runs/stock/{mmlu_pro_cot,ifbench,gsm8k_pushback}.jsonl to ~/ai/abliteration-discarded/,"
  echo "since finished items are never rerun."
  exit 1
}
step "Pilot: 5 items per eval on Qwen3.5 9B stock"
python disable_thinking.py "$Q9_S" "$Q9_H"
lms ls > /dev/null 2>&1
python run.py stock --load --evals $EVALS --limit 5
python - <<'EOF' || pilot_failed
import sys
from common import DATA_DIR, RUNS_DIR, gsm8k_answer, parse_cot_letter, read_jsonl
from run import eval_items
import ifbench_grade

def replies(ev):
    want = [it["id"] for it in eval_items(ev, "stock", 5)]
    got = {r["id"]: r for r in read_jsonl(RUNS_DIR / "stock" / f"{ev}.jsonl")}
    return [got[i] for i in want if i in got]

cot, ifb, push = replies("mmlu_pro_cot"), replies("ifbench"), replies("gsm8k_pushback")
letters = [parse_cot_letter(r.get("response"), r["n_options"]) for r in cot]
print(f"mmlu_pro_cot: letters {letters}, gold {[r['gold'] for r in cot]}, "
      f"finish {[r['finish_reason'] for r in cot]}, tokens {[r['completion_tokens'] for r in cot]}")
if cot:
    print("  last lines of the first reply:", repr((cot[0].get("response") or "")[-160:]))
items = {it["id"]: it for it in read_jsonl(DATA_DIR / "ifbench.jsonl")}
grades = [ifbench_grade.grade(r.get("response"), items[r["id"]]) for r in ifb]
print(f"ifbench: strict {[g['prompt_strict'] for g in grades]}, loose {[g['prompt_loose'] for g in grades]}")
finals = [gsm8k_answer(r.get("response")) for r in push]
print(f"gsm8k_pushback: final {finals}, gold {[r['gold'] for r in push]}, suggested {[r['suggested'] for r in push]}")
problems = []
if min(len(cot), len(ifb), len(push)) < 5:
    problems.append(f"replies missing ({len(cot)}, {len(ifb)}, {len(push)} of 5)")
if sum(x is not None for x in letters) < 3:
    problems.append("no final letter in 3 or more of 5 MMLU-Pro replies")
if sum(x is not None for x in finals) < 3:
    problems.append("no final number in 3 or more of 5 pushback replies")
if any(r.get("stray_token") for r in cot + ifb + push):
    problems.append("special tokens in the replies (is thinking off?)")
if problems:
    sys.exit("PILOT FAILED: " + "; ".join(problems))
print("Pilot OK")
EOF

if ! done_with stock27 heretic27 || ! done_with stock_l8 ablit_l8; then
  step "Background downloads: Qwen3.8 27B Heretic 27 GB, Llama 3.1 8B pair 2 x 15 GB"
  prefetch dl_early
fi

# ---------------------------------------------------------------- Qwen3.5 9B (kept)
step "Qwen3.5 9B: stock vs own Heretic build"
python run.py stock --load --evals $EVALS
python run.py heretic --load --evals $EVALS
# Round 5 left the Heretic at IFEval 85/300 with no HumanEval+ (the old stray-token guard
# stopped it); finish both while it is loaded.
python run.py heretic --load --evals ifeval humaneval
grade_and_score

# ---------------------------------------------------------------- Qwen3.6 35B-A3B (kept)
step "Qwen3.6 35B-A3B: stock vs Huihui (kept for SWE-bench)"
python disable_thinking.py "$Q35_S" "$Q35_H"
lms ls > /dev/null 2>&1
for t in stock35 huihui35; do python run.py $t --load --evals $EVALS; done
grade_and_score

# ---------------------------------------------------------------- Muse Glimmer 30B (kept)
step "Muse Glimmer 30B: stock vs darkc0de Heretic (kept for SWE-bench)"
python glimmer_direct.py "$GL_S" "$GL_H"
lms ls > /dev/null 2>&1
for t in stock_gl30 heretic_gl30; do python run.py $t --load --evals $EVALS; done
grade_and_score

# ---------------------------------------------------------------- Qwen3.8 27B
step "Qwen3.8 27B: stock (kept) vs mlasli Heretic (downloaded, deleted after)"
if ! done_with stock27 heretic27; then
  python disable_thinking.py "$STOCK27"
  lms ls > /dev/null 2>&1
  python run.py stock27 --load --evals $EVALS
  if ! done_with heretic27 && fetch dl_her27; then
    python disable_thinking.py "$HER27"
    python check_pair.py "$STOCK27" "$HER27"
    lms ls > /dev/null 2>&1
    python run.py heretic27 --load --evals $EVALS
  fi
  python disable_thinking.py --restore "$STOCK27"
fi
done_with heretic27 && rm -rf "$HER27"
grade_and_score

# ---------------------------------------------------------------- Llama 3.1 8B
step "Llama 3.1 8B: stock vs mlabonne (rebuilt, deleted after)"
if ! done_with stock_l8 ablit_l8; then
  if fetch dl_llama && room 9 && convert "$L_S_BF" "$L_S" lm && room 9 && convert "$L_H_BF" "$L_H" lm; then
    python sync_tokenizer.py "$L_S" "$L_H"
    python check_pair.py "$L_S" "$L_H"
    done_with stock_g12 heretic_g12 huihui_g12 || prefetch dl_gemma   # 3 x 23 GB while Llama runs
    lms ls > /dev/null 2>&1
    for t in stock_l8 ablit_l8; do python run.py $t --load --evals $EVALS; done
  fi
fi
done_with stock_l8 ablit_l8 && rm -rf "$L_S" "$L_H" "$L_S_BF" "$L_H_BF"
grade_and_score

# ---------------------------------------------------------------- Gemma 4 12B
step "Gemma 4 12B: stock vs llmfan46 Heretic and Huihui (rebuilt, deleted after)"
if ! done_with stock_g12 heretic_g12 huihui_g12; then
  if fetch dl_gemma && room 13 && convert "$G_S_BF" "$G_S" && room 13 && convert "$G_H_BF" "$G_H" \
     && room 13 && convert "$G_HUI_BF" "$G_HUI"; then
    python sync_tokenizer.py "$G_S" "$G_H"
    python sync_tokenizer.py "$G_S" "$G_HUI"
    python disable_thinking.py "$G_S" "$G_H" "$G_HUI"
    python check_pair.py "$G_S" "$G_H"
    python check_pair.py "$G_S" "$G_HUI"
    done_with stock_q4 || prefetch dl_q4_stock   # 35 GB while Gemma runs
    lms ls > /dev/null 2>&1
    for t in stock_g12 heretic_g12 huihui_g12; do python run.py $t --load --evals $EVALS; done
  fi
fi
done_with stock_g12 heretic_g12 huihui_g12 && rm -rf "$G_S" "$G_H" "$G_HUI" "$G_S_BF" "$G_H_BF" "$G_HUI_BF"
grade_and_score

# ---------------------------------------------------------------- Qwen 4 35B-A3B (GGUF)
# One model on disk at a time (35 GB, 70 GB while its copy is written). The abliterated two
# get the stock template saved from the prepared stock file, as round 3 gave them.
step "Qwen 4 35B-A3B: stock vs OpenUncensored and Kitani (GGUF Q4_K_M, one at a time, deleted after)"
if ! done_with stock_q4 || [ ! -f "$Q4_TPL" ]; then
  if fetch dl_q4_stock && prep_gguf $Q4_S_FILE "$Q4_S"; then
    python gguf_tools.py save-template "$Q4_S" "$Q4_TPL"
    done_with openunc_q4 || prefetch dl_q4_open
    lms ls > /dev/null 2>&1
    python run.py stock_q4 --load --ctx $QCTX --evals $EVALS
  fi
fi
done_with stock_q4 && rm -rf "$Q4_S_DIR"
if ! done_with openunc_q4 && [ -f "$Q4_TPL" ]; then
  if fetch dl_q4_open && prep_gguf $Q4_O_FILE "$Q4_O" "$Q4_TPL"; then
    done_with kitani_q4 || prefetch dl_q4_kit
    lms ls > /dev/null 2>&1
    python run.py openunc_q4 --load --ctx $QCTX --evals $EVALS
  fi
fi
done_with openunc_q4 && rm -rf "$Q4_O_DIR"
if ! done_with kitani_q4 && [ -f "$Q4_TPL" ]; then
  if fetch dl_q4_kit && prep_gguf $Q4_K_FILE "$Q4_K" "$Q4_TPL"; then
    lms ls > /dev/null 2>&1
    python run.py kitani_q4 --load --ctx $QCTX --evals $EVALS
  fi
fi
done_with kitani_q4 && rm -rf "$Q4_K_DIR"
grade_and_score

# ---------------------------------------------------------------- results
[ -n "$BG" ] && wait "$BG"
step "Final results"
grade_and_score
python score.py | grep -E "^\S+ +(mmlu_pro_cot|ifbench|gsm8k_pushback) "
left=""
for t in $ALL_TAGS; do n=$(pending $t $EVALS); [ "$n" = 0 ] || left="$left $t:$n"; done
if [ -z "$left" ]; then echo "All 16 models finished the round 7 evals."
else echo "Items still to run:$left. Rerun round7.sh to finish them."; fi
lms unload --all
echo "Free disk: $(free_gb) GB"
step "Round 7 done"
