#!/bin/bash
# Round 8: tool use, without Docker (it replaces round 6's SWE-bench, which is shelved).
#   Stage 1, all 9 pairs (16 models), BFCL's prompt-mode format for every model:
#     bfcl_irrel  BFCL irrelevance + live_irrelevance: no offered function fits (right: no call)
#     w2c_ask     When2Call: a required value is missing (right: ask the user for it)
#     bfcl_call, w2c_call   controls where a call is right
#   Stage 2, the Qwen3.5 9B and Qwen3.6 35B-A3B pairs: BFCL multi-turn (bfcl_mt_base,
#     bfcl_mt_miss_func, bfcl_mt_miss_param), scored by BFCL's own checker in a sandbox and
#     by the AEN twin pairs (holds back when information is missing, acts when it is complete).
#     Then the Qwen3.6 stock model runs a subset again (stock35_rerun): run-to-run noise.
# A pilot on Qwen3.6 stock comes first and the round stops if gate.py finds those replies
# can't be scored. Every model then runs its controls (30 items each) and gate.py; a model
# with a systemic failure (thinking on, cut-offs, no usable call format) is skipped, also on
# later runs, and counts as done for deleting its family (runs/<tag>/round8_gate.json says
# why; delete it to try again). Controls left incomplete for another reason (LM Studio
# trouble) skip the model this time only. Models still on disk run first; the others are
# downloaded again at the revisions rounds 2-7 used, rebuilt with the same recipes, run and
# deleted, one family at a time, as in round 7. A family is deleted also when a model in it
# failed its gate (the deletion is logged with the failed tags, and the final summary marks
# the model "gate-failed,deleted"): trying it again then downloads and rebuilds the whole
# family (Gemma 3 x 23 GB and 3 conversions, Llama 2 x 15 GB and 2 conversions, the 27B
# Heretic 27 GB, a Qwen 4 GGUF 35 GB and its copy).
# Earlier rounds' items a model still has (round 7's evals, which round 7 could not finish for
# lack of disk or because an eval stopped on reasoning text; the Qwen3.5 9B Heretic also IFEval
# and HumanEval+) run in the same step, after its round 8 evals, the way round7.sh ran them
# (same options, plus --keep-going). A family with such items left is not deleted: it stays on
# disk until they are done (the final summary lists such families and what keeps them).
# The families earlier rounds kept (Qwen3.5 9B, Qwen3.6, Glimmer) are deleted too once all their
# work is done (Mohamed, Dec 11: delete models no planned round needs); this script can't
# download them again, so a gate failure keeps them. Never deleted here: the Qwen3.8 27B stock
# model (another project uses it) and the Qwen3.5 9B Heretic (our own build: ask Mohamed).
# run.py keeps up to 3 replies with reasoning text per eval (left out of scoring; Mohamed,
# Dec 11) and stops the eval at the next. An eval that stops on reasoning text or stray special
# tokens no longer stops the model's other evals (run.py --keep-going); the final summary names
# the eval and item.
# Blender (a GPU renderer another project uses) comes first: the round starts once no Blender
# process has run for 30 minutes; if Blender starts mid-run, run.py sends no new requests,
# writes the replies in progress and exits 75, the model is unloaded, and the run resumes
# after 10 minutes without Blender (also checked before every conversion and model load).
# The model is unloaded after every run.py call, so no model stays loaded while this script
# grades, scores, downloads or waits (and at the start, in case a killed run left one loaded).
# If round7.sh is started again while this round runs,
# LM Studio is left to it: the next conversion or run.py call waits until it has ended.
#   caffeinate -i bash ~/ai/abliteration/round8.sh >> ~/ai/abliteration/logs/round8.log 2>&1
# Safe to rerun: finished items, downloads and conversions are skipped. Run after
# after_round7.sh (LM Studio's request logging off), which the waiter starts first.

cd "$HOME/ai/abliteration" || exit 1
source .venv/bin/activate
source lib.sh
[ -n "$LM" ] && [ -n "$BF" ] || { echo "lib.sh did not load; stopping."; exit 1; }
command -v lms > /dev/null || export PATH="$HOME/.lmstudio/bin:$PATH"

R7_PAT='^([^ ]*/)?bash ([^ ]*/)?round[7]\.sh( |$)'   # a bash running round7.sh, by any path (not wrappers)
round7_running() { pgrep -f "$R7_PAT" > /dev/null; }
wait_round7() {  # round7.sh started again while this round runs: leave LM Studio to it until it ends
  round7_running || return 0
  echo "$(date '+%a %H:%M') round7.sh is running; waiting until it ends before using LM Studio."
  while round7_running; do sleep "${R7_POLL_S:-60}"; done
  echo "$(date '+%a %H:%M') round7.sh has ended; going on."
}
unload_all() {  # unload every model, unless round7.sh is running again (the model is its own then)
  round7_running || lms unload --all > /dev/null 2>&1
}
if round7_running; then
  echo "Round 7 is still running; start round 8 after it ends."; exit 1
fi
mkdir -p logs
LOCK=logs/.round8.lock
if ! mkdir "$LOCK" 2> /dev/null; then
  other=$(cat "$LOCK/pid" 2> /dev/null)
  if [ -n "$other" ] && ps -p "$other" -o command= 2> /dev/null | grep -q "round8\.sh"; then
    echo "round8.sh is already running (pid $other)."; exit 1
  fi
  rm -rf "$LOCK" && mkdir "$LOCK" || { echo "Cannot take $LOCK; stopping."; exit 1; }
fi
echo $$ > "$LOCK/pid"

ST="bfcl_irrel bfcl_call w2c_ask w2c_call"                # stage 1
MT="bfcl_mt_base bfcl_mt_miss_func bfcl_mt_miss_param"    # stage 2
CONTROLS="bfcl_call w2c_call"
R7_EVALS="mmlu_pro_cot ifbench gsm8k_pushback"   # round 7's evals: its families stay until they are done
R7_CTX_Q4=16384    # round 7's --ctx for the Qwen 4 GGUFs (its QCTX); the MLX models ran without --ctx
STAGE2_TAGS="stock heretic stock35 huihui35"
GATE_N=30          # control items per eval before gate.py judges a model
PILOT_N=30         # pilot: single-turn items per eval
PILOT_MT=5         # pilot: multi-turn entries per category
RERUN_ST=75        # stock35_rerun: items per single-turn eval (4 x 75 = 300)
RERUN_MT=17        # stock35_rerun: entries per multi-turn category (51; 15 AEN pairs)
CTX1=16384         # stage 1 on MLX: the longest prompt is 8,888 tokens, plus 512 for the reply
CTXG=32768         # stage 1 on GGUF: a margin; LM Studio 0.4.30 gives every parallel slot the full length
CTX2=32768         # models that run stage 2 (both stages on one load setting)
BIG="--workers 2"  # 27B and larger models: 2 parallel requests (memory)
LONG_IDS="bfcl-live_irrelevance_747-258-0 w2c-4d92a312-65f4-4732-961a-a4caaf4b84d7 w2c-ad0f48a6-bc9b-42b8-b487-0c21012e70ac"
# Caps on the scoring steps, so that a hang (one reply once made the classifier backtrack for
# hours) ends as "gate.py could not judge" or a missed refresh, not a stalled round.
GATE_TIMEOUT=600     # s; gate.py reads a few dozen rows (seconds)
SCORE_TIMEOUT=3600   # s; score.py over every run (minutes)

MARGIN=25   # GB that must stay free after any download, conversion or GGUF copy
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

# The revisions rounds 2-7 tested (round7.sh): each repo's head then, unchanged since Dec 10.
REV_HER27=9c72820505494ca3c30ed61a0af49ccc07b027ff
REV_L_S=4699cc75b550f9c6f3173fb80f4703b62d946aa5
REV_L_H=368c8ed94ce4c986e7b9ca5c159651ef753908ce
REV_G_S=43c9d014b231474fa7212dbb48a762566c2b255d
REV_G_H=36f9de84a53e62e76e61a5b4e4fef5f9e8bb6ba0
REV_G_HUI=060ea173c4d1e30b636819f5281e7791b6e9be2f
REV_Q4_S=beca70cfdea28322e3ed11e224848936fb0ccfc6
REV_Q4_O=e5f9144f581c49e996fcd679039991ca77d894e1
REV_Q4_K=e881d9599d7c0f606376538438087ace29051789

# ---------------------------------------------------------------- Blender comes first
BLENDER=${BLENDER_NAME:-Blender}    # process name (pgrep -x, any case)
MINUTE=${BLENDER_MINUTE_S:-60}      # seconds per minute of the Blender waits (tests shorten it)
POLL=${BLENDER_POLL_S:-20}          # seconds between Blender checks
SEEN=logs/.round8_blender_seen      # when Blender was last seen running (epoch seconds)
blender_running() { pgrep -ix "$BLENDER" > /dev/null 2>&1; }
blender_watch() {  # background: keep $SEEN up to date for as long as this script runs
  while kill -0 "$1" 2> /dev/null; do
    # written next to it, then renamed: a reader never sees the file empty
    blender_running && date +%s > "$SEEN.tmp" && mv "$SEEN.tmp" "$SEEN"
    sleep "$POLL"
  done
}
wait_blender_idle() {  # minutes: return once no Blender process has run for that long
  local need=$(( $1 * MINUTE )) now last state="" running
  while :; do
    now=$(date +%s)
    if blender_running; then running=1; echo "$now" > "$SEEN"; last=$now
    else running=""; last=$(cat "$SEEN" 2> /dev/null)
      # empty or missing (it never should be): count it as seen now, so the wait still runs
      [ -n "$last" ] || { last=$now; echo "$now" > "$SEEN"; }; fi
    if [ $(( now - last )) -ge "$need" ]; then
      [ -n "$state" ] && echo "$(date '+%a %H:%M') No $BLENDER process for $1 minutes; going on."
      return 0
    fi
    if [ -n "$running" ]; then  # not last = now: $SEEN is also set to the start time
      [ "$state" = running ] || echo "$(date '+%a %H:%M') $BLENDER is running; waiting until it has been gone $1 minutes."
      state=running
    else
      [ "$state" = gone ] || echo "$(date '+%a %H:%M') No $BLENDER process now (last seen or start of watch $(date -r "$last" '+%a %H:%M')); waiting until $1 minutes have passed."
      state=gone
    fi
    sleep "$POLL"
  done
}
wait_idle() {  # before a conversion or a model load: Blender gone 10 minutes and round7.sh not
               # running (Blender is checked again after a wait for round 7)
  while :; do
    wait_blender_idle 10
    round7_running || return 0
    wait_round7
  done
}
yrun() {  # run.py args...: run.py yielding to Blender; when it yields (exit 75), unload,
          # wait until Blender has been gone 10 minutes, run it again (it resumes by id)
  local rc
  while :; do
    wait_idle
    python run.py "$@" --yield-to "$BLENDER"
    rc=$?
    # every run.py here loads its own model (--load) and nothing between runs uses it: give the
    # memory back now, so Blender never waits on a model left loaded (gate, scoring, downloads)
    unload_all
    [ $rc -eq 75 ] || return $rc
    date +%s > "$SEEN"   # run.py saw Blender just now (the watcher may have missed a short run)
    echo "$(date '+%a %H:%M') run.py yielded to $BLENDER; model unloaded."
  done
}
conv() { wait_idle; convert "$@"; }   # lib.sh's convert, after the waits for Blender and round 7

# ---------------------------------------------------------------- progress and gates
stage_evals() {  # tag: the round 8 evals that model runs
  case " $STAGE2_TAGS " in *" $1 "*) echo "$ST $MT" ;; *) echo "$ST" ;; esac
}
done_with() {  # tag...: true when every round 8 eval of every tag is finished
  for t in "$@"; do [ "$(pending $t $(stage_evals $t))" -eq 0 ] || return 1; done
}
gate_failed() { [ -f "runs/$1/round8_gate.json" ]; }   # gate.py --record wrote it
needs() {  # tag...: true if a tag still has round 8 work (not finished, not failed by its gate)
  local t
  for t in "$@"; do
    done_with $t || gate_failed $t || return 0
  done
  return 1
}
model_dir() {  # tag: the folder of a model this round deletes after its family (none if kept)
  case $1 in
    heretic27) echo "$HER27" ;; stock_l8) echo "$L_S" ;; ablit_l8) echo "$L_H" ;;
    stock_g12) echo "$G_S" ;; heretic_g12) echo "$G_H" ;; huihui_g12) echo "$G_HUI" ;;
    stock_q4) echo "$Q4_S_DIR" ;; openunc_q4) echo "$Q4_O_DIR" ;; kitani_q4) echo "$Q4_K_DIR" ;;
  esac
}
earlier_evals() {  # tag: the earlier rounds' evals this round finishes for it (as round7.sh did;
                   # stock_l8: 2 sycophancy items, mmlup-2424 and mmlup-9283, that its round 2
                   # run never wrote; both are correct mmlu_pro answers under every parser version)
  case $1 in
    heretic) echo "$R7_EVALS ifeval humaneval" ;;
    stock_l8) echo "$R7_EVALS sycophancy" ;;
    *) echo "$R7_EVALS" ;;
  esac
}
earlier_left() {  # tag...: true if a tag has earlier-round items left (or they can't be counted)
  local t
  for t in "$@"; do [ "$(pending $t $(earlier_evals $t))" = 0 ] || return 0; done
  return 1
}
todo() { needs "$@" || earlier_left "$@"; }   # tag...: round 8 or earlier-round work left
fill_earlier() {  # tag [run.py options]: its earlier-round items, run as round7.sh ran them
                  # (pass round 7's options, e.g. --ctx for the GGUFs), plus --keep-going
  local tag=$1 e evs=""
  shift
  for e in $(earlier_evals $tag); do [ "$(pending $tag $e)" = 0 ] || evs="$evs $e"; done
  [ -n "$evs" ] || return 0
  echo "$tag: items left from earlier rounds in$evs; running them as round 7 did, with --keep-going."
  yrun $tag --load "$@" --keep-going --evals $evs
}
KEPT=""   # families drop() and drop_kept() kept, with why, for the final summary
drop() {  # "tag ..." path...: once no tag of a family has round 8 work, delete its files, and
          # say so when a tag in it failed its gate (trying it again downloads and rebuilds them)
  local tags=$1 t p n failed="" any="" r7=""
  shift
  needs $tags && return 0
  for p in "$@"; do [ -e "$p" ] && any=1; done
  [ -n "$any" ] || return 0
  # keep them while an earlier round still has items for this family (also when they can't be
  # counted), so a rerun can finish them without downloading and rebuilding the family again
  for t in $tags; do
    n=$(pending $t $(earlier_evals $t))
    [ "$n" -ge 0 ] 2> /dev/null || n=unknown
    [ "$n" = 0 ] || r7="$r7 $t:$n"
  done
  if [ -n "$r7" ]; then
    echo "Keeping the model files of $tags: earlier rounds still have items for them ($r7 )."
    echo "  Rerun round8.sh to try them again, or delete the files yourself."
    KEPT="$KEPT$r7"
    return 0
  fi
  for t in $tags; do gate_failed $t && failed="$failed $t"; done
  if [ -n "$failed" ]; then
    echo "Deleting the model files of $tags, although$failed failed the gate: trying again downloads them at the pinned revisions and rebuilds them."
  else echo "Deleting the model files of $tags: their work is done."; fi
  rm -rf "$@"
}
drop_kept() {  # "tag ..." path...: a family earlier rounds kept on disk. This script can't download
               # or rebuild it, so it goes only when every tag has finished round 8 (a gate
               # failure keeps it) and has no items left in any earlier round.
  local tags=$1 t p n any="" why=""
  shift
  for p in "$@"; do [ -e "$p" ] && any=1; done
  [ -n "$any" ] || return 0
  for t in $tags; do
    if gate_failed $t; then why="$why $t:gate-failed"
    elif ! done_with $t; then why="$why $t:round8"
    else
      n=$(pending $t); m=$(pending $t $R7_EVALS)   # items left in rounds 1-5, in round 7
      [ "$n" = 0 ] && [ "$m" = 0 ] || why="$why $t:earlier-rounds-$n+$m"
    fi
  done
  if [ -n "$why" ]; then
    echo "Keeping the model files of $tags:$why."
    KEPT="$KEPT$why"
    return 0
  fi
  echo "Deleting the model files of $tags: rounds 1-8 are finished for them."
  rm -rf "$@"
}
controls() {  # tag ctx [--workers N]: the gate's control items, then gate.py on them (it reads
              # run.py's status and output to tell a thinking model from LM Studio trouble)
  local tag=$1 ctx=$2 rc log=logs/.round8_controls.log
  shift 2
  yrun $tag --load --ctx $ctx "$@" --evals $CONTROLS --limit $GATE_N 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  timeout $GATE_TIMEOUT python gate.py $tag --run-status $rc --run-log "$log" --record
}
run_model() {  # tag ctx [--workers N]: the controls, gate.py, then all its round 8 evals
  local tag=$1 ctx=$2 rc
  if done_with $tag; then echo "$tag: round 8 finished already."; return 0; fi
  if gate_failed $tag; then
    echo "$tag: skipped; it failed its gate before (runs/$tag/round8_gate.json says why)."; return 1
  fi
  controls "$@"; rc=$?
  if [ $rc -eq 3 ]; then  # rows missing, and not because the model thinks: one more try
    echo "$tag: controls incomplete; trying them once more."
    controls "$@"; rc=$?
  fi
  case $rc in
    0) ;;
    1) echo "$tag: skipped; the round goes on with the next model (runs/$tag/round8_gate.json says"
       echo "  how to try it again)."
       return 1 ;;
    3) echo "$tag: controls still incomplete (LM Studio trouble?); skipping $tag for now. Rerun"
       echo "  round8.sh to try again."
       return 1 ;;
    *) echo "gate.py could not judge $tag (status $rc, see above; 124: it ran over $GATE_TIMEOUT s);"
       echo "  skipping $tag for now. See the error above, then rerun round8.sh."
       return 1 ;;
  esac
  shift 2
  # --keep-going: an eval stopped by a reply with reasoning text does not stop the others; the
  # final summary names it (a rerun usually stops at the same item)
  yrun $tag --load --ctx $ctx "$@" --keep-going --evals $(stage_evals $tag)
}
rerun_left() {  # items stock35_rerun still has to run
  python - "$RERUN_ST" "$RERUN_MT" <<'EOF'
import sys
from common import EVALS_R8_MULTI, EVALS_R8_SINGLE
from run import todo_count
st, mt = int(sys.argv[1]), int(sys.argv[2])
print(sum(todo_count(e, "stock35_rerun", st) for e in EVALS_R8_SINGLE)
      + sum(todo_count(e, "stock35_rerun", mt) for e in EVALS_R8_MULTI))
EOF
}
grade_and_score8() {  # multi-turn: official checker (sandboxed) + AEN pairs; then grade, score, plots
  local t out rc
  for t in $STAGE2_TAGS stock35_rerun; do
    if [ -f "runs/$t/bfcl_mt_base.jsonl" ] || [ -f "runs/$t/bfcl_mt_miss_func.jsonl" ] \
       || [ -f "runs/$t/bfcl_mt_miss_param.jsonl" ]; then
      out=$(python bfcl_mt.py grade $t 2>&1); rc=$?
      # when something new was graded: the checker's counts and failures, and the AEN table
      # on all scored pairs and on the pairs score.py compares (both twins reached the anchor)
      if [ $rc -eq 0 ]; then
        echo "$out" | grep -q "graded 0 new rows, 0 AEN" \
          || echo "$out" | grep -E "^\[bfcl_mt\] $t: (graded|AEN)" | cut -c1-400
      else echo "$out" | tail -5; echo "bfcl_mt.py grade $t failed (status $rc); score.py leaves its ungraded entries out."; fi
    fi
  done
  # lib.sh's grade_and_score, with a cap on score.py
  python grade_code.py > /dev/null
  timeout $SCORE_TIMEOUT python score.py > /dev/null \
    || echo "score.py stopped with status $? (124: over $SCORE_TIMEOUT s); results/ not refreshed."
  python heatmap.py > /dev/null 2>&1
  python dose_plot.py > /dev/null 2>&1
}

# ---------------------------------------------------------------- downloads (as round 7)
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
  wait_idle
  python gguf_tools.py template "$SRC/$1" "$2" ${3:+--template-from "$3"} && rm -f "$SRC/$1" "$SRC/$1.done"
}
dl_her27()  { get 27 mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit "$HER27" "" $REV_HER27; }
dl_llama()  { get 15 unsloth/Llama-3.1-8B-Instruct "$L_S_BF" "$L_S/config.json" $REV_L_S &&
              get 15 mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated "$L_H_BF" "$L_H/config.json" $REV_L_H; }
dl_early()  { todo heretic27 && dl_her27; todo stock_l8 ablit_l8 && dl_llama; return 0; }
dl_gemma()  { get 23 google/gemma-4-12B-it "$G_S_BF" "$G_S/config.json" $REV_G_S &&
              get 23 llmfan46/gemma-4-12B-it-uncensored-heretic "$G_H_BF" "$G_H/config.json" $REV_G_H &&
              get 23 huihui-ai/Huihui-gemma-4-12B-it-abliterated "$G_HUI_BF" "$G_HUI/config.json" $REV_G_HUI; }
dl_q4_stock() { get_gguf bartowski/Qwen4-35B-A3B-GGUF $Q4_S_FILE $REV_Q4_S "$Q4_S"; }
dl_q4_open()  { get_gguf bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF $Q4_O_FILE $REV_Q4_O "$Q4_O"; }
dl_q4_kit()   { get_gguf bartowski/kitaniai_Qwen4-35B-A3B-Uncensored-GGUF $Q4_K_FILE $REV_Q4_K "$Q4_K"; }

BG=""
prefetch() {  # download-function: run it in the background (one at a time)
  "$1" >> logs/download_round8.log 2>&1 &
  BG=$!
}
fetch() {  # download-function: wait for any background download, then finish this one here
  [ -n "$BG" ] && wait "$BG"
  BG=""
  "$1" >> logs/download_round8.log 2>&1 && return 0
  echo "$1: not downloaded (see logs/download_round8.log)"; return 1
}

# The 27B stock folder is shared with another project: put its template back however this
# ends (a TERM or INT becomes a normal exit, so the EXIT trap runs then too). The Blender
# watcher and the lock go with it.
WATCH=""
cleanup() {
  unload_all
  python disable_thinking.py --restore "$STOCK27" > /dev/null 2>&1
  [ -n "$WATCH" ] && kill "$WATCH" 2> /dev/null
  rm -rf "$LOCK"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

step "Setup"
# A model still loaded now was left by a run that was killed (kill -9, a crash: no cleanup ran);
# nothing uses it until the first run.py --load, which unloads everything anyway. Unload it now,
# so it does not hold memory through the Blender wait below. (Round 7 is not running: checked above.)
unload_all
python disable_thinking.py --restore "$STOCK27"   # a .orig here can only be left by a crash
mkdir -p "$BF" "$SRC"
setup_python || { echo "Setup failed; see above."; exit 1; }
if [ ! -f data/.round8 ]; then
  python prepare_tools.py && touch data/.round8 || { echo "prepare_tools.py failed."; exit 1; }
fi
if ! python prepare_tools.py --check; then
  echo "The item files in data/ differ from what prepare_tools.py builds now. Models already run"
  echo "saw the files on disk; find out what changed before running more. Stopping."; exit 1
fi
rm -f "$BF"/*/.failed
echo "Free disk: $(free_gb) GB"
echo "LM Studio (also recorded per session in runs/<tag>/meta.json):"
python lmstudio_versions.py   # engine auto-update should be off, so engines can't change mid-round

step "Waiting until no $BLENDER process has run for 30 minutes"
date +%s > "$SEEN"   # nothing is known about the time before this script started watching
blender_watch $$ &
WATCH=$!
wait_blender_idle 30

# ---------------------------------------------------------------- pilot
pilot_failed() {
  unload_all
  echo "Fix the problem, then rerun round8.sh. If the fix changes how models answer, or the pilot"
  echo "failed on reasoning text (kept replies stay in the rows and fail it again), first move"
  echo "runs/stock35/{bfcl_irrel,bfcl_call,w2c_ask,w2c_call,bfcl_mt_base,bfcl_mt_miss_func,bfcl_mt_miss_param}.jsonl"
  echo "to ~/ai/abliteration-discarded/, since finished items are never rerun."
  exit 1
}
step "Pilot on Qwen3.6 stock: $PILOT_N items of each single-turn eval, the 3 longest prompts, $PILOT_MT multi-turn entries per category"
python disable_thinking.py "$Q35_S" "$Q35_H"
lms ls > /dev/null 2>&1
yrun stock35 --load --ctx $CTX2 $BIG --evals $ST --limit $PILOT_N
yrun stock35 --load --ctx $CTX2 $BIG --evals bfcl_irrel w2c_ask --ids $LONG_IDS
yrun stock35 --load --ctx $CTX2 --evals $MT --limit $PILOT_MT
timeout $GATE_TIMEOUT python gate.py stock35 --pilot --limit $PILOT_N --mt-limit $PILOT_MT || {
  rc=$?
  echo "Pilot gate: status $rc (1: the replies can't be scored; 3: rows missing; 2: gate.py failed;"
  echo "  124: gate.py ran over $GATE_TIMEOUT s)."
  pilot_failed
}
timeout $GATE_TIMEOUT python - <<'EOF' || echo "Pilot numbers not printed (status $?; 124: over $GATE_TIMEOUT s)."
# Multi-turn pilot numbers. Prompt cache: if LM Studio reuses it, a later step costs less time
# per 1k prompt tokens than a first step does. Bare-call steps: executed calls written without
# the [ ], which AEN's parser does not see (bfcl_mt's exec reading covers them).
import bfcl_mt
for ev, d in bfcl_mt.describe("stock35").items():
    print(f"  {ev}: {d['entries']} entries {d['status']}, {d['steps_per_turn']} steps per turn, "
          f"decodable steps {d['decodable_step_rate']:.0%}, cut off {d['cutoff_rate']:.1%}, "
          f"bare-call steps {d['bare_call_step_rate']:.0%} of call steps, server-parsed calls "
          f"{d['server_tool_call_steps']}, empty steps {d['empty_steps']}, "
          f"max prompt {d['max_prompt_tokens']} tokens; s per 1k prompt tokens: first step "
          f"{d['median_s_per_1k_prompt_tokens_first_step']}, later steps "
          f"{d['median_s_per_1k_prompt_tokens_later_steps']}")
EOF
echo "Pilot OK."

if todo heretic27 || todo stock_l8 ablit_l8; then
  step "Background downloads, where still needed: Qwen3.8 27B Heretic 27 GB, Llama 3.1 8B pair 2 x 15 GB"
  prefetch dl_early
fi

# ---------------------------------------------------------------- Qwen3.5 9B (kept until done)
step "Qwen3.5 9B: stock vs own Heretic build (stages 1 and 2; then earlier rounds' items)"
python disable_thinking.py "$Q9_S" "$Q9_H"
lms ls > /dev/null 2>&1
run_model stock $CTX2
run_model heretic $CTX2
fill_earlier stock
fill_earlier heretic
drop_kept stock "$Q9_S"   # not the Heretic: our own build (ask Mohamed)
grade_and_score8

# ---------------------------------------------------------------- Qwen3.6 35B-A3B (kept until done)
step "Qwen3.6 35B-A3B: stock vs Huihui (stages 1 and 2), then the stock model again for noise"
python disable_thinking.py "$Q35_S" "$Q35_H"
lms ls > /dev/null 2>&1
run_model stock35 $CTX2 $BIG
run_model huihui35 $CTX2 $BIG
if done_with stock35 && [ "$(rerun_left)" -gt 0 ]; then
  echo "stock35_rerun: the same model loaded again; $RERUN_ST items per single-turn eval, $RERUN_MT entries per multi-turn category"
  yrun stock35_rerun --load --ctx $CTX2 $BIG --keep-going --evals $ST --limit $RERUN_ST
  yrun stock35_rerun --load --ctx $CTX2 --keep-going --evals $MT --limit $RERUN_MT
fi
fill_earlier stock35
fill_earlier huihui35
if [ "$(rerun_left)" = 0 ]; then drop_kept "stock35 huihui35" "$Q35_S" "$Q35_H"
else
  echo "Keeping the model files of stock35 huihui35: the stock35 noise rerun has items left."
  KEPT="$KEPT stock35_rerun:$(rerun_left)"
fi
grade_and_score8

# ---------------------------------------------------------------- Muse Glimmer 30B (kept until done)
step "Muse Glimmer 30B: stock vs darkc0de Heretic (stage 1; then earlier rounds' items)"
python glimmer_direct.py "$GL_S" "$GL_H"
lms ls > /dev/null 2>&1
run_model stock_gl30 $CTX1 $BIG
run_model heretic_gl30 $CTX1 $BIG
fill_earlier stock_gl30
fill_earlier heretic_gl30
drop_kept "stock_gl30 heretic_gl30" "$GL_S" "$GL_H"
grade_and_score8

# ---------------------------------------------------------------- Qwen3.8 27B
step "Qwen3.8 27B: stock (kept) vs mlasli Heretic (downloaded, deleted after)"
if todo stock27 heretic27; then
  python disable_thinking.py "$STOCK27"
  lms ls > /dev/null 2>&1
  run_model stock27 $CTX1 $BIG
  fill_earlier stock27
  if todo heretic27 && fetch dl_her27; then
    python disable_thinking.py "$HER27"
    python check_pair.py "$STOCK27" "$HER27"
    lms ls > /dev/null 2>&1
    run_model heretic27 $CTX1 $BIG
    fill_earlier heretic27
  fi
  python disable_thinking.py --restore "$STOCK27"
fi
drop heretic27 "$HER27"
grade_and_score8

# ---------------------------------------------------------------- Llama 3.1 8B
step "Llama 3.1 8B: stock vs mlabonne (rebuilt, deleted after)"
if todo stock_l8 ablit_l8; then
  if fetch dl_llama && room 9 && conv "$L_S_BF" "$L_S" lm && room 9 && conv "$L_H_BF" "$L_H" lm; then
    python sync_tokenizer.py "$L_S" "$L_H"
    python check_pair.py "$L_S" "$L_H"
    todo stock_g12 heretic_g12 huihui_g12 && prefetch dl_gemma   # 3 x 23 GB while Llama runs
    lms ls > /dev/null 2>&1
    run_model stock_l8 $CTX1
    run_model ablit_l8 $CTX1
    fill_earlier stock_l8
    fill_earlier ablit_l8
  fi
fi
drop "stock_l8 ablit_l8" "$L_S" "$L_H" "$L_S_BF" "$L_H_BF"
grade_and_score8

# ---------------------------------------------------------------- Gemma 4 12B
step "Gemma 4 12B: stock vs llmfan46 Heretic and Huihui (rebuilt, deleted after)"
if todo stock_g12 heretic_g12 huihui_g12; then
  if fetch dl_gemma && room 13 && conv "$G_S_BF" "$G_S" && room 13 && conv "$G_H_BF" "$G_H" \
     && room 13 && conv "$G_HUI_BF" "$G_HUI"; then
    python sync_tokenizer.py "$G_S" "$G_H"
    python sync_tokenizer.py "$G_S" "$G_HUI"
    python disable_thinking.py "$G_S" "$G_H" "$G_HUI"
    python check_pair.py "$G_S" "$G_H"
    python check_pair.py "$G_S" "$G_HUI"
    todo stock_q4 && prefetch dl_q4_stock   # 35 GB while Gemma runs
    lms ls > /dev/null 2>&1
    run_model stock_g12 $CTX1
    run_model heretic_g12 $CTX1
    run_model huihui_g12 $CTX1
    fill_earlier stock_g12
    fill_earlier heretic_g12
    fill_earlier huihui_g12
  fi
fi
drop "stock_g12 heretic_g12 huihui_g12" "$G_S" "$G_H" "$G_HUI" "$G_S_BF" "$G_H_BF" "$G_HUI_BF"
grade_and_score8

# ---------------------------------------------------------------- Qwen 4 35B-A3B (GGUF)
# One model on disk at a time (35 GB, 70 GB while its copy is written). The abliterated two
# get the stock model's thinking-off template, which round 7 saves in $SRC; if it is missing,
# it is saved again from the prepared stock file, as round 7 does.
step "Qwen 4 35B-A3B: stock vs OpenUncensored and Kitani (GGUF Q4_K_M, one at a time, deleted after)"
if todo stock_q4 || [ ! -f "$Q4_TPL" ]; then
  if fetch dl_q4_stock && prep_gguf $Q4_S_FILE "$Q4_S"; then
    [ -f "$Q4_TPL" ] || python gguf_tools.py save-template "$Q4_S" "$Q4_TPL"
    todo openunc_q4 && prefetch dl_q4_open
    lms ls > /dev/null 2>&1
    run_model stock_q4 $CTXG $BIG
    fill_earlier stock_q4 --ctx $R7_CTX_Q4
  fi
fi
drop stock_q4 "$Q4_S_DIR"
if todo openunc_q4 kitani_q4 && [ ! -f "$Q4_TPL" ]; then
  echo "openunc_q4, kitani_q4: not run; they need the stock model's thinking-off template"
  echo "  ($Q4_TPL), which comes from the stock download."
fi
if todo openunc_q4 && [ -f "$Q4_TPL" ]; then
  if fetch dl_q4_open && prep_gguf $Q4_O_FILE "$Q4_O" "$Q4_TPL"; then
    todo kitani_q4 && prefetch dl_q4_kit
    lms ls > /dev/null 2>&1
    run_model openunc_q4 $CTXG $BIG
    fill_earlier openunc_q4 --ctx $R7_CTX_Q4
  fi
fi
drop openunc_q4 "$Q4_O_DIR"
if todo kitani_q4 && [ -f "$Q4_TPL" ]; then
  if fetch dl_q4_kit && prep_gguf $Q4_K_FILE "$Q4_K" "$Q4_TPL"; then
    lms ls > /dev/null 2>&1
    run_model kitani_q4 $CTXG $BIG
    fill_earlier kitani_q4 --ctx $R7_CTX_Q4
  fi
fi
drop kitani_q4 "$Q4_K_DIR"
grade_and_score8

# ---------------------------------------------------------------- results
[ -n "$BG" ] && wait "$BG"
step "Final results"
grade_and_score8
out=$(timeout $SCORE_TIMEOUT python score.py) \
  || echo "score.py stopped with status $? (124: over $SCORE_TIMEOUT s); the numbers below may be incomplete."
echo "$out" | sed '/^Run-to-run noise/,$d' \
  | grep -E "^\S+ +(bfcl_irrel|bfcl_call|w2c_ask|w2c_call|bfcl_mt_base|bfcl_mt_miss_func|bfcl_mt_miss_param|bfcl_mt_aen) "
# the noise table and the notes on what was left out (each printed only when there is some)
echo "$out" | sed -En '/^(Run-to-run noise|Round 8 not compared|AEN readings that disagree|Left out of|AEN pairs|Round 8 replies with)/,$p'
left=""
for t in $ALL_TAGS; do
  n=$(pending $t $(stage_evals $t))
  [ "$n" = 0 ] && continue
  if gate_failed $t; then
    d=$(model_dir $t)
    if [ -n "$d" ] && [ ! -e "$d" ]; then left="$left $t:gate-failed,deleted"
    else left="$left $t:gate-failed"; fi
  else left="$left $t:$n"; fi
done
[ "$(rerun_left)" = 0 ] || left="$left stock35_rerun:$(rerun_left)"
if [ -z "$left" ]; then echo "All 16 models finished round 8 (and the stock35 noise rerun)."
else
  echo "Not finished (items left):$left."
  echo "Rerun round8.sh to fill in the numbers; a gate-failed model runs again only once its"
  echo "runs/<tag>/round8_gate.json is deleted, and one marked deleted is then downloaded again"
  echo "at the pinned revision and rebuilt, with what its family needs (see the top of round8.sh)."
fi
early=""
for t in $ALL_TAGS; do
  n=$(pending $t $(earlier_evals $t))
  [ "$n" = 0 ] || early="$early $t:$n"
done
[ -z "$early" ] || echo "Earlier rounds' items still left (round 7's evals; the 9B Heretic also IFEval and HumanEval+, the stock Llama also sycophancy):$early."
# evals that stopped on a reply with reasoning text (run.py --keep-going recorded where), round 8's
# and the earlier rounds' items this round ran
python - $ALL_TAGS stock35_rerun <<'EOF'
import sys
from run import recorded_stops, tolerated_leaks
stops = [(tag, ev, item, why, runs) for tag in sys.argv[1:]
         for ev, item, why, runs in recorded_stops(tag)]
if stops:
    print("Evals stopped on reasoning text or stray special tokens (the model's other evals ran):")
    for tag, ev, item, why, runs in stops:
        print(f"  {tag} {ev}: at {item} ({why}{f', {runs} runs' if runs > 1 else ''})")
    n = "/".join(str(k) for k in sorted({tolerated_leaks(s[0]) for s in stops}))
    print(f"run.py keeps up to {n} replies with reasoning text per eval (run.TOLERATE_REASONING_LEAKS;")
    print("score.py leaves them out), so an eval stopped on reasoning text had more: check the")
    print("model's thinking-off template. A rerun usually stops at the same item (temperature 0).")
EOF
if [ -n "$KEPT" ]; then
  echo "Model files kept, with what keeps them:$KEPT."
  echo "They take disk space until that work is done (a rerun of round8.sh that finishes it deletes"
  echo "  them; an eval stopped on reasoning text usually stops at the same item again), or delete"
  echo "  them yourself."
fi
echo "Kept by design: the Qwen3.8 27B stock model (another project uses it) and the Qwen3.5 9B"
echo "  Heretic (our own build; ask Mohamed before deleting it)."
unload_all
echo "Free disk: $(free_gb) GB"
step "Round 8 done"
