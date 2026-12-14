# Shared helpers for the round scripts (sourced, not run).

LM="$HOME/.lmstudio/models/local"
BF="$HOME/ai/models/bf16"
export PYTHONUNBUFFERED=1
# Colima (headless Docker): point the Docker SDK used by SWE-bench at its socket
[ -S "$HOME/.colima/default/docker.sock" ] && export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"

step() { echo; echo "=== $(date '+%a %H:%M') $*"; }
free_gb() { df -g "$HOME" | awk 'NR==2 {print $4}'; }

dl() {  # repo src [done-if-this-exists] [revision]: full download into src unless already there
  [ -n "$3" ] && [ -e "$3" ] && return 0
  [ -f "$2/.done" ] && return 0
  if hf download "$1" --local-dir "$2" ${4:+--revision "$4"}; then touch "$2/.done"; else touch "$2/.failed"; fi
}
ready() {  # src [done-if-this-exists]: wait for a background download
  while :; do
    { [ -n "$2" ] && [ -e "$2" ]; } || [ -f "$1/.done" ] && return 0
    [ -f "$1/.failed" ] && { echo "Download failed: $1"; return 1; }
    sleep 30
  done
}
convert() {  # src dst [vlm|lm] [keep]: MLX 8-bit; drops src unless "keep"
  [ -f "$2/config.json" ] && return 0
  lms unload --all > /dev/null 2>&1
  echo "Converting $(basename "$1") -> $(basename "$2")"
  rm -rf "$2"
  if [ "${3:-vlm}" = lm ]; then
    python -m mlx_lm convert --hf-path "$1" --mlx-path "$2" -q --q-bits 8 --q-group-size 64
  else
    python -m mlx_vlm convert --hf-path "$1" --mlx-path "$2" -q --q-bits 8 --q-group-size 64
  fi || { echo "Conversion failed: $1"; rm -rf "$2"; return 1; }
  [ "$4" = keep ] || rm -rf "$1"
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

setup_python() {  # deps, NLTK data, new item sets, and a sandbox check for code grading
  pip install -q -r requirements.txt || return 1
  # punkt for IFEval; IFBench also needs stopwords and the POS tagger (into ~/nltk_data,
  # so its import never downloads into third_party/ifbench/.nltk_data)
  python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng')]" || return 1
  if [ ! -f data/.round4 ]; then
    python prepare.py --n 300 --only ifeval humaneval && touch data/.round4 || return 1
  fi
  python grade_code.py --self-test || return 1
}
grade_and_score() {  # grade any new HumanEval+ replies, rescore, redraw
  python grade_code.py > /dev/null
  python score.py > /dev/null
  python heatmap.py > /dev/null 2>&1
  python dose_plot.py > /dev/null 2>&1
}
