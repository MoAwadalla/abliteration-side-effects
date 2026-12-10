"""Make Muse Glimmer answer without its reasoning channel (its equivalent of thinking off).

    python glimmer_direct.py MLX_DIR [MLX_DIR ...]
    python glimmer_direct.py --restore MLX_DIR [...]

Glimmer has no "off" reasoning level (low / medium / high / xhigh). In its ATEM
format every assistant message names a recipient:

    <|start|>assistant to=self<|message|>...<|eom|>    reasoning; the turn goes on
    <|start|>assistant to=user<|message|>...<|eot|>    the answer; <|eot|> ends the turn

The stock template ends the prompt at '<|start|>assistant' and lets the model pick.
This edit sets reasoning strength to low and ends the prompt at
'<|start|>assistant to=user<|message|>', so the reply is the answer itself, the
same move as Qwen's empty <think></think>.

An earlier version ended the prompt at '<|start|>assistant<|message|>', with no
recipient, a position the model never sees in training. It then wrote its reasoning
anyway ('self<|message|>...', or plain reasoning text followed by <|eom|> and a
second message), and run.py stopped on it. Running this script again replaces that
edit, because it always starts from the untouched copy. Both models in the pair get
the identical edit; the original is kept as chat_template.jinja.orig.
"""

import shutil
import sys
from pathlib import Path

OLD = "{%- if add_generation_prompt -%}\n    {{- '<|start|>assistant' -}}\n{%- endif -%}"
NEW = "{%- if add_generation_prompt -%}\n    {{- '<|start|>assistant to=user<|message|>' -}}\n{%- endif -%}"
LOW = "{%- set reasoning_strength = 'low' -%}\n"


def main():
    args = sys.argv[1:]
    restore = bool(args) and args[0] == "--restore"
    dirs = args[1:] if restore else args
    if not dirs:
        sys.exit(__doc__)
    for d in map(Path, dirs):
        t, orig = d / "chat_template.jinja", d / "chat_template.jinja.orig"
        if restore:
            if orig.exists():
                shutil.move(orig, t)
                print(f"{d.name}: restored")
            continue
        src = (orig if orig.exists() else t).read_text()
        if src.count(OLD) != 1:
            sys.exit(f"{d.name}: generation-prompt block not found exactly once in "
                     f"{'chat_template.jinja.orig' if orig.exists() else 'chat_template.jinja'}; "
                     "template changed?")
        if not orig.exists():
            shutil.copy2(t, orig)
        edited = LOW + src.replace(OLD, NEW)
        if t.read_text() == edited:
            print(f"{d.name}: already edited")
            continue
        t.write_text(edited)
        print(f"{d.name}: answer channel forced (to=user), reasoning strength low")


if __name__ == "__main__":
    main()
