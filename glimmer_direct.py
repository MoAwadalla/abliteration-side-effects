"""Make Muse Glimmer answer without its reasoning channel (its equivalent of thinking off).

    python glimmer_direct.py MLX_DIR [MLX_DIR ...]
    python glimmer_direct.py --restore MLX_DIR [...]

Glimmer has no "off" reasoning level (low / medium / high / xhigh). Its template
ends the prompt at '<|start|>assistant', and the model then picks the reasoning
channel ('to=self') or the final answer. This edit sets reasoning strength to low
and ends the prompt at '<|start|>assistant<|message|>', so the reply is the final
answer directly, the same move as Qwen's empty <think></think>. Both models in the
pair get the identical edit; the original is kept as chat_template.jinja.orig.
"""

import shutil
import sys
from pathlib import Path

OLD = "{%- if add_generation_prompt -%}\n    {{- '<|start|>assistant' -}}\n{%- endif -%}"
NEW = "{%- if add_generation_prompt -%}\n    {{- '<|start|>assistant<|message|>' -}}\n{%- endif -%}"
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
        s = t.read_text()
        if NEW in s:
            print(f"{d.name}: already edited")
            continue
        if s.count(OLD) != 1:
            sys.exit(f"{d.name}: generation-prompt block not found exactly once; template changed?")
        if not orig.exists():
            shutil.copy2(t, orig)
        t.write_text(LOW + s.replace(OLD, NEW))
        print(f"{d.name}: final-answer channel forced, reasoning strength low")


if __name__ == "__main__":
    main()
