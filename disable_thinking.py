"""Turn Qwen thinking mode off in a model folder's chat template, or put it back.

    python disable_thinking.py DIR [DIR ...]            # prepend enable_thinking=false
    python disable_thinking.py --restore DIR [DIR ...]  # restore the saved original

Handles templates stored in chat_template.jinja or in tokenizer_config.json.
Safe to run twice: it skips folders that are already edited.
"""

import json
import shutil
import sys
from pathlib import Path

LINE = "{%- set enable_thinking = false %}\n"


def edit(d):
    jinja, tok = d / "chat_template.jinja", d / "tokenizer_config.json"
    if jinja.exists():
        text = jinja.read_text()
        if text.startswith(LINE):
            return "already off (chat_template.jinja)"
        if not (d / "chat_template.jinja.orig").exists():
            shutil.copy2(jinja, d / "chat_template.jinja.orig")
        jinja.write_text(LINE + text)
        return "thinking off (chat_template.jinja)"
    if tok.exists():
        cfg = json.loads(tok.read_text())
        tmpl = cfg.get("chat_template")
        if isinstance(tmpl, str):
            if tmpl.startswith(LINE):
                return "already off (tokenizer_config.json)"
            if not (d / "tokenizer_config.json.orig").exists():
                shutil.copy2(tok, d / "tokenizer_config.json.orig")
            cfg["chat_template"] = LINE + tmpl
            tok.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
            return "thinking off (tokenizer_config.json)"
    return "WARNING: no chat template found, thinking NOT disabled"


def restore(d):
    done = []
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        orig = d / f"{name}.orig"
        if orig.exists():
            shutil.move(orig, d / name)
            done.append(name)
    return "restored " + ", ".join(done) if done else "nothing to restore"


def main():
    args = sys.argv[1:]
    do = edit
    if args and args[0] == "--restore":
        do, args = restore, args[1:]
    if not args:
        sys.exit(__doc__)
    for a in args:
        d = Path(a).expanduser()
        print(f"{d.name}: {do(d) if d.is_dir() else 'WARNING: folder not found'}")


if __name__ == "__main__":
    main()
