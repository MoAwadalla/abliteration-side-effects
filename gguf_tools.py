"""GGUF helpers for the Qwen 4 pair (LM Studio's llama.cpp engine).

    python gguf_tools.py template SRC.gguf DST.gguf [--template-from OTHER.gguf|OTHER.jinja]
        Write DST as a copy of SRC whose chat template has thinking turned off.
        With --template-from, use OTHER's template instead of SRC's, so an
        abliterated model gets the stock model's exact template (the GGUF version
        of sync_tokenizer.py). The thinking-off lines are added only if missing.

    python gguf_tools.py save-template SRC.gguf OUT.jinja
        Save SRC's chat template, so the stock GGUF can be deleted before the
        abliterated ones are prepared with --template-from OUT.jinja.

    python gguf_tools.py check STOCK.gguf ABLITERATED.gguf
        Confirm both files share the chat template, vocabulary, special tokens,
        architecture settings, and every tensor's name, shape and quant type.
"""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from gguf import GGUFReader

THINKING_OFF = '{%- set enable_thinking = false %}{%- set reasoning_effort = "off" %}\n'
TEMPLATE_KEY = "tokenizer.chat_template"


def field_value(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    try:
        return f.contents()
    except AttributeError:  # older gguf-py
        if len(f.data) == 1:
            v = f.parts[f.data[0]]
            return bytes(v).decode() if v.dtype.kind == "u" and v.itemsize == 1 else v.tolist()
        return [bytes(f.parts[i]).decode(errors="replace") for i in f.data]


def template_of(path):
    """The chat template in a GGUF file, or the text of a template saved by save-template."""
    if str(path).endswith(".jinja"):
        t = Path(path).read_text(encoding="utf-8")
    else:
        t = field_value(GGUFReader(path), TEMPLATE_KEY)
    if not t:
        sys.exit(f"{path}: no chat template in the file")
    return t


def cmd_save_template(src, out):
    tpl = template_of(src)
    Path(out).write_text(tpl, encoding="utf-8")
    print(f"wrote {out} (template sha256 {hashlib.sha256(tpl.encode()).hexdigest()[:12]})")


def cmd_template(src, dst, template_from=None):
    dst = Path(dst)
    tpl = template_of(template_from or src)
    if "enable_thinking = false" not in tpl:
        tpl = THINKING_OFF + tpl
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8") as f:
        f.write(tpl)
    tmp = dst.with_suffix(".partial")
    res = subprocess.run(["gguf-new-metadata", "--force", "--chat-template-file", f.name,
                          str(src), str(tmp)])
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        sys.exit("gguf-new-metadata failed")
    tmp.rename(dst)
    print(f"wrote {dst} (template sha256 {hashlib.sha256(tpl.encode()).hexdigest()[:12]})")


def cmd_check(a, b):
    ra, rb = GGUFReader(a), GGUFReader(b)
    ok = True

    def same(label, x, y):
        nonlocal ok
        ok &= x == y
        print(f"{label}: {'identical' if x == y else 'DIFFERENT'}")

    same("chat template", field_value(ra, TEMPLATE_KEY), field_value(rb, TEMPLATE_KEY))
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"]:
        va, vb = field_value(ra, key), field_value(rb, key)
        same(key, hashlib.sha256(repr(va).encode()).hexdigest(),
             hashlib.sha256(repr(vb).encode()).hexdigest())
    ids = sorted(k for k in ra.fields if k.startswith("tokenizer.ggml.") and k.endswith("_token_id"))
    same("special token ids", {k: field_value(ra, k) for k in ids}, {k: field_value(rb, k) for k in ids})
    arch = field_value(ra, "general.architecture")
    hp = sorted(k for k in ra.fields if k.startswith(f"{arch}."))
    same(f"{arch} settings ({len(hp)} keys)", {k: field_value(ra, k) for k in hp},
         {k: field_value(rb, k) for k in hp})
    ta = [(t.name, t.tensor_type.name, tuple(int(d) for d in t.shape)) for t in ra.tensors]
    tb = [(t.name, t.tensor_type.name, tuple(int(d) for d in t.shape)) for t in rb.tensors]
    same(f"tensor names, shapes and quant types ({len(ta)} tensors)", ta, tb)
    print("PAIR OK" if ok else "PAIR MISMATCH: see DIFFERENT lines above")


def main():
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == "template":
        tf = args[args.index("--template-from") + 1] if "--template-from" in args else None
        cmd_template(args[1], args[2], tf)
    elif len(args) == 3 and args[0] == "save-template":
        cmd_save_template(args[1], args[2])
    elif len(args) == 3 and args[0] == "check":
        cmd_check(args[1], args[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
