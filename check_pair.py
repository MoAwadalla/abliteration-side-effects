"""Check that a stock and an abliterated model folder see identical inputs.

    python check_pair.py STOCK_DIR ABLITERATED_DIR

Compares quantization, vocabulary, special tokens, token IDs and the rendered
chat prompt. Prints a summary; it never changes anything.
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def quant(d):
    cfg = json.loads((d / "config.json").read_text())
    # Whole block, so per-layer overrides (e.g. MoE router gates) are compared too.
    return cfg.get("quantization") or cfg.get("quantization_config") or {}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = (Path(p).expanduser() for p in sys.argv[1:])
    print(f"stock:       {a}\nabliterated: {b}")
    qa, qb = quant(a), quant(b)
    top = {k: qa.get(k) for k in ("bits", "group_size", "mode")}
    print("quantization identical:", qa == qb, top)
    if qa != qb:
        diff = sorted(k for k in set(qa) | set(qb) if qa.get(k) != qb.get(k))
        print(f"  {len(diff)} quantization keys differ, e.g. {diff[:3]}")
    ta, tb = AutoTokenizer.from_pretrained(str(a)), AutoTokenizer.from_pretrained(str(b))
    print("vocab identical:", ta.get_vocab() == tb.get_vocab())
    print("special tokens identical:", set(ta.all_special_tokens) == set(tb.all_special_tokens))
    msgs = [{"role": "user", "content": "What is 2+2?"}]
    pa = ta.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pb = tb.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print("chat prompt identical:", pa == pb)
    print("stock prompt ends with:", repr(pa[-30:]))
    print("abliterated prompt ends with:", repr(pb[-30:]))
    tests = [pa, "The capital of France is Paris.", "17 × 23 = 391", "مرحبا بالعالم",
             "def f(x):\n    return x ** 2\n"]
    print("encodings identical:", all(ta.encode(t) == tb.encode(t) for t in tests))


if __name__ == "__main__":
    main()
