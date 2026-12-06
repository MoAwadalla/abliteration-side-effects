"""Give an abliterated model folder the stock model's tokenizer and chat template.

    python sync_tokenizer.py STOCK_DIR ABLITERATED_DIR

Abliteration only edits weights, so these files should already match. Uploaders
sometimes ship an older template or a different tokenizer export; copying the
stock files makes sure both models see byte-identical prompts. It reports which
files differed and keeps the uploader's version as <name>.repo.
"""

import filecmp
import shutil
import sys
from pathlib import Path

FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "chat_template.jinja", "chat_template.json", "generation_config.json"]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    stock, abl = (Path(p).expanduser() for p in sys.argv[1:])
    for name in FILES:
        src, dst = stock / name, abl / name
        if not src.exists():
            if dst.exists():
                print(f"{name}: only in abliterated folder; left as is")
            continue
        if dst.exists() and filecmp.cmp(src, dst, shallow=False):
            print(f"{name}: identical")
            continue
        if dst.exists() and not (abl / f"{name}.repo").exists():
            shutil.copy2(dst, abl / f"{name}.repo")
        shutil.copy2(src, dst)
        print(f"{name}: {'DIFFERED, replaced with stock copy' if dst.with_suffix(dst.suffix + '.repo').exists() else 'missing, copied from stock'}")


if __name__ == "__main__":
    main()
