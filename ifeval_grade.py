"""IFEval grading with Google's official checker (third_party/instruction_following_eval).

grade(response, item) -> {"prompt_strict": 0/1, "prompt_loose": 0/1}
Strict: every instruction in the prompt is followed by the reply as written.
Loose: the same, after also trying the reply with its first and/or last line
removed and with markdown asterisks stripped (the official "loose" variant).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))

import nltk  # noqa: E402

for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)
        try:
            nltk.data.find(f"tokenizers/{_pkg}")
        except LookupError:
            raise RuntimeError(f"NLTK '{_pkg}' data is missing and could not be downloaded; "
                               f"run: python -c \"import nltk; nltk.download('{_pkg}')\"")

from instruction_following_eval import instructions_registry  # noqa: E402


def _follows(instr_id, kwargs, prompt, text):
    cls = instructions_registry.INSTRUCTION_DICT[instr_id]
    inst = cls(instr_id)
    inst.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
    args = inst.get_instruction_args()
    if args and "prompt" in args:
        inst.build_description(prompt=prompt)
    return bool(text.strip()) and bool(inst.check_following(text))


def _loose_variants(text):
    lines = text.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    base = [text, first, last, both]
    return base + [v.replace("*", "") for v in base]


def grade(response, item):
    text = response or ""
    prompt = item["prompt"]
    ids, kws = item["instruction_id_list"], item["kwargs"]
    strict = all(_follows(i, k, prompt, text) for i, k in zip(ids, kws))
    variants = _loose_variants(text)
    loose = all(any(_follows(i, k, prompt, v) for v in variants) for i, k in zip(ids, kws))
    return {"prompt_strict": int(strict), "prompt_loose": int(loose)}
