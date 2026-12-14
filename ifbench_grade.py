"""IFBench grading with AllenAI's checker (third_party/ifbench, vendored at commit 36e538d).

grade(response, item) -> {"prompt_strict": 0/1, "prompt_loose": 0/1}
The protocol of upstream's evaluation_lib.py, as in ifeval_grade.py: None kwargs are
dropped, each instruction is built once, then checked against the reply as written
(strict) and against 8 variants (loose): the reply with its first line, last line or
both removed, each with and without markdown asterisks. A prompt passes when every
instruction does. A checker that raises on a reply counts that instruction as not
followed (upstream's script would stop) and prints a warning.

Deterministic: Python's random is seeded before each instruction is built and langdetect gets
DetectorFactory.seed = 0, as in ifeval_grade.py.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))

# Importing ifbench checks for its NLTK data (punkt, punkt_tab, stopwords,
# averaged_perceptron_tagger_eng) and downloads any that is missing; lib.sh's
# setup_python fetches them into ~/nltk_data beforehand.
from ifbench import instructions_registry  # noqa: E402
from langdetect import DetectorFactory  # noqa: E402

DetectorFactory.seed = 0


def _instruction(instr_id, kwargs, prompt):
    inst = instructions_registry.INSTRUCTION_DICT[instr_id](instr_id)
    random.seed(0)
    inst.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
    args = inst.get_instruction_args()
    if args and "prompt" in args:
        inst.build_description(prompt=prompt)
    return inst


def _follows(inst, text):
    if not text.strip():
        return False
    try:
        return bool(inst.check_following(text))
    except Exception as e:  # noqa: BLE001 - a checker crash means "not followed"
        print(f"ifbench_grade: {inst.id} raised {type(e).__name__}: {e}", file=sys.stderr)
        return False


def _loose_variants(text):
    lines = text.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    base = [text, first, last, both]
    return base + [v.replace("*", "") for v in base]


def grade(response, item):
    text = response or ""
    variants = _loose_variants(text)
    strict = loose = True
    for instr_id, kwargs in zip(item["instruction_id_list"], item["kwargs"]):
        inst = _instruction(instr_id, kwargs, item["prompt"])
        strict = strict and _follows(inst, text)
        loose = loose and any(_follows(inst, v) for v in variants)
    return {"prompt_strict": int(strict), "prompt_loose": int(loose)}
