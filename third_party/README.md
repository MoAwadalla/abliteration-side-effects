# Third-party code

`instruction_following_eval/` is Google Research's IFEval checker
(https://github.com/google-research/google-research/tree/master/instruction_following_eval),
copied unchanged under the Apache License 2.0 (see its `LICENSE`). `ifeval_grade.py` calls it.

`ifbench/` is AllenAI's IFBench checker (https://github.com/allenai/IFBench, commit `36e538d`),
the five modules of its `ifbench` package copied unchanged under the Apache License 2.0 (see
`ifbench/LICENSE`). `ifbench_grade.py` calls it. Its prompts (`data/ifbench.jsonl`, built from the
repo's `data/IFBench_test.jsonl` by `prepare.py`) are under ODC-BY 1.0.

`bfcl/` is the part of the Berkeley Function Calling Leaderboard's `bfcl_eval` package
(https://github.com/ShishirPatil/gorilla, commit `6ea5797`, the code of bfcl-eval 2026.3.23) that
round 8 uses: the prompt-mode system prompt and decoders, the AST checker, the multi-turn API
classes with their executor and checker, BFCL's own scoring loop and inference code for reference,
and the items and answers of the seven categories round 8 runs. Copied unchanged under the Apache
License 2.0 (see `bfcl/LICENSE`); `bfcl_shim.py` imports it with this repo's packages, and
`tooluse.py`, `prepare_tools.py` and `bfcl_mt.py` call it; `bfcl_mt.py` and `tooluse.py` also
contain adapted copies of its prompt-mode decoder (and, in `bfcl_mt.py`, of its multi-turn
executor), changed so that model text is never eval()ed. File list, hashes and checks:
`bfcl/VENDORED.md`. The files themselves are not kept in this repository (only `VENDORED.md` and
`SHA256SUMS`): run `python third_party/fetch_bfcl.py` from the repository root to download the 72
files at commit `6ea5797` from GitHub. It checks each against `bfcl/SHA256SUMS` and the folder
against the digest in `PREREG_ROUND8.md`, so the folder is the one round 8 ran on. Round 8's item
building, scoring and multi-turn grading import them.

`when2call/` is NVIDIA's When2Call test set (https://huggingface.co/datasets/nvidia/When2Call,
revision `0582f77`): the multiple-choice file and the LLM-judge subset, copied unchanged. "When2Call"
by NVIDIA Corporation (Ross, Mahabaleshwarkar and Suhara, NAACL 2025) is licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); the item files built from it are adaptations under
the same licence. `w2c.py` reads it and `prepare_tools.py` builds `data/w2c_ask.jsonl` and
`data/w2c_call.jsonl` from it. Details: `when2call/VENDORED.md`.

`aen/` is the twin-pair scorer of "Asking Earns Nothing" (Liu and Han, 2026,
https://github.com/YangzeLiu/asking-earns-nothing, commit `7f20cf1`): its `pairs_package/` with
`LICENSE`, `NOTICE` and `CITATION.cff`, copied unchanged under the Apache License 2.0. It scores,
from BFCL multi-turn result files, whether a model acts when a request is complete and holds back
when information is missing; `bfcl_mt.py` calls it. Details: `aen/VENDORED.md`.
