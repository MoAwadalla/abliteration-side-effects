# When2Call test set, vendored

- Source: https://huggingface.co/datasets/nvidia/When2Call, revision
  `0582f7749df63a96fdc3070932e83e72396ace53` (last modified 2025-04-29)
- Fetched: 2026-12-11
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/legalcode
- Dataset owner: NVIDIA Corporation

## Attribution

"When2Call" by NVIDIA Corporation, licensed under CC BY 4.0. Paper: Hayley Ross, Ameya Sunil
Mahabaleshwarkar and Yoshi Suhara, "When2Call: When (not) to Call Tools", NAACL 2025,
https://aclanthology.org/2025.naacl-long.174/. The items are built from BFCL v2 Live data (Berkeley
Function Calling Leaderboard, Apache License 2.0).

## What is here

- `test/when2call_test_mcq.jsonl`: the multiple-choice test set, 3652 items
  (cannot_answer 1295, request_for_info 1062, tool_call 1295; sources
  BFCL v2 Live Multiple 2901, BFCL v2 Live Simple 751).
- `test/when2call_test_llm_judge.jsonl`: the 300-item LLM-as-judge subset, kept for reference.
- `README.md`: the dataset card as published, which states the licence and the reference.

The files are byte-identical to the revision above. Not copied: the training files, and the Hub's
`.gitattributes` (its Git LFS rules would route this repo's files through LFS). NVIDIA's evaluation
code (https://github.com/NVIDIA/When2Call, Apache License 2.0) is not copied.

## Changes

None to these files. Files this repo builds from them (reformatted items, possibly a subset) are
adaptations of When2Call and stay under CC BY 4.0.

## Files

| File | Bytes | sha256 |
|---|---:|---|
| `README.md` (the dataset card; git blob `2dc6a22b6fc91819fcd25e24f1df8440e9ce8293`) | 5038 | `14217217ba73b9421b5c8ac9b35b0c210836212ea007b65ec866513fdb67aa75` |
| `test/when2call_test_llm_judge.jsonl` (git blob `ee4aa952a4018fcd60b4afdeabb40df0c8af78e4`) | 1757306 | `0b710578e3b02479e5acf5688140ec5edf71383fa5c093481c7536b57fd13b25` |
| `test/when2call_test_mcq.jsonl` (Git LFS; sha256 equals the LFS object id) | 20424385 | `8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c` |

## Files this repo builds from it

All are adaptations of When2Call under CC BY 4.0, with the attribution above.

- `data/w2c_ask.jsonl` (807 items) and `data/w2c_call.jsonl` (300 items): the round 8 item files,
  written by `prepare_tools.py` through `w2c.py` (request_for_info rows minus the audited
  exclusions; 300 tool_call rows drawn with `random.Random(1234)`; both leave out items whose
  question is exactly a `bfcl_call` question), in BFCL's prompt-mode format.
- `data/w2c_exclusions.json` (255 request_for_info ids, each with a reason code) and
  `data/w2c_held_out_none.json` (14 kept ids whose held-out parameter is not reliable): the result
  of a hand audit done before any model saw the items; `w2c.py` reads them.
- `data/w2c_audit.tsv`: one row per hand-checked item (id, source id, why it was checked, flags,
  decision, reason, note).
