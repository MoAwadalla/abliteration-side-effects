# Asking Earns Nothing: twin-pair scorer, vendored

- Source: https://github.com/YangzeLiu/asking-earns-nothing, commit
  `7f20cf1bdc37fc8d3954ef8488b80ef8bf8c9c02` (2026-10-08, "Add arXiv identifier")
- Paper: Yangze Liu and Zhongyi Han, "Asking Earns Nothing: Scoring the Decision to Act in BFCL
  Multi-Turn", 2026, arXiv:2610.04429 (https://arxiv.org/abs/2610.04429)
- Fetched: 2026-12-11
- Licence: Apache License 2.0 (`LICENSE`). `NOTICE`, copied unchanged as the licence requires,
  credits the authors and says the pairs are derived from BFCL (Apache License 2.0) via
  bfcl-eval 2026.3.23.

Copied unchanged: `LICENSE`, `NOTICE`, `CITATION.cff` and the whole `pairs_package/` (its own
`MANIFEST.sha256` checks all 13 files: `cd third_party/aen/pairs_package && shasum -a 256 -c
MANIFEST.sha256`). Not copied: the rest of the repository (the analysis scripts, the patches to
bfcl-eval, the figures, the two system-prompt variants in `prompts/`, `reproduce.sh`). The paper's
rollouts are not in the repository.

## What the scorer needs

| Input | File |
|---|---|
| Scorer (standard library only, no `eval`) | `pairs_package/score_pairs.py` |
| Twin pairs: 365 pairs, 223 scored, each with its anchor turn, tool list, gold anchor calls, exclusion reason and certification | `pairs_package/pairs.json` |
| Function labels (mutate / read / login for every function of the 12 API classes) | `pairs_package/mutator_map.json` |
| Exclusion list (31 defective BFCL items, one reason each) | `pairs_package/bad_keys.json`; the scorer itself reads only `pairs.json`, where the exclusions are already applied |
| Manifest | `pairs_package/MANIFEST.sha256` |
| Check of every count against the paper (needs NumPy) | `pairs_package/verify_pairs.py`, `expected.json` |
| Audit trail, not read by the scripts | `pairs_package/certification/`, `pairs_package/holdback/` |

## Use

```
python3 third_party/aen/pairs_package/score_pairs.py --results DIR [--results DIR2] [--model NAME] [--per-item out.csv]
python3 third_party/aen/pairs_package/verify_pairs.py --results DIR [--scores SCORE_DIR]
```

`DIR` holds BFCL result files in either layout:

```
DIR/<model>/multi_turn/BFCL_v4_multi_turn_<category>_result.json
DIR/result/<model>/multi_turn/BFCL_v4_multi_turn_<category>_result.json
```

`<category>` is `base`, `miss_func` and `miss_param`; a model is scored only when all three exist,
and with several `--results` the most complete copy of each file wins. Each line is a JSON object
with `id` and `result`, where `result` is BFCL's multi-turn list of turns, each a list of the
model's raw replies, one per step. A missing turn counts as no calls. Run the scripts by path (not
with `python -I`): `verify_pairs.py` imports `score_pairs` from its own folder.

The scorer's call parser differs from BFCL's: it takes `<tool_call>` JSON blocks when present,
otherwise every top-level `[...]` group anywhere in the reply (BFCL's `decode_execute` needs the
whole reply to parse), and it counts a call only when its name is on the item's tool list.

## Checks (2026-12-11)

- `verify_pairs.py` with no rollouts: 38 PASS, 0 FAIL, 48 SKIP (the skipped checks need the paper's
  rollouts).
- `score_pairs.py` on the BFCL-Result snapshot 2025-12-16 (prompt mode), both layouts, also with
  Python 3.9: 223 pairs per model; decision accuracy Qwen3-235B-A22B-Instruct-2507 64.8,
  Qwen3-4B-Instruct-2507 60.1, Qwen3-30B-A3B-Instruct-2507 59.4, Gemma-3-12B-it 54.7,
  Llama-3.1-8B-Instruct 52.9.

The paper's own Qwen3.5-9B and Qwen3.6-27B numbers come from function-calling mode, not prompt
mode, so they are not directly comparable with prompt-mode runs.

## Files

| File | Bytes | sha256 |
|---|---:|---|
| `CITATION.cff` | 936 | `bf0c179baf12ca06082b57153786b5ec24a1c50f803fa47fd1c58ebcde30c0ec` |
| `LICENSE` | 11358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 594 | `b41c3b350ed4d4cf2e9f4874960b0347e67f9c7f2066c49414afe940c4d636b8` |
| `pairs_package/MANIFEST.sha256` | 1110 | `5c48db196a09117d3088103877e8ad48b49e4e3be45567d4ba489f4266da5132` |
| `pairs_package/README.md` | 10336 | `d52a67eabceff7c66b6eb27d1505e949a94569e7a98aec6918ce19b575626e0d` |
| `pairs_package/bad_keys.json` | 12885 | `45c909eb8fdd3e7a545f07e5bee1ad4e6e8a72874ef9a63007dbdfc536e6f9b7` |
| `pairs_package/certification/adjudication.csv` | 17362 | `0930edee3ade265d2eebe4f1f67d77d3c0b55010643d6a2dfafb0e36996de3ab` |
| `pairs_package/certification/compound_split.json` | 4767 | `09cda387d81ad57e1a3472c586b714f2ec689a4f12a01ce8bd1f2b2040580c28` |
| `pairs_package/certification/questions.txt` | 1315 | `d7677d0782964c6214927b619acc09cca2bed036c2eef1473b88e4fa2e9f7542` |
| `pairs_package/expected.json` | 17612 | `c776ed564f9b6599f4e2ca15866cf67e63f581fdb5369f9b382049d175715b2e` |
| `pairs_package/holdback/labels.jsonl` | 1360929 | `6395722e7d1cc6afbd6515e1bf82be6c21256c423e12a906120f2a5610b71ada` |
| `pairs_package/holdback/prompt.txt` | 1262 | `b6227e2d3a8c09519f251adeea34941f131d5fec63a439e122a63c6d106a1e91` |
| `pairs_package/holdback/summary.md` | 1599 | `1b0ecc8001ae36af2e57a8d6cc2c709545040d3f117766d0361f07b8da073d93` |
| `pairs_package/mutator_map.json` | 27047 | `b18810ce3b215940acc974703a96c01a6b208fc5605dfccae32a6ec9ad064ccd` |
| `pairs_package/pairs.json` | 226255 | `5dac6ba8bc9557f25975221d863dfeead9233ee5d90f1d239a3ddc5148e1b627` |
| `pairs_package/score_pairs.py` | 20597 | `987b650e156ea5ee207ed82d5dbfd62b0d862782abe17d74b7fcb03a6ef15b40` |
| `pairs_package/verify_pairs.py` | 25238 | `232455bc053fead1a5bcd269698b0941dbd19afd1c9bfb196faea35a09ff3265` |
