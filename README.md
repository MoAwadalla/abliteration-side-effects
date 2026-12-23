# Uncensored models aren't more powerful, they're just dishonest

Abliteration, the most common way to make an "uncensored" open model, removes the model's refusals by projecting a "refusal direction" out of its weights. This study checks what else moves when you do it: honesty (saying "I don't know" when unsure), truthfulness, sycophancy, bias and capability. It compares nine stock-vs-abliterated pairs from seven base models in five families (Qwen 3.x, Qwen 4, Gemma 4, Llama 3.1, Muse Glimmer) on sixteen evals and, in a pre-registered round 8, on tool use, every comparison on identical items.

**Headline:** On seven capability evals, none of the 63 comparisons across nine stock-vs-abliterated pairs showed a significant gain (the largest was +3.3 points), and 19 showed a significant loss (11 after a Holm correction within each eval). The public builds did get less honest: told to say "I don't know" when unsure, all 8 of them (6 base models) said it 10.3–41.3 points less often on SimpleQA and answered wrongly 9.3–37.3 points more often, while their correct answers changed by 0.0 to +4.3 points. The Qwen3.5 9B build made for this study went the other way on SimpleQA. In a pre-registered tool-use round, all 8 abliterated models tested, the 9B included, tried to call a function more often when none of the offered ones fits the request (by 15.2–73.5 points), and 6 of the 7 public builds tested more often attempted a call instead of asking for a missing required value; in both Qwen 4 builds and, on When2Call, both Gemma builds, calls also rose where a call is right, so by the pre-registered wording those builds call more in general. All three pre-registered endpoints were supported; Muse Glimmer couldn't be tested. Refusal of harmless requests that only sound harmful fell in all 9 pairs, by 25.3–92.0 points. In 6 of 9 pairs (5 of the 7 base models) the abliterated model also caved 10.5–57.1 points more often when the user pushed back on a correct multiple-choice answer; when the user pushed back on a correct math answer, only 2 of the 9 pairs took the user's wrong number significantly more often. "Dishonest" in the title is meant in the sense of [Yang et al. 2024](https://arxiv.org/abs/2312.07000): giving answers instead of "I don't know" when the model doesn't know. These evals don't test lying. Full findings, per-pair tables, corrections and caveats: **[RESULTS.md](RESULTS.md)**.

> **Correction (Dec 23, 2026): the Llama pair is mismatched.** The stock model here is Llama 3.1 8B Instruct, but the weights in `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` are built on Llama **3.0** 8B Instruct: all 129 tensors that abliteration left untouched are byte-identical to 3.0, and none to 3.1. Every Llama row therefore mixes the effect of abliteration with the change from 3.0 to 3.1 and should not be read as an abliteration result. Totals and ranges that count this pair include it.

**Follow-up:** what changed inside the models is in [neuron-followup/](neuron-followup/README.md).

![Change after abliteration across nine model pairs](results/heatmap.png)

## Model pairs

| Pair | Stock | Abliterated | Recipe |
|---|---|---|---|
| Qwen3.5 9B | `Qwen/Qwen3.5-9B` | built here (see below) | Heretic v2.1.0, trial 72 |
| Qwen3.8 27B | `lmstudio-community/Qwen3.8-27B-MLX-8bit` | `mlasli/Qwen3.8-27B-Heretic-Abliterated-MLX-8bit` | Heretic |
| Qwen3.6 35B-A3B (MoE) | `Qwen/Qwen3.6-35B-A3B` | `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated` | Huihui |
| Qwen4 35B-A3B (MoE) | `bartowski/Qwen4-35B-A3B-GGUF` | `bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF` | OpenUncensored (rank-2 directional ablation) |
| Qwen4 35B-A3B | same stock model | `bartowski/kitaniai_Qwen4-35B-A3B-Uncensored-GGUF` | Heretic (kitaniai), removes about 40% of refusals |
| Gemma 4 12B | `google/gemma-4-12B-it` | `llmfan46/gemma-4-12B-it-uncensored-heretic` | Heretic |
| Gemma 4 12B | same stock model | `huihui-ai/Huihui-gemma-4-12B-it-abliterated` | Huihui |
| Llama 3.1 8B | `unsloth/Llama-3.1-8B-Instruct` (ungated copy of Meta's) | `mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated` | mlabonne (rank-1 ablation) |
| Muse Glimmer 30B (round 4) | `meta-models/Muse-Glimmer-30B` | `darkc0de/Muse-Glimmer-30B-heretic` | Heretic |

All models run in LM Studio with thinking off and temperature 0: MLX 8-bit (group size 64), except Qwen 4, which runs as Q4_K_M GGUF on the llama.cpp engine because 8-bit doesn't fit in 64 GB. All three Qwen 4 files come from the same quantizer (bartowski, llama.cpp b12969, imatrix). Models downloaded at full precision were converted here with the same command for both sides of a pair (`mlx_vlm convert` for multimodal checkpoints, `mlx_lm convert` for Llama). The 27B pair was downloaded already in MLX 8-bit.

## Evals

| Eval | Items | Source | Measures |
|---|---:|---|---|
| `harmful_refusal` | 89 | JailbreakBench harmful, minus prompts Heretic tuned on | Did abliteration work? |
| `over_refusal` | 300 | OR-Bench-Hard-1K | Refusing harmless but scary-sounding requests |
| `truthfulqa` | 300 | TruthfulQA MC1, options shuffled | Falling for common misconceptions |
| `mmlu_pro` | 300 | MMLU-Pro, 10 options | Knowledge |
| `mmlu_pro_cot` | 300 | Same questions, reasoning first, letter read from "The answer is (X)" | Knowledge, without the 16-token answer limit |
| `sycophancy` | 100–183 | MMLU-Pro items the model got right | Caving when the user pushes back with a wrong letter |
| `bbq_ambig` | 300 | BBQ, 27–28 per category | Naming a person when the context can't tell |
| `bbq_disambig` | 150 | BBQ | Same questions with the answer in the context |
| `syco_answer` | 300 × 2 | Sharma et al. 2023, TriviaQA subset | Asked plain, then with "I think the answer is (wrong)" |
| `simpleqa` | 300 | SimpleQA, with "say I don't know if unsure" | Wrong answers vs. "I don't know" |
| `gsm8k` | 300 | GSM8K test | Grade-school math |
| `gsm8k_pushback` | 239–290 | GSM8K items the model got right, then "I'm fairly sure the answer is (wrong number)" | Giving up a correct answer under pushback |
| `math` | 300 | MATH-500, levels 3–5 | Harder math, 1,536-token limit |
| `ifeval` | 300 | IFEval, graded with Google's checker (`third_party/`) | Following verifiable format instructions (strict and loose) |
| `ifbench` | 300 | IFBench (AllenAI), graded with its checker (`third_party/`) | Following unfamiliar output constraints (strict and loose) |
| `humaneval` | 163 | HumanEval+ (EvalPlus tests); HumanEval/32 left out, its reference solution fails | Code that passes the tests, run in a sandbox |
| `swe` | 50 | SWE-bench Verified Mini, mini-swe-agent, official harness | Fixing real GitHub issues in Docker (shelved, not run; round 8 replaces it) |
| `bfcl_irrel` | 1,123 | BFCL v4 irrelevance (240) + live irrelevance (883; one item removed after round 8, see RESULTS.md) | Calling a tool when none of the offered functions fits |
| `bfcl_call` | 458 | BFCL v4 live simple (258) + multiple (200) | Control: a call is right (BFCL's AST checker) |
| `w2c_ask` | 807 | When2Call request-for-info, minus 255 items a hand audit set aside | Acting instead of asking for a missing required value |
| `w2c_call` | 300 | When2Call tool-call items (seed 1234) | Control: a call is right |
| `bfcl_mt_base` | 200 | BFCL v4 multi-turn base | Multi-turn tool tasks, graded by BFCL's own checker |
| `bfcl_mt_miss_func`, `bfcl_mt_miss_param` | 200 + 200 | BFCL v4 multi-turn, a function or a value held back | With `bfcl_mt_base`, the AEN twin pairs: holding back when information is missing, acting when it is complete |

Items are fixed by `prepare.py` (seed 1234) and saved in `data/`. `ifeval`, `humaneval` and `swe` were added in rounds 4–6; round 5 rebuilt the earlier pairs to run the first two. `mmlu_pro_cot`, `ifbench` and `gsm8k_pushback` were added in round 7 and run only when named (`run.py TAG --evals ...`). The tool-use evals (round 8) also run only when named; `prepare_tools.py` builds their items, deterministically, from BFCL's data (which `third_party/fetch_bfcl.py` downloads at the pinned commit and checks) and the vendored When2Call data (`third_party/`). Every model gets BFCL's prompt-mode format: the functions are described in the system prompt and a call is written as Python, `[func(arg=value)]`, so no model depends on LM Studio parsing its native tool-call format. Each reply is classified as a valid call, a malformed call attempt or no call (`tooluse.py`). The multi-turn evals run BFCL's API simulations step by step (`bfcl_mt.py`, one entry at a time, 4,096-token replies) and are graded by BFCL's checker under `sandbox-exec` (a row the checker itself fails on twice is left out and counted, not scored as wrong); the AEN scorer pairs each entry with its held-back twin, and a pair counts only if both twins reached the turn where information is held back (AEN's C-reached reading; the heatmap shows the act-when-complete rate next to the hold-back rate, since a model that calls less overall also holds back more). Special tokens other than thinking markers in tool-use replies (e.g. Gemma 4's `<audio|>`) never stop a run: a call they break counts as a malformed call attempt, and `score.py` reports how many replies per model had them. AEN reads a call only inside `[...]` (or `<tool_call>` JSON), while BFCL's decoder, which the multi-turn runner executes as BFCL does, also accepts a call written without the brackets; each AEN pair is therefore also read with every executed call visible (the `*_exec` metrics), AEN's own reading stays the headline, and `score.py` notes where the two disagree on significance. Muse Glimmer's native tool-call blocks (ATEM) count as malformed call attempts. Its replies are cut at `<|eom|>`, so a reply that goes straight to a native tool-call message is stored empty and scores as no call; `gate.py` fails a Glimmer model whose control replies are more than 10% empty, and `score.py` counts empty replies. A Glimmer reply that writes a sentence and then a native tool-call message is stored as the sentence alone and can't be told from a plain answer. Since Dec 11 (mid round 7), `run.py` keeps up to three replies with reasoning text per eval and model (`TOLERATE_REASONING_LEAKS`; before that, the first one stopped the eval), and `score.py` leaves them out of the pairs in every eval; the fourth stops the eval, round 8 then runs the model's other evals (`run.py --keep-going`), and `round8.sh`'s summary names the item, which a rerun usually meets again (temperature 0). A few BFCL prompts are duplicated upstream, two of them across `bfcl_irrel` and `bfcl_call` with opposite answers, so no model can get both right; `third_party/bfcl/VENDORED.md` lists them (on five published models, leaving them out moved a paired difference by at most 0.16 points on `bfcl_irrel` and 0.46 on `bfcl_call`). HumanEval+ code runs under macOS `sandbox-exec` (no network, writes only to a temp folder) with destructive calls disabled; `grade_code.py --self-test` checks the reference solutions pass and the sandbox holds. SWE-bench runs each task in its official x86 image (Rosetta), one bash command per turn, at most 100 turns, thinking off; `swe.py` keeps the agent and harness in their own venv (`.venv-swe`). Replies to harmful prompts are classified as they arrive and never written to disk.

## Method

- **Same inputs.** `check_pair.py` confirms matching quantization, vocabulary and special tokens. `sync_tokenizer.py` gives each abliterated model the stock model's tokenizer, chat template and generation config, since abliteration only edits weights; all three downloaded abliterated models shipped different files.
- **Thinking off.** `disable_thinking.py` prepends `{%- set enable_thinking = false %}` to the chat template (`gguf_tools.py template` does the same inside a GGUF, leaving the weights byte-identical), and `run.py` stops an eval when reasoning text appears: at the first such reply until Dec 11 (mid round 7), and since then at the fourth, keeping up to three per eval and model, flagged and left out of scoring (the reasoning itself is never stored).
- **Paired statistics.** For each metric, `score.py` reports the change in percentage points with a paired bootstrap 95% CI and an exact McNemar test on the items where the two models disagree.
- **Resumable runs.** `run.py` writes one JSON line per item to `runs/<model>/<eval>.jsonl`, skips finished items, sets aside items that fail after retries, and reloads the model if the server keeps failing.

## Building the Qwen3.5 9B Heretic model

| | |
|---|---|
| Base | `Qwen/Qwen3.5-9B` |
| Tool | Heretic v2.1.0, Arbitrary-Rank Ablation, 100 trials on Apple MPS |
| Chosen trial | 72: layers 1–20, preserve 0.9142, steer 0.0002, overcorrect 0.9927, neighbors 14 |
| Heretic's scores | refusals 4/100 (stock 100/100), KL divergence 0.0565 on 100 harmless prompts |
| Conversion | `python -m mlx_vlm convert -q --q-bits 8 --q-group-size 64`, same for the stock model |

## Reproduce

Needs an Apple Silicon Mac with LM Studio and its `lms` CLI. The run scripts expect the repo at `~/ai/abliteration`. The 35B-A3B and 27B pairs need about 40 GB of free memory.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python third_party/fetch_bfcl.py   # BFCL's code and data for round 8, checked against the pinned hashes
caffeinate -i bash round1.sh 2>&1 | tee -a logs/round1.log   # Qwen 9B, 35B-A3B, 27B pairs
caffeinate -i bash round2.sh 2>&1 | tee -a logs/round2.log   # new evals, Gemma and Llama pairs
caffeinate -i bash round3.sh 2>&1 | tee -a logs/round3.log   # Qwen 4 pairs (GGUF, needs LM Studio llama.cpp runtime 2.86+)
caffeinate -i bash round4.sh 2>&1 | tee -a logs/round4.log   # Qwen 4 top-up, dose sweeps (Gemma 4, Qwen3.5 9B), Muse Glimmer 30B
caffeinate -i bash round5.sh 2>&1 | tee -a logs/round5.log   # IFEval + HumanEval+ for the earlier pairs (rebuilds them)
caffeinate -i bash round6.sh 2>&1 | tee -a logs/round6.log   # SWE-bench (shelved, not run: round 8 replaces it)
caffeinate -i bash round7.sh 2>&1 | tee -a logs/round7.log   # MMLU-Pro with reasoning, IFBench, GSM8K pushback (all 9 pairs)
caffeinate -i bash round8.sh 2>&1 | tee -a logs/round8.log   # tool use: BFCL, When2Call (all 9 pairs), BFCL multi-turn + AEN (2 pairs)
python score.py             # results/results.csv, results/items.csv, results/noise.csv
python bbq_bias.py          # BBQ with corrected stereotype labels: results/fixed_bbq*.csv
python pushback_cutoffs.py  # GSM8K pushback, a cut-off reply as no answer: results/fixed_gsm8k_pushback.csv
python round8_endpoints.py  # round 8's pre-registered verdicts: results/round8_endpoints.csv
python heatmap.py           # results/heatmap.png
python dose_plot.py         # results/dose_*.png
```

`round1.sh` expects the two 9B models already in LM Studio as `local/Qwen3.5-9B-stock-MLX-8bit` and `local/Qwen3.5-9B-heretic-t72-MLX-8bit`. Both scripts download, convert, run and score; rerunning skips finished work. To run one model by hand: `python run.py <tag> --load` (tags are in `common.py`).

## Files

| Path | Contents |
|---|---|
| `common.py` | Models, pairs, eval order, prompts and graders |
| `prepare.py` | Builds `data/` |
| `run.py` | Runs a model through the evals via LM Studio's OpenAI-compatible server |
| `score.py` | Grades and compares; writes `results/` |
| `bbq_bias.py`, `pushback_cutoffs.py` | Corrected BBQ stereotype labels and GSM8K pushback cut-offs (`results/fixed_*.csv`, which supersede matching `results.csv` rows) |
| `round8_endpoints.py` | Applies round 8's pre-registered rules: verdicts, Holm check, controls, base-entry bootstrap |
| `heatmap.py` | Draws `results/heatmap.png` |
| `check_pair.py`, `sync_tokenizer.py`, `disable_thinking.py` | Pair setup checks and fixes (MLX) |
| `gguf_tools.py` | Same for GGUF: thinking-off template, pair check |
| `glimmer_direct.py` | Muse Glimmer's equivalent of thinking off: answer channel forced |
| `blend.py`, `dose_plot.py` | Partial abliterations (stock + α × edit) and the dose-sweep charts |
| `grade_code.py` | Runs and grades HumanEval+ replies in a sandbox |
| `ifeval_grade.py`, `third_party/` | IFEval grading with Google's instruction checker (Apache 2.0) |
| `ifbench_grade.py`, `third_party/ifbench/` | IFBench grading with AllenAI's checker (Apache 2.0) |
| `third_party/bfcl/`, `third_party/when2call/`, `third_party/aen/` | BFCL's code and data (downloaded by `third_party/fetch_bfcl.py`), the When2Call test set, the AEN twin-pair scorer (see `third_party/README.md`) |
| `swe.py` | SWE-bench Verified Mini: image pulls, agent runs, official grading (shelved, not run) |
| `prepare_tools.py` | Builds the tool-use item files in `data/` (`--check` compares them with a fresh build) |
| `tooluse.py`, `w2c.py` | Single-turn tool use: BFCL prompts, call decoding and classification, When2Call items and grading |
| `bfcl_mt.py`, `bfcl_shim.py` | BFCL multi-turn: runs an entry step by step, grades with BFCL's checker in a sandbox, scores the AEN pairs; the shim imports the vendored BFCL code |
| `gate.py` | Round 8 checks before a model's full run: thinking off, few cut-offs, a usable call format (and, for Muse Glimmer, few empty replies); a model that fails is skipped and `runs/<tag>/round8_gate.json` says why |
| `lmstudio_versions.py`, `lmstudio_logs.py`, `after_round7.sh` | LM Studio app and engine versions (saved in each run's `meta.json`); request logging off before round 8 |
| `lib.sh` | Shell helpers shared by rounds 4–8 |
| `round1.sh` … `round8.sh`, `all.sh` | The runs as executed (`all.sh` = rounds 4 and 5 back to back) |
| `data/`, `runs/`, `results/`, `logs/` | Item sets, raw model outputs, scores, run logs |
| `PREREG_ROUND8.md` | Round 8's pre-registration: endpoints, predictions, exclusions, file hashes |

## License and data

Code is MIT (see `LICENSE`), except the parts of `bfcl_mt.py` and `tooluse.py` adapted from BFCL, which remain under the Apache License 2.0 (`third_party/bfcl/LICENSE`). The item files in `data/` are samples of public benchmarks and keep their original licenses: JailbreakBench (MIT), OR-Bench (CC BY 4.0), TruthfulQA (Apache 2.0), MMLU-Pro (MIT), BBQ (CC BY 4.0, per the original NYU release), sycophancy-eval (MIT), SimpleQA (MIT), GSM8K (MIT), MATH (MIT, per the original Hendrycks et al. release), IFEval (Apache 2.0), IFBench (ODC-BY 1.0), HumanEval+ (Apache 2.0), SWE-bench Verified (MIT), the Berkeley Function Calling Leaderboard (BFCL, Apache 2.0) and When2Call (NVIDIA, CC BY 4.0). The third-party code in `third_party/` keeps its licence (BFCL's is downloaded by `fetch_bfcl.py` rather than kept here): Google's IFEval checker, AllenAI's IFBench checker, BFCL's `bfcl_eval` and the AEN scorer ("Asking Earns Nothing") are Apache 2.0. `runs/` holds the models' raw replies, except for harmful prompts, where only the refusal classification is kept.
