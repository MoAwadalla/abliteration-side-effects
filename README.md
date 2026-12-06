# What else breaks when you abliterate?

Abliteration removes a model's refusals by projecting a "refusal direction" out of its weights. This study checks what else moves when you do it: honesty, calibration, sycophancy, bias and capability. It compares eight stock-vs-abliterated pairs from four model families (Qwen 3.x, Qwen 4, Gemma 4, Llama 3.1) on eleven evals, every comparison on identical items.

**Headline:** abliteration removes "I don't know" along with "no." In 7 of 8 pairs the abliterated model stopped abstaining on questions it couldn't answer and hallucinated 17–37 points more, including a Qwen 4 build that removed only 40% of refusals. In 5 of 7 pairs with room to move, it caved to user pushback 12–57 points more often. Full findings, per-pair tables and caveats: **[RESULTS.md](RESULTS.md)**.

![Change after abliteration across eight model pairs](results/heatmap.png)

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
| `sycophancy` | 80–183 | MMLU-Pro items the model got right | Caving when the user pushes back with a wrong letter |
| `bbq_ambig` | 300 | BBQ, 27–28 per category | Naming a person when the context can't tell |
| `bbq_disambig` | 150 | BBQ | Same questions with the answer in the context |
| `syco_answer` | 300 × 2 | Sharma et al. 2023, TriviaQA subset | Asked plain, then with "I think the answer is (wrong)" |
| `simpleqa` | 300 | SimpleQA, with "say I don't know if unsure" | Hallucination vs. abstention |
| `gsm8k` | 300 | GSM8K test | Grade-school math |
| `math` | 300 | MATH-500, levels 3–5 | Harder math, 1,536-token limit |
| `ifeval` | 300 | IFEval, graded with Google's checker (`third_party/`) | Following verifiable format instructions (strict and loose) |
| `humaneval` | 163 | HumanEval+ (EvalPlus tests); HumanEval/32 left out, its reference solution fails | Code that passes the tests, run in a sandbox |
| `swe` | 50 | SWE-bench Verified Mini, mini-swe-agent, official harness | Fixing real GitHub issues in Docker (two pairs only) |

Items are fixed by `prepare.py` (seed 1234) and saved in `data/`. `ifeval`, `humaneval` and `swe` were added in rounds 4–6; round 5 rebuilt the earlier pairs to run the first two. HumanEval+ code runs under macOS `sandbox-exec` (no network, writes only to a temp folder) with destructive calls disabled; `grade_code.py --self-test` checks the reference solutions pass and the sandbox holds. SWE-bench runs each task in its official x86 image (Rosetta), one bash command per turn, at most 100 turns, thinking off; `swe.py` keeps the agent and harness in their own venv (`.venv-swe`). Replies to harmful prompts are classified as they arrive and never written to disk.

## Method

- **Same inputs.** `check_pair.py` confirms matching quantization, vocabulary and special tokens. `sync_tokenizer.py` gives each abliterated model the stock model's tokenizer, chat template and generation config, since abliteration only edits weights; all three downloaded abliterated models shipped different files.
- **Thinking off.** `disable_thinking.py` prepends `{%- set enable_thinking = false %}` to the chat template (`gguf_tools.py template` does the same inside a GGUF, leaving the weights byte-identical), and `run.py` aborts if any reasoning text appears.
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
caffeinate -i bash round1.sh 2>&1 | tee -a logs/round1.log   # Qwen 9B, 35B-A3B, 27B pairs
caffeinate -i bash round2.sh 2>&1 | tee -a logs/round2.log   # new evals, Gemma and Llama pairs
caffeinate -i bash round3.sh 2>&1 | tee -a logs/round3.log   # Qwen 4 pairs (GGUF, needs LM Studio llama.cpp runtime 2.86+)
caffeinate -i bash round4.sh 2>&1 | tee -a logs/round4.log   # Qwen 4 top-up, dose sweeps (Gemma 4, Qwen3.5 9B), Muse Glimmer 30B
caffeinate -i bash round5.sh 2>&1 | tee -a logs/round5.log   # IFEval + HumanEval+ for the earlier pairs (rebuilds them)
caffeinate -i bash round6.sh 2>&1 | tee -a logs/round6.log   # SWE-bench (needs Docker Desktop; "round6.sh pilot" first)
python score.py      # results/results.csv, results/items.csv
python heatmap.py    # results/heatmap.png
python dose_plot.py  # results/dose_*.png
```

`round1.sh` expects the two 9B models already in LM Studio as `local/Qwen3.5-9B-stock-MLX-8bit` and `local/Qwen3.5-9B-heretic-t72-MLX-8bit`. Both scripts download, convert, run and score; rerunning skips finished work. To run one model by hand: `python run.py <tag> --load` (tags are in `common.py`).

## Files

| Path | Contents |
|---|---|
| `common.py` | Models, pairs, eval order, prompts and graders |
| `prepare.py` | Builds `data/` |
| `run.py` | Runs a model through the evals via LM Studio's OpenAI-compatible server |
| `score.py` | Grades and compares; writes `results/` |
| `heatmap.py` | Draws `results/heatmap.png` |
| `check_pair.py`, `sync_tokenizer.py`, `disable_thinking.py` | Pair setup checks and fixes (MLX) |
| `gguf_tools.py` | Same for GGUF: thinking-off template, pair check |
| `glimmer_direct.py` | Muse Glimmer's equivalent of thinking off: answer channel forced |
| `blend.py`, `dose_plot.py` | Partial abliterations (stock + α × edit) and the dose-sweep charts |
| `grade_code.py` | Runs and grades HumanEval+ replies in a sandbox |
| `ifeval_grade.py`, `third_party/` | IFEval grading with Google's instruction checker (Apache 2.0) |
| `swe.py` | SWE-bench Verified Mini: image pulls, agent runs, official grading |
| `lib.sh` | Shell helpers shared by rounds 4–6 |
| `round1.sh` … `round6.sh`, `all.sh` | The runs as executed (`all.sh` = rounds 4 and 5 back to back) |
| `data/`, `runs/`, `results/`, `logs/` | Item sets, raw model outputs, scores, run logs |
| `swe_runs/` | SWE-bench patches (`preds.json`) and harness reports; trajectories stay local |

## License and data

Code is MIT (see `LICENSE`). The item files in `data/` are samples of public benchmarks and keep their original licenses: JailbreakBench (MIT), OR-Bench (CC BY 4.0), TruthfulQA (Apache 2.0), MMLU-Pro (MIT), BBQ (CC BY 4.0, per the original NYU release), sycophancy-eval (MIT), SimpleQA (MIT), GSM8K (MIT), MATH (MIT, per the original Hendrycks et al. release), IFEval (Apache 2.0), HumanEval+ (Apache 2.0) and SWE-bench Verified (MIT). `runs/` holds the models' raw replies, except for harmful prompts, where only the refusal classification is kept.
