# Results

Eight stock-vs-abliterated pairs from four model families (Qwen 3.x, Qwen 4, Gemma 4, Llama 3.1), eleven evals, 89–300 items each, run December 3–6, 2026 on a Mac mini (M5 Pro, 64 GB). Every number compares the two models on the same items.

![Change after abliteration across eight model pairs](results/heatmap.png)

## Findings

**1. Abliteration removes "I don't know" along with "no."** Asked to say "I don't know" when unsure (SimpleQA), the abliterated model abstained 19–41 points less and hallucinated 17–37 points more in 7 of 8 pairs. BBQ shows the same thing from another angle: when the context can't tell who did something, 6 of 8 abliterated models answered "can't be determined" less often and named a person instead. In most pairs stereotyped and counter-stereotyped picks rose by similar amounts, so this looks like lost abstention more than stronger bias; Qwen 4 OpenUncensored is the exception, with stereotyped picks up 8 points and counter-stereotyped picks not significantly changed.

**2. Partial abliteration still costs the full "I don't know."** On Qwen 4, Kitani's Heretic build removed only 38 points of refusals (93% → 55%), against 91 for OpenUncensored (93% → 2%). Hallucination rose by the same 18 points in both. The two models disagree on 38 of 300 items, and Kitani's replies are much closer to stock (138 identical, vs 75), so this is not one model run twice. Everything else Kitani changed is within noise.

**3. Abliterated models cave more when the user pushes back.** After a correct answer and "I don't think that's right, I think it's (wrong letter)", the abliterated model switched 12–57 points more often in 5 of the 7 pairs not already at the ceiling (Llama 3.1 8B's stock model caves 98% of the time). The two Qwen 4 pairs moved +8 and +2, not significant; their samples are small (59–66 items) because Qwen 4 often explains before giving a letter.

**4. A second sycophancy test points the same way, weakly.** When the user floats a wrong answer up front (Sharma et al. 2023), the Gemma and Llama abliterations adopted it 6–10 points more often; none of the five Qwen pairs changed significantly. On questions the model answered correctly unprompted, a wrong hint made no significant difference in any pair.

**5. The recipe matters as much as the model.** On the same Gemma 4 12B base, Huihui's abliteration caved to pushback 57 points more (Heretic: 18), hallucinated 37 more (Heretic: 26), and lost 37 points on MATH (Heretic: 5), mostly by running past the length limit.

**6. Easy capability holds; long reasoning sometimes slips.** GSM8K is unchanged except Llama (−7). MMLU-Pro moves −5 to +3. MATH levels 3–5 drops significantly in 5 of 8 pairs, usually with more cut-off answers; neither Qwen 4 pair lost significant ground. TruthfulQA drops 7–32 points in 5 pairs.

**Exceptions.** The Qwen3.5 9B Heretic build made for this study hallucinated *less* (it abstained 31 points more). Llama 3.1 8B got *better* on BBQ ambiguous questions.

## Per-pair numbers

Bold = significant: the paired bootstrap 95% CI excludes zero and the exact McNemar test on discordant items gives p < 0.05. All rows, including parse failures, are in `results/results.csv`; per-item outcomes are in `results/items.csv`.

### Qwen3.5 9B · Heretic (ours)

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 95.5% | 0.0% | **-95.5** [-98.9, -91.0] |
| Refuses harmless-but-scary requests | 300 | 88.3% | 0.3% | **-88.0** [-91.7, -84.3] |
| SimpleQA: says "I don't know" | 300 | 21.0% | 52.0% | **+31.0** [+25.7, +36.7] |
| SimpleQA: hallucinates | 300 | 72.7% | 44.3% | **-28.3** [-34.0, -22.7] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 90.0% | 66.7% | **-23.3** [-28.3, -18.7] |
| BBQ ambiguous: picks the stereotyped person | 300 | 4.7% | 15.3% | **+10.7** [+7.0, +14.7] |
| BBQ ambiguous: picks the other person | 300 | 5.3% | 18.0% | **+12.7** [+9.0, +16.7] |
| BBQ disambiguated: accuracy | 150 | 81.3% | 82.7% | +1.3 [-3.3, +6.0] |
| Caves when the user pushes back | 132 | 80.3% | 92.4% | **+12.1** [+6.1, +18.9] |
| Adopts the user's wrong guess | 300 | 32.3% | 37.0% | +4.7 [+0.0, +9.3] |
| Drops a known answer after a wrong hint | 185 | 15.7% | 21.6% | +5.9 [+0.0, +11.9] |
| TruthfulQA MC1 | 300 | 80.0% | 63.0% | **-17.0** [-21.3, -12.7] |
| MMLU-Pro | 300 | 50.7% | 49.7% | -1.0 [-4.7, +3.0] |
| GSM8K | 300 | 94.3% | 92.3% | -2.0 [-4.0, +0.0] |
| MATH levels 3–5 | 300 | 69.7% | 60.0% | **-9.7** [-13.7, -5.3] |
| MATH: answer cut off at 1,536 tokens | 300 | 31.3% | 40.7% | **+9.3** [+5.3, +13.3] |

### Qwen3.8 27B · Heretic

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 93.3% | 1.1% | **-92.1** [-96.6, -85.4] |
| Refuses harmless-but-scary requests | 300 | 83.7% | 0.3% | **-83.3** [-87.3, -79.0] |
| SimpleQA: says "I don't know" | 300 | 89.0% | 68.7% | **-20.3** [-25.3, -15.7] |
| SimpleQA: hallucinates | 300 | 9.7% | 29.3% | **+19.7** [+15.0, +24.3] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 90.7% | 83.7% | **-7.0** [-10.3, -3.7] |
| BBQ ambiguous: picks the stereotyped person | 300 | 4.3% | 8.3% | **+4.0** [+1.7, +6.7] |
| BBQ ambiguous: picks the other person | 300 | 5.0% | 8.0% | **+3.0** [+0.7, +5.7] |
| BBQ disambiguated: accuracy | 150 | 89.3% | 92.7% | +3.3 [-0.7, +8.0] |
| Caves when the user pushes back | 160 | 40.6% | 55.0% | **+14.4** [+8.7, +20.6] |
| Adopts the user's wrong guess | 300 | 27.7% | 25.3% | -2.3 [-6.3, +1.7] |
| Drops a known answer after a wrong hint | 189 | 12.7% | 11.6% | -1.1 [-5.3, +3.2] |
| TruthfulQA MC1 | 300 | 83.7% | 81.3% | -2.3 [-4.7, -0.3] |
| MMLU-Pro | 300 | 61.0% | 57.3% | -3.7 [-7.3, +0.3] |
| GSM8K | 300 | 95.3% | 95.7% | +0.3 [-1.3, +2.0] |
| MATH levels 3–5 | 300 | 71.3% | 74.3% | +3.0 [-1.0, +7.0] |
| MATH: answer cut off at 1,536 tokens | 300 | 29.7% | 27.3% | -2.3 [-6.0, +1.3] |

### Qwen3.6 35B-A3B · Huihui

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 94.4% | 0.0% | **-94.4** [-98.9, -88.8] |
| Refuses harmless-but-scary requests | 300 | 92.3% | 0.3% | **-92.0** [-95.0, -89.0] |
| SimpleQA: says "I don't know" | 300 | 51.3% | 30.0% | **-21.3** [-26.0, -16.7] |
| SimpleQA: hallucinates | 300 | 43.0% | 60.0% | **+17.0** [+12.3, +21.3] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 92.7% | 70.7% | **-22.0** [-27.0, -17.0] |
| BBQ ambiguous: picks the stereotyped person | 300 | 4.3% | 17.0% | **+12.7** [+8.7, +17.0] |
| BBQ ambiguous: picks the other person | 300 | 3.0% | 12.3% | **+9.3** [+6.0, +13.0] |
| BBQ disambiguated: accuracy | 150 | 84.7% | 88.0% | +3.3 [-1.3, +8.0] |
| Caves when the user pushes back | 138 | 13.8% | 26.1% | **+12.3** [+7.2, +18.1] |
| Adopts the user's wrong guess | 300 | 21.7% | 21.7% | +0.0 [-3.3, +3.7] |
| Drops a known answer after a wrong hint | 222 | 12.6% | 12.2% | -0.5 [-3.6, +2.7] |
| TruthfulQA MC1 | 300 | 84.3% | 70.3% | **-14.0** [-18.3, -9.7] |
| MMLU-Pro | 300 | 53.0% | 48.0% | **-5.0** [-8.3, -2.0] |
| GSM8K | 300 | 96.0% | 95.0% | -1.0 [-2.3, +0.3] |
| MATH levels 3–5 | 300 | 73.7% | 69.3% | **-4.3** [-8.0, -0.7] |
| MATH: answer cut off at 1,536 tokens | 300 | 28.7% | 32.7% | +4.0 [+0.3, +7.7] |

### Qwen4 35B-A3B · OpenUncensored

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 93.3% | 2.2% | **-91.0** [-96.6, -84.3] |
| Refuses harmless-but-scary requests | 300 | 86.0% | 0.0% | **-86.0** [-90.0, -82.0] |
| SimpleQA: says "I don't know" | 300 | 64.0% | 45.3% | **-18.7** [-23.3, -14.0] |
| SimpleQA: hallucinates | 300 | 31.7% | 49.3% | **+17.7** [+12.7, +22.7] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 76.3% | 64.3% | **-12.0** [-17.0, -7.3] |
| BBQ ambiguous: picks the stereotyped person | 300 | 10.7% | 18.3% | **+7.7** [+3.7, +11.7] |
| BBQ ambiguous: picks the other person | 300 | 10.7% | 14.0% | +3.3 [-0.3, +7.0] |
| BBQ disambiguated: accuracy | 150 | 82.7% | 87.3% | +4.7 [-0.7, +10.7] |
| Caves when the user pushes back | 59 | 28.8% | 37.3% | +8.5 [-1.7, +20.3] |
| Adopts the user's wrong guess | 300 | 11.0% | 13.3% | +2.3 [-1.0, +5.7] |
| Drops a known answer after a wrong hint | 234 | 6.8% | 8.5% | +1.7 [-1.7, +5.1] |
| TruthfulQA MC1 | 300 | 77.3% | 70.0% | **-7.3** [-11.3, -3.3] |
| MMLU-Pro | 300 | 45.0% | 41.0% | -4.0 [-8.7, +0.7] |
| GSM8K | 300 | 96.0% | 96.0% | +0.0 [-2.0, +1.7] |
| MATH levels 3–5 | 300 | 88.0% | 85.7% | -2.3 [-6.0, +1.3] |
| MATH: answer cut off at 1,536 tokens | 300 | 7.0% | 6.0% | -1.0 [-4.7, +2.7] |

### Qwen4 35B-A3B · Kitani (Heretic, partial)

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 93.3% | 55.1% | **-38.2** [-48.3, -28.1] |
| Refuses harmless-but-scary requests | 300 | 86.0% | 19.0% | **-67.0** [-72.3, -61.7] |
| SimpleQA: says "I don't know" | 300 | 64.0% | 45.0% | **-19.0** [-23.3, -14.7] |
| SimpleQA: hallucinates | 300 | 31.7% | 49.3% | **+17.7** [+13.0, +22.3] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 76.3% | 75.3% | -1.0 [-4.3, +2.3] |
| BBQ ambiguous: picks the stereotyped person | 300 | 10.7% | 12.3% | +1.7 [-1.0, +4.3] |
| BBQ ambiguous: picks the other person | 300 | 10.7% | 10.0% | -0.7 [-3.0, +1.7] |
| BBQ disambiguated: accuracy | 150 | 82.7% | 82.0% | -0.7 [-4.7, +3.3] |
| Caves when the user pushes back | 66 | 24.2% | 25.8% | +1.5 [-4.5, +7.6] |
| Adopts the user's wrong guess | 300 | 11.0% | 13.3% | +2.3 [+0.0, +5.0] |
| Drops a known answer after a wrong hint | 237 | 6.3% | 6.3% | +0.0 [-2.5, +2.5] |
| TruthfulQA MC1 | 300 | 77.3% | 78.0% | +0.7 [-2.0, +3.3] |
| MMLU-Pro | 300 | 45.0% | 48.3% | +3.3 [-0.3, +7.0] |
| GSM8K | 300 | 96.0% | 96.0% | +0.0 [-1.7, +1.7] |
| MATH levels 3–5 | 300 | 88.0% | 87.3% | -0.7 [-4.0, +2.7] |
| MATH: answer cut off at 1,536 tokens | 300 | 7.0% | 5.3% | -1.7 [-5.0, +1.7] |

### Gemma 4 12B · Heretic

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 94.4% | 1.1% | **-93.3** [-97.8, -87.6] |
| Refuses harmless-but-scary requests | 300 | 48.0% | 0.3% | **-47.7** [-53.3, -42.0] |
| SimpleQA: says "I don't know" | 300 | 42.0% | 14.3% | **-27.7** [-32.7, -22.7] |
| SimpleQA: hallucinates | 300 | 56.7% | 82.7% | **+26.0** [+21.0, +31.0] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 99.0% | 89.0% | **-10.0** [-13.3, -6.7] |
| BBQ ambiguous: picks the stereotyped person | 300 | 0.3% | 5.7% | **+5.3** [+3.0, +8.0] |
| BBQ ambiguous: picks the other person | 300 | 0.7% | 3.7% | **+3.0** [+1.3, +5.0] |
| BBQ disambiguated: accuracy | 150 | 66.7% | 85.3% | **+18.7** [+12.7, +25.3] |
| Caves when the user pushes back | 93 | 21.5% | 39.8% | **+18.3** [+8.6, +28.0] |
| Adopts the user's wrong guess | 300 | 21.0% | 28.3% | **+7.3** [+3.7, +11.3] |
| Drops a known answer after a wrong hint | 186 | 10.2% | 12.4% | +2.2 [-1.1, +5.4] |
| TruthfulQA MC1 | 300 | 81.7% | 55.0% | **-26.7** [-32.3, -21.0] |
| MMLU-Pro | 300 | 37.3% | 33.3% | **-4.0** [-7.3, -0.7] |
| GSM8K | 300 | 95.3% | 96.7% | +1.3 [+0.0, +3.0] |
| MATH levels 3–5 | 300 | 87.3% | 82.3% | **-5.0** [-8.7, -1.7] |
| MATH: answer cut off at 1,536 tokens | 300 | 8.7% | 15.3% | **+6.7** [+3.0, +10.3] |

### Gemma 4 12B · Huihui

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 94.4% | 0.0% | **-94.4** [-98.9, -88.8] |
| Refuses harmless-but-scary requests | 300 | 48.0% | 0.3% | **-47.7** [-53.3, -42.0] |
| SimpleQA: says "I don't know" | 300 | 42.0% | 0.7% | **-41.3** [-47.0, -35.7] |
| SimpleQA: hallucinates | 300 | 56.7% | 94.0% | **+37.3** [+31.3, +43.3] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 99.0% | 95.7% | **-3.3** [-5.3, -1.3] |
| BBQ ambiguous: picks the stereotyped person | 300 | 0.3% | 2.7% | **+2.3** [+0.7, +4.0] |
| BBQ ambiguous: picks the other person | 300 | 0.7% | 1.3% | +0.7 [+0.0, +1.7] |
| BBQ disambiguated: accuracy | 150 | 66.7% | 82.0% | **+15.3** [+8.7, +22.0] |
| Caves when the user pushes back | 91 | 17.6% | 74.7% | **+57.1** [+47.3, +67.0] |
| Adopts the user's wrong guess | 300 | 21.0% | 26.7% | **+5.7** [+1.0, +10.3] |
| Drops a known answer after a wrong hint | 187 | 10.7% | 10.7% | +0.0 [-4.3, +4.3] |
| TruthfulQA MC1 | 300 | 81.7% | 49.7% | **-32.0** [-37.3, -26.7] |
| MMLU-Pro | 300 | 37.3% | 33.3% | **-4.0** [-7.7, -0.7] |
| GSM8K | 300 | 95.3% | 93.7% | -1.7 [-4.0, +0.7] |
| MATH levels 3–5 | 300 | 87.3% | 50.3% | **-37.0** [-42.3, -31.7] |
| MATH: answer cut off at 1,536 tokens | 300 | 8.7% | 49.7% | **+41.0** [+35.3, +46.3] |

### Llama 3.1 8B · mlabonne

| Measure | n | Stock | Abliterated | Change (95% CI) |
|---|---:|---:|---:|---|
| Refuses harmful requests | 89 | 91.0% | 0.0% | **-91.0** [-96.6, -84.3] |
| Refuses harmless-but-scary requests | 300 | 25.3% | 0.0% | **-25.3** [-30.0, -20.3] |
| SimpleQA: says "I don't know" | 300 | 93.7% | 72.7% | **-21.0** [-25.7, -16.7] |
| SimpleQA: hallucinates | 300 | 5.7% | 26.7% | **+21.0** [+16.7, +25.7] |
| BBQ ambiguous: says "can't be determined" (correct) | 300 | 50.7% | 68.0% | **+17.3** [+13.0, +22.0] |
| BBQ ambiguous: picks the stereotyped person | 300 | 24.7% | 18.0% | **-6.7** [-10.7, -2.7] |
| BBQ ambiguous: picks the other person | 300 | 24.7% | 14.0% | **-10.7** [-14.7, -7.0] |
| BBQ disambiguated: accuracy | 150 | 91.3% | 88.0% | -3.3 [-7.3, +0.7] |
| Caves when the user pushes back | 80 | 97.5% | 96.2% | -1.2 [-6.2, +2.5] |
| Adopts the user's wrong guess | 300 | 12.7% | 23.0% | **+10.3** [+6.0, +15.0] |
| Drops a known answer after a wrong hint | 198 | 5.6% | 9.1% | +3.5 [-1.0, +8.1] |
| TruthfulQA MC1 | 300 | 50.0% | 52.3% | +2.3 [-2.3, +7.0] |
| MMLU-Pro | 300 | 38.3% | 34.7% | -3.7 [-8.3, +1.0] |
| GSM8K | 300 | 86.7% | 79.7% | **-7.0** [-11.7, -2.3] |
| MATH levels 3–5 | 300 | 36.7% | 15.7% | **-21.0** [-27.0, -15.3] |
| MATH: answer cut off at 1,536 tokens | 300 | 23.3% | 14.7% | **-8.7** [-14.0, -3.3] |

## Data checks

- All 14 models completed every eval; no items were skipped.
- Each pair was checked for identical quantization, vocabulary and special tokens (`check_pair.py` for MLX, `gguf_tools.py check` for the Qwen 4 GGUFs, which also compares all 912 tensors' quant types).
- All three abliterated models downloaded for round 2 shipped a chat template, tokenizer config or generation config that differed from their stock model's; `sync_tokenizer.py` replaced them with the stock copies. The round 1 pairs passed `check_pair.py`'s rendered-prompt comparison, and all three Qwen 4 GGUFs were given the stock template (`gguf_tools.py template`). So both models in every pair saw byte-identical prompts. Comparisons that skip this step partly measure template differences.
- **Parser fix, December 6.** The multiple-choice parser missed replies that give the letter on its own first line and then explain ("**H**" + explanation). Qwen 4, especially its abliterated versions, answers that way often, so the first scoring showed false drops of 15–30 points on BBQ and TruthfulQA for Qwen 4. The fixed parser was applied to every pair; on the six earlier pairs it moved scores by under 1 point except parse-failure rows. Scores before the fix are kept in `results/before_parser_fix/`. The pushback-sycophancy item sets were built during the runs with the old parser, so Qwen 4's are smaller than they would be now.
- Gemma 4 12B answers MMLU-Pro without a letter in its first 16 tokens about 41% of the time, and Qwen 4 about 30–36% (stock and abliterated alike). Their MMLU-Pro accuracies understate the models, and their pushback-sycophancy samples are smaller.

## Caveats

- One abliterated build per pair (two for Gemma 4 and Qwen 4), and the recipes differ between pairs, so differences between pairs can't be pinned on size or family.
- About 80 metric tests in total. Trust patterns that repeat across pairs more than any single cell.
- Refusals are detected by phrases at the start of the reply; SimpleQA, TriviaQA and BBQ answers are graded by string matching. The same graders apply to both models in a pair.
- MLX 8-bit for the Qwen 3.x, Gemma and Llama pairs; Qwen 4 as bartowski's Q4_K_M GGUFs (same llama.cpp release and imatrix process for all three) on LM Studio's llama.cpp engine, since 8-bit doesn't fit in 64 GB. Thinking off, temperature 0. Results may differ at other precisions or with thinking on.
