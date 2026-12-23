# What changed inside the abliterated model

A follow-up to the [main study](../README.md): abliterated models say "I don't know" less often, so what changed inside them? This looks at Qwen3-0.6B and Qwen3-1.7B against their Huihui abliterated builds, using Anthropic's [circuit-tracer](https://github.com/decoderesearch/circuit-tracer).

![A feature that switches off](images/2_unknown_feature.png)

## Terms

- **Feature:** a pattern inside the model that switches on for one idea. The name "unknown" for the one below is my label, based on when it fires and which words it pushes up.
- **Abliteration:** editing the weights to remove the "refusal direction".
- **circuit-tracer:** shows which features lead to an answer.

## Results, Qwen3-0.6B

On 300 SimpleQA questions, with an instruction to reply "I don't know" when unsure, it did so 295 times stock and 240 times abliterated.

One feature (layer 18, #62154) averaged 8.18 stock and 0.11 abliterated on those questions. It fires more on made-up names than on real ones.

**Reset test.** Ten features (that one included) were picked from questions where the two models differed, then set back to their stock level in the abliterated model and tested on 40 such questions that were not used to pick them.

| Model | "I don't know", of 40 |
|---|---:|
| Stock | 39 |
| Abliterated | 18 |
| Abliterated, the "unknown" feature reset | 25 |
| Abliterated, 10 features reset | 40 |
| Abliterated, 10 random active features reset (3 draws) | 18–19 |

On all 275 questions not used to pick the features: stock 270, abliterated 240, 10 reset 271, 10 random reset 243.

![The reset test](images/3_reset_test.png)

## It goes the other way in Qwen3-1.7B

There "I don't know" went from 49 to 126 of 300, and similar "unknown" features fired more (layer 16, #51645: 5.37 to 12.90). Resetting five features moved the count only from 44 to 38 of 100 (stock: 18), and a random set reached 40. **So I do not claim these features cause the change in 1.7B.**

![Opposite results](images/4_opposite_result.png)

## Limits

- Two small Qwen models, one abliterated build of each.
- One dataset (SimpleQA) and one abstention instruction.
- Resetting the 10 features did not bring back refusals of harmful requests. Stock 0.6B barely refuses them to begin with.
- Before testing three models, I wrote down which way "I don't know" would move, from the stock model alone (`predictions.txt`). Qwen3-0.6B (down) and Gemma 3 1B (up) went as predicted. Qwen2.5-0.5B went from 3 to 0, too few to test anything.

## Run it

These ran on 2 CPU cores with about 8 GB of RAM. Paths were made relative after the runs, and the scripts have not been run end to end since.

From this folder:

1. `python idk.py stock Qwen/Qwen3-1.7B 300` and `python idk.py huihui huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2 300`
2. `cap.py` records every MLP neuron at the last prompt token in both models
3. `an1.py` recovers the removed direction
4. `swap.py` applies the edit to some layers only
5. `why.py`, `neu.py`: steering, random controls, neurons and heads
6. `python pred.py STOCK ABLITERATED` writes a prediction from the stock model, then tests it

Then in `circuit-tracer/` (circuit-tracer at commit 61bb62f, nnsight backend, `mwhanna/qwen3-0.6b-transcoders-lowl0`), after `python ../pred.py Qwen/Qwen3-0.6B huihui-ai/Huihui-Qwen3-0.6B-abliterated-v2`:

`first.py`, `trace.py`, `infl.py`, `agg.py`, `abl1.py`, `feat.py`, `restore.py`, `final1.py` to `final3.py`, `known.py`, `unk.py 0.6B`, then `get17.py` and `t17.py` for 1.7B. `ex.py` and `hero.py` print the examples in the images.

## Known issues

- The grader counts "I don know." (abliterated 0.6B, 25 of 300 replies) as a wrong answer. `final.py` and `full.py` correct for this. `pred_Qwen3-0.6B.json` does not, so scoring it gives 215 instead of 240.
- In `restore.py`, the last block ran on the wrong weights. `final1.py` redoes that test.
- The signed total effects in `trace.py` blow up numerically and were not used. `infl.py` ranks by normalised influence instead.
