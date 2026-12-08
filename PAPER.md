# Transformers Compare and Add Stored Facts but Cannot Count Them

## Abstract

A small transformer that has memorized facts such as "person lives in city" and "person has age" can answer new questions over those facts for people it was never asked about: comparing two ages (0.96 held-out accuracy), adding to a stored number (0.996) and picking which of four people lives in a city (0.84). Asked how many people live in a city it was never asked about, it scores 0.17-0.33 against a 0.29 chance rate, although it counts the same residents perfectly (1.00) when their facts are in the prompt. We trained 2-layer transformers (131,392 block parameters) for 350-600 steps on synthetic facts. Five published fixes leave counting at chance: weight decay 0.17, tied embedding with decay 0.33, reverse-fact augmentation 0.29, context distillation 0.23, and 1.5x longer training 0.27. Allen-Zhu and Li (2023) showed that models fail to manipulate stored knowledge without chain-of-thought; we find the failure splits by question type: forward lookups followed by a computation generalize, while a question that must gather every fact pointing to one entity does not. Limits: small scale, synthetic facts, one width.

![](figs/fig1_main.png)

**Figure 1.** Counting is the one question over stored facts that does not generalize. (a) Accuracy on entities whose question was never trained (their facts were), for four question types under plain training, weight decay 0.6 on all weights, and tied embedding plus decay. Dashed: chance. Star: the same question with the needed facts written in the prompt. (b) Count accuracy on held-out cities under five published fixes. Settings: width 64, 2 layers, 4 heads, SwiGLU hidden 256, Muon lr 0.05 on block matrices, batch 128.

## 1 Introduction

Language models answer many questions by combining facts stored in their weights: who is older, which of several people lives somewhere, what a stored number plus three is. Allen-Zhu and Li (2023) showed with synthetic biographies that models store facts well but often fail to manipulate them, for example to classify or compare stored attributes, unless they first write the fact out. Wang et al. (2024) showed that comparison over stored facts can generalize to new entities after long training. Which kinds of manipulation generalize and which do not has not been laid side by side under one training setup.

We ask: when a small transformer has memorized every fact about a person, which new questions about that person can it answer without being trained on them? We find:

1. **Compare, add and pick generalize.** On people whose questions were never trained, comparing two ages reaches 0.89-0.96 (chance 0.5), adding a number 0.98-0.996 (chance 0.05), and picking the resident of a city 0.84 with tied embedding plus decay (chance 0.25), matching the facts-in-prompt accuracy of 0.84 (Section 3.1).
2. **Counting does not.** Counting the residents of a held-out city scores 0.17 (plain) to 0.33 (tied plus decay) against a chance of 0.29, while counting the same residents listed in the prompt scores 1.00 and counting trained cities scores 1.00 (Section 3.1).
3. **Five published fixes leave counting at chance.** Weight decay, tied embedding, reverse-fact augmentation, context distillation and 1.5x longer training give 0.17-0.33 (Section 3.2). With 512 cities instead of 256, plain training gives 0.27 and tied plus decay 0.34, against a chance of 0.31.

The split we see: the three questions that generalize start from the asked-about person and read forward along a stored fact, then compute. Counting starts from the city and must gather every person whose fact points to it, which is the reversed direction (Berglund et al. 2023) plus a sum.

Who it is for: anyone deciding which questions over memorized knowledge a model can learn from examples, and which need retrieval or written-out steps.

## 2 Setup

**Facts and questions.** Each task has single-token entities and stores one fact per entity as a 3-token example. Count: 256 cities with 1-4 residents each (about 640 people); facts [person lives-in city]; question [city how-many -> count]. Compare: 256 people with ages 0-19; question [person1 person2 older? -> yes/no]. Add: 256 people with a number 0-19; question [person k plus -> (number + k) mod 20], k in 0-4. Pick: 256 people in 128 cities; question [p1 p2 p3 p4 city who? -> the one living there], the four from different cities. In every task 80% of the entities (cities for count, people for the rest) have their questions trained; the other 20% have only their facts trained, and their questions are the test. Training mixes 45% facts, 35% trained questions and 20% questions with the needed facts written in the prompt, so the model learns the operation itself in context.

**Model.** Pre-norm transformer with RMSNorm, RoPE, QK-norm, SwiGLU (hidden 256), untied head unless stated: width 64, 2 layers, 4 heads, 131,392 block parameters; for the count task the 931-token vocabulary adds a 59,584-parameter embedding and the same for the head. Loss and accuracy only on the answer token.

**Optimizers.** Muon (lr 0.05) on block matrices, Adam (lr 0.01) on the rest, 50 warmup steps, 20% cooldown, batch 128 (64 for pick), 400 steps (350 for pick). Weight decay 0.6 is applied to all weights when used.

**Fixes for counting.** Weight decay (the grokking recipe of Wang et al. 2024); tied embedding and head (Press and Wolf 2016) with decay; reverse-fact augmentation, adding [city lives-in person] for every person at 30% of the mix (Golovneva et al. 2024); context distillation, training the no-context answer to match the with-residents answer on trained cities (Snell et al. 2022); and 600 instead of 400 steps.

**Runs.** 17 new runs on one CPU thread; the 9-run grid in grid.jsonl takes 6.9-12.2 s per run including data setup, 84 s in all, and reproduces every value exactly.

## 3 Results

| Method on count (held-out cities) | Count accuracy | Trained cities | Residents in prompt |
|---|---|---|---|
| Chance (most common count) | 0.288 | | |
| Plain training | 0.173 | 1.000 | 1.000 |
| 1. Weight decay 0.6 on all weights (Wang et al. 2024) | 0.173 | 1.000 | 1.000 |
| 2. Tied embedding and head + decay (Press and Wolf 2016) | 0.327 | 1.000 | 1.000 |
| 3. Reverse-fact augmentation + decay (Golovneva et al. 2024) | 0.288 | 1.000 | 1.000 |
| 4. Context distillation + decay (Snell et al. 2022) | 0.231 | 0.912 | 0.962 |
| 5. 1.5x longer training + decay (Power et al. 2022) | 0.269 | 1.000 | 1.000 |

**Table 1.** Count task, 256 cities, 400 steps unless stated; higher is better. Every row learns the trained cities and counts residents listed in the prompt; none counts held-out cities above chance by more than 0.04.

### 3.1 Which questions generalize

| Question (chance) | Plain | Weight decay | Tied + decay | Facts in prompt (tied + decay) |
|---|---|---|---|---|
| Compare ages (0.5) | 0.890 | 0.940 | 0.956 | 0.995 |
| Add to a number (0.05) | 0.981 | 0.995 | 0.996 | 0.996 |
| Pick who lives in a city (0.25) | 0.262 | 0.193 | 0.841 | 0.845 |
| Count residents (0.288) | 0.173 | 0.173 | 0.327 | 1.000 |

**Table 2.** Accuracy on entities whose questions were never trained. For pick, plain and decay runs have not learned the in-prompt form either (0.49 and 0.28), so their low held-out score is undertraining; with tied embedding the held-out score equals the in-prompt score. For count, the in-prompt score is 1.00 in every arm and the held-out score stays at chance.

Counting held-out cities is not just slow: the tied plus decay run reaches 0.54 at step 80 and then falls to 0.37 at step 160 and 0.33 at step 400, as the trained-city counts are memorized.

### 3.2 The published fixes

Weight decay alone changes nothing (0.173). Tying the embedding and head adds 0.15 and reaches chance plus 0.04. Reverse facts, which let the model read from city to person, give exactly chance. Context distillation lowers both the trained-city score (0.91) and the in-prompt score (0.96) and gives 0.23. Longer training gives 0.27. Doubling the cities to 512 gives 0.27 plain and 0.34 tied plus decay, against a chance of 0.31.

### 3.3 What is learned when

Figure 2a follows held-out accuracy over training. Compare and add are above 0.85 by step 160 and end at 0.96 and 1.00; pick climbs late, from 0.27 at step 210 to 0.84 at step 350, together with its in-prompt form. Count under tied embedding and decay does the opposite: it starts at 0.54 at step 80 and falls to chance by step 240. The plain and decay-only runs never leave the 0.17-0.33 band. Each held-out city is 0.019 of the score (52 cities), so the band is about 9 to 17 cities right.

Figure 2b splits the tied run. By step 160 the model recalls 99% of person-to-city facts, answers 99.5% of trained-city counts and 100% of counts with the residents in the prompt. So it has every piece that counting a held-out city needs: the facts, the answer format, and the counting operation itself. The held-out count still falls in the same steps in which trained-city counts are memorized.

### 3.4 A count written into the input

The earlier runs (`runs/source_results.jsonl`) probe what is missing by adding a count-like signal, written by the training code rather than learned, to each token's input (`testbed/kb.py --acc`; run `a1m` reproduces the decay row of Table 1, 0.173). Figure 3 shows single runs. A counter of how often each token has been a training target, scaled onto one learned direction, lifts held-out counting from 0.17 to 0.77. In this task that counter equals the number of residents, because each resident's fact names the city once. When it stops matching, the gain shrinks: adding birth-city facts, which also name cities, gives 0.40, and repeating each fact 1-3 times gives 0.46 (0.25 without the counter). A written sum of the hidden states that predicted each token gives 0.38, and a count of how many tokens the model's own answers send to each city, refreshed every 20 steps, gives 0.54. The model uses a count once one is stored for it; what it does not do is store one from the facts it trains on.

![](figs/fig2_curves.png)

**Figure 2.** (a) Accuracy on entities never asked about, over training: each question type under tied embedding + decay (solid), and count under decay only (dashed) and plain training (dotted). (b) The count run with tied embedding + decay: fact recall, count on trained cities, count with the residents in the prompt, and count on held-out cities. Dashed black line: count chance, 0.288. Made by `analysis/fig2.py` from `runs/new.jsonl`.

![](figs/fig3_counter.png)

**Figure 3.** Count accuracy on the 52 held-out cities, decay setting of Table 1, when a signal written by the training code is added to each token's input. Light green: the target counter when token frequency no longer equals the resident count. One run per bar, from `runs/source_results.jsonl`; made by `analysis/fig3.py`.

## 4 Related work

**Closest.** Allen-Zhu and Li (2023, Physics of Language Models Part 3.2) found that models trained on synthetic biographies retrieve stored attributes but fail to classify, compare or invert them without writing the fact first. The gap this paper takes: under one setup with the in-prompt operation trained, compare, add and pick over stored facts do generalize to held-out entities, and counting the entities that point to one entity stays at chance under five published fixes.

**Others.** Wang et al. 2024: grokked transformers generalize comparison over stored facts but not composition. Berglund et al. 2023 and Golovneva et al. 2024: the reversal curse and reverse-fact training. Press and Wolf 2016: tied input and output embeddings. Snell et al. 2022: context distillation. Power et al. 2022: grokking with long training and weight decay.

## 5 Limits and open questions

All runs are small scale: width 64, 2 layers, 256-512 entities, 350-600 steps, synthetic single-token facts, on one CPU. Whether counting stays at chance at long training (the grokking regime of Wang et al. 2024), with more layers, or in a model above 20M parameters is not tested. No GPU check. Open questions are in direction/IDEAS.md.

## References

- Allen-Zhu, Z. and Li, Y. Physics of language models: Part 3.2, knowledge manipulation. arXiv:2309.14402, 2023.
- Berglund, L., Tong, M., Kaufmann, M., Balesni, M., Stickland, A. C., Korbak, T., and Evans, O. The reversal curse: LLMs trained on "A is B" fail to learn "B is A". arXiv:2309.12288, 2023.
- Golovneva, O., Allen-Zhu, Z., Weston, J., and Sukhbaatar, S. Reverse training to nurse the reversal curse. arXiv:2403.13799, 2024.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024.
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., and Misra, V. Grokking: Generalization beyond overfitting on small algorithmic datasets. arXiv:2201.02177, 2022.
- Press, O. and Wolf, L. Using the output embedding to improve language models. arXiv:1608.05859, 2016.
- Snell, C., Klein, D., and Zhong, R. Learning by distilling context. arXiv:2209.15189, 2022.
- Wang, B., Yue, X., Su, Y., and Sun, H. Grokked transformers are implicit reasoners: A mechanistic journey to the edge of generalization. arXiv:2405.15071, 2024.
