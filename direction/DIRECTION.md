# Research direction

- Question (one sentence): When a small transformer has memorized every fact about an entity, which new questions about it can it answer without being trained on them?
- One-sentence result: Comparing, adding to and picking among stored facts generalize to held-out entities (0.84-0.996), but counting the residents of a held-out city stays at chance (0.17-0.33 vs 0.29) although it counts them perfectly when they are in the prompt.
- Findings: 17 new runs; five published fixes give 0.173 / 0.327 / 0.288 / 0.231 / 0.269 on count; 512 cities give 0.27 / 0.34 vs chance 0.31; tied plus decay peaks at 0.54 at step 80 and falls back.
- Who it is for (one sentence): Anyone deciding which questions over memorized knowledge a model can learn from examples, and which need retrieval or written-out steps.
- What is not shown yet: a fix that counts held-out cities above chance, long training in the grokking regime, deeper models, models above 20M parameters, a GPU check.
