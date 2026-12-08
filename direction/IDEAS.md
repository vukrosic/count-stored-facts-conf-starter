# Open questions, most useful first

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes about 5 s on a laptop CPU. The base runs: counting residents of held-out cities with tied embeddings plus decay (expected `cnt_ood` 0.327, chance 0.288), and the compare task that does generalize (expected `cmp_ood` 0.956):

`cd testbed && python3 kb.py --layers 2 --batch 128 --lr 0.05 --task count --cmax 4 --N 256 --steps 400 --wd 0.6 --wdall 1 --tie 1 --tag count_base --out ../runs/ideas.jsonl && python3 kb.py --layers 2 --batch 128 --lr 0.05 --task cmp --N 256 --steps 400 --wd 0.6 --wdall 1 --tie 1 --tag cmp_base --out ../runs/ideas.jsonl`

The printed line ends with `ctx_ood`, the same count question with the residents given in the prompt (1.000).

1. **Written-out residents.** Train the count question to first list the residents and then answer (a chain of thought over stored facts): does held-out counting then match the in-prompt 1.00? The count task is built in the `--task count` branch of `kb.py` (line 86); add a variant whose answer is the residents followed by the count, and score only the count token.
2. **Why the early peak.** Tied plus decay reaches 0.54 on held-out cities at step 80 and falls to 0.33 by step 400. Change the curve line in `kb.py` (line 359, `a.steps // 5`) to log every 10 steps, add the city-embedding norm to each entry, and rerun `count_base`: what do the memorized counts overwrite?
3. **Existence before counting.** Ask the easier aggregate "does anyone live in city X" with empty cities allowed (a new task next to `--task count`): does any aggregate over the reversed direction generalize?
4. **Long training.** Add `--steps 4000` to `count_base` (10x, the grokking setting of Wang et al. 2024); 600 steps gave 0.269 without tied embeddings. About 50 s on CPU, still far under 20M parameters.
5. **Depth.** Add `--layers 4` and `--layers 6` to `count_base`: does an extra layer let the model gather residents and sum them?
