# Baselines: fixes for counting stored facts

Score on this pack's test: count accuracy on the 52 held-out cities (their residents' facts are trained, their count question is not), 256 cities, 400 steps; higher is better. Chance (most common count): 0.288. Plain training: 0.173. Residents listed in the prompt: 1.000 in every row except 4.

| # | Method | Source (arXiv) | What it changes | How to run it here | Count acc |
|---|---|---|---|---|---|
| 1 | Weight decay on all weights (grokking recipe) | Wang et al. 2024 (arXiv:2405.15071) | decay 0.6 on every weight | `--wd 0.6 --wdall 1` | 0.173 |
| 2 | Tied embedding and head + decay | Press and Wolf 2016 (arXiv:1608.05859) | one matrix for input and output tokens | `--wd 0.6 --wdall 1 --tie 1` | 0.327 |
| 3 | Reverse-fact augmentation + decay | Golovneva et al. 2024 (arXiv:2403.13799) | adds [city lives-in person] for every person, 30% of the mix | `--wd 0.6 --wdall 1 --comp revaug --cw 0.3` | 0.288 |
| 4 | Context distillation + decay | Snell et al. 2022 (arXiv:2209.15189) | no-context answer trained to match the with-residents answer | `--wd 0.6 --wdall 1 --comp cd` | 0.231 |
| 5 | 1.5x longer training + decay | Power et al. 2022 (arXiv:2201.02177) | 600 steps instead of 400 | `--wd 0.6 --wdall 1 --steps 600` | 0.269 |

All rows run `testbed/kb.py --layers 2 --batch 128 --lr 0.05 --task count --cmax 4 --N 256 --steps 400` plus the flags shown; grid.jsonl holds the exact commands and expected values. No fix is more than 0.04 above chance.
