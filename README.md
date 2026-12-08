<!-- starter-top:start -->
# Transformers Compare and Add Stored Facts but Cannot Count Them

**Paper starter** · Memory, facts and context · no GPU needed · reproduce check: 9 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When a small transformer has memorized every fact about an entity, which new questions about it can it answer without being trained on them?

**Result:** Comparing, adding to and picking among stored facts generalize to held-out entities (0.84-0.996), but counting the residents of a held-out city stays at chance (0.17-0.33 vs 0.29) although it counts them perfectly when they are in the prompt.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/count-stored-facts-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/count-stored-facts-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/count-stored-facts-conf-starter
cd count-stored-facts-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes about 5 s on a laptop CPU. The base runs: counting residents of held-out cities with tied embeddings plus decay (expected `cnt_ood` 0.327, chance 0.288), and the compare task that does generalize (expected `cmp_ood` 0.956):

`cd testbed && python3 kb.py --layers 2 --batch 128 --lr 0.05 --task count --cmax 4 --N 256 --steps 400 --wd 0.6 --wdall 1 --tie 1 --tag count_base --out ../runs/ideas.jsonl && python3 kb.py --layers 2 --batch 128 --lr 0.05 --task cmp --N 256 --steps 400 --wd 0.6 --wdall 1 --tie 1 --tag cmp_base --out ../runs/ideas.jsonl`

The printed line ends with `ctx_ood`, the same count question with the residents given in the prompt (1.000).

**Written-out residents.** Train the count question to first list the residents and then answer (a chain of thought over stored facts): does held-out counting then match the in-prompt 1.00? The count task is built in the `--task count` branch of `kb.py` (line 86); add a variant whose answer is the residents followed by the count, and score only the count token.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Transformers Compare and Add Stored Facts but Cannot Count Them".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Comparing, adding to and picking among stored facts generalize to held-out entities (0.84-0.996), but counting the residents of a held-out city stays at chance (0.17-0.33 vs 0.29) although it counts them perfectly when they are in the prompt.

| Path | What it is |
|---|---|
| `PAPER.md, PAPER.pdf` | Paper source and the paper (two-column ICML preprint). |
| `direction/` | The question and findings (DIRECTION.md), closest papers (LITERATURE.md), next ideas (IDEAS.md). |
| `baselines/` | Published methods to compare against and how they score here. |
| `testbed/` | Training and evaluation code. |
| `runs/` | Every run of the study, one JSON row each. |
| `analysis/` | Scripts that turn runs into the tables and figures. |
| `figs/` | Figures used in the paper. |
| `grid.jsonl, reproduce.sh` | The check protocol: reruns the grid and compares each result with the study's row. |
| `paper/, paper-conf/` | PDF build script and arXiv source. |

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
