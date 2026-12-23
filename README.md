# Adaptive Bandits

**When is it worth learning how to explore?** Imagine three machines. Each play returns either 0 or 1, and you only see the reward from the machine you chose. Every ten plays, the chances of winning change. Can you learn which strategy works best even as the best machine changes?

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Reproduce the results](#reproduce-the-results)

We tested two ways to choose a strategy. **Bandit-over-Bandit (BOB)** learns from past rewards. **Uniform selection** gives each of three settings a one-in-three chance every time. Both start a fresh learner every 100 plays.

We measured **regret**, the expected reward lost by missing the best machine. When the best machine rotated every ten plays and had a large advantage, BOB reduced mean regret by **15.41%**. When we drew three new probabilities independently every ten plays, the reduction was **0.49%**. The timing alone tells us little about how useful BOB will be.

## What does the agent learn?

There are two decisions. We call a machine an *arm* and one play a *round*.

| When | Decision | Information used |
| --- | --- | --- |
| Every 100 rounds | **EXP3** chooses a setting for the next block. | The fraction of successful plays in each previous block and the probability of choosing its setting. |
| Every round | **Sliding-window UCB** chooses one of the three arms. | The rewards and arm choices still in its memory window. |

Settings A, B and C are three ways to run the same algorithm. Each can choose **any** arm. The window `w` limits how many recent rounds the learner keeps. A larger exploration weight `α` gives a bigger bonus to arms with few observations.

| Setting | Memory window `w` | Exploration weight `α` |
| --- | ---: | ---: |
| A | 20 | 0.2 |
| B | 30 | 0.5 |
| C | 100 | 1.0 |

Only the arm learner forgets its history at the end of a block. EXP3 carries its weights forward. The uniform baseline uses the same settings and restart schedule, so the comparison isolates the value of learning **which setting to use**.

## A cycle where learning helps

One possible cycle looks like this. The numbers are success probabilities hidden from the agent.

| Rounds | Arm 1 | Arm 2 | Arm 3 |
| --- | ---: | ---: | ---: |
| 1–10 | **0.9** | 0.1 | 0.1 |
| 11–20 | 0.1 | **0.9** | 0.1 |
| 21–30 | 0.1 | 0.1 | **0.9** |

The sequence repeats. In the simulations, we randomized the arm order and where each run began in the cycle.

Each choice of a weaker arm costs 0.9 − 0.1 = 0.8 in regret. Mean regret fell from 42,714.51 with uniform selection to 36,130.16 with BOB. Dividing that difference by 0.8 gives about **8,230 fewer suboptimal choices per 100,000 rounds**.

![On the fourth round of a phase, C plays the best arm 72% of the time, compared with 38% for B and 23% for A. The right panel shows EXP3 increasingly favoring C.](results/figures/advantage.png)

**Why did BOB improve?** The left panel shows what happened after the best arm changed. On the fourth round, C played the best arm 71.6% of the time, compared with 37.7% for B and 23.2% for A. The right panel shows how EXP3 responded. Its mean probability of picking C rose from 36.7% in the first 100 blocks to 85.0% in the last 100.

**Would we still need BOB if we knew C was best?** Using C in every block gave even lower regret, 28,902.45. BOB's advantage here is that it learned to favor C without knowing the ranking in advance. In a separate [check of the two parameters](results/advantage_ablation.csv), increasing the exploration weight from 0.2 to 1 helped much more than lengthening the memory window.

## How far does this result carry?

Each row compares 300 paired simulations of 100,000 rounds. Both policies faced the same environment within a pair. Lower regret is better. Read the reduction **within each row** because the environments differ in difficulty.

| How arm probabilities change | Uniform regret | BOB regret | Reduction |
| --- | ---: | ---: | ---: |
| [Best arm rotates every 10 rounds](results/advantage_summary.csv) | 42,714.51 | 36,130.16 | **15.41%** |
| [Independent draws every 10 rounds](results/selector_summary.csv) | 16,205.13 | 16,125.57 | 0.49% |
| Independent draws every 30 rounds | 12,068.03 | 12,056.62 | 0.095% |
| Independent draws every 250 rounds | 9,594.13 | 9,533.45 | 0.63% |
| [Interval changes from 250 to 10 to 250](results/switch_summary.csv) | 11,596.41 | 11,593.24 | 0.03% (inconclusive) |

**Why the gap between 15.41% and 0.49%?** In both ten-round cases, C was the best fixed setting. Its lead over the worst setting was much larger in the cycle (24,002 regret units versus 2,771). EXP3 chose C in 64.2% of blocks in the cycle and just 35.4% with independent draws. The cycle combines a predictable order with a large reward gap. These experiments do not separate their effects.

When the change interval itself varied, BOB beat uniform selection in 150 of 300 pairs. It took thousands of rounds to shift its preference after each switch.

<details>
<summary>How we selected the cycle and checked the 15.41% result</summary>

We inspected [18 exploratory cases](results/advantage_screen.csv) with ten pairs each. The ten-round cycle had the largest observed reduction, 14.47%. We fixed that case and a 5% practical threshold before testing it on [300 fresh pairs](results/advantage_runs.csv). The exploratory pairs are excluded from the final estimate.

BOB had lower regret in all 300 confirmation pairs. The relative reduction is one minus the ratio of the two mean regrets. Resampling whole pairs 50,000 times gave a 95% interval of **15.11% to 15.72%**. A one-sided paired test against the 5% threshold gave *t*(299) = 66.09, *p* < 0.001.

The [block probabilities](results/advantage_trace.csv) and [best-arm frequencies](results/advantage_profile.csv) supply the two panels above. The [fixed-rate summary](results/selector_summary.csv) and [switching summary](results/switch_summary.csv) report regret per 10,000 rounds. Their `difference` column is BOB minus uniform. The table scales regret to 100,000 rounds and expresses savings as uniform minus BOB, divided by uniform.

</details>

<details>
<summary>What happened when the change rate switched?</summary>

After 30,000 rounds we shortened the interval from 250 to 10 rounds. After 60,000 we restored it to 250. The best fixed setting changed from A to C and back to A. Neither selector received a signal at the switches.

![The probability of C rises slowly in the middle segment. In the lower panel, positive values favor BOB.](results/figures/switch.png)

Each dot shows how much regret BOB saved in 5,000 rounds. The first dot after round 30,000 falls below zero. BOB was still favoring A just as it became the weakest setting.

We tracked when the target setting first led both alternatives in mean probability for ten consecutive blocks. C took 16,800 rounds to lead after the first switch. A took 19,900 rounds after the second. These are properties of the average curves. In 2,000 bootstrap resamples the target never reached the criterion in 14.7% and 9.75% of cases, respectively.

[Paired intervals](results/switch_runs.csv) · [Probability trace](results/switch_trace.csv) · [Bootstrap delays](results/switch_resamples.csv)

</details>

<details>
<summary>Earlier experiments and shorter horizons</summary>

In the [1,000-round pilot](notebooks/bob.ipynb), BOB averaged 121.08 regret and the best fixed setting averaged 116.63. The [initial 10,000-round benchmark](results/summary.csv) showed why the restart schedule matters. With ten-round phases, BOB beat the best continuously running learner by 68.46 units. Uniform selection with the same restarts as BOB did slightly better still.

In the larger study, only the ten-round interval showed a clear advantage for BOB at 10,000 rounds. At 100,000 rounds all three fixed-rate differences were detectable after adjustment for six comparisons. The horizon changes both the number of decisions and the EXP3 exploration parameter.

[Exploratory notebook](notebooks/experiments.ipynb) · [Initial regret curves](results/figures/regret.png) · [Initial paired intervals](results/figures/paired.png) · [Fixed-rate pairs](results/selector_runs.csv) · [BOB minus uniform intervals](results/figures/selector.png)

</details>

## Reproduce the results

From the repository root, use a Python virtual environment. The experiments used Python 3.12.6. The supplied CSVs let you check the primary result and redraw its figure without rerunning the simulations.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.advantage_analysis
```

To regenerate a dataset, run its simulation first and its analysis second.

| Experiment | Simulation | Analysis |
| --- | --- | --- |
| Cyclic confirmation | `python -m src.advantage_study confirm` | `python -m src.advantage_analysis` |
| Independent redraws | `python -m src.selector_study` | `python -m src.selector_analysis` |
| Changes in frequency | `python -m src.switch_study` | `python -m src.switch_analysis` |
| Initial benchmark | `python -m src.benchmark` | `python -m src.analysis` |

The exploratory grid and the extra fixed settings are separate runs. Use `python -m src.advantage_study screen` and `python -m src.advantage_study ablation`, respectively. To rebuild the paper, run `pdflatex main.tex` twice from `paper/` with the supplied figures in `results/figures/`.

## Method

[Cheung, Simchi-Levi and Zhu (2019), Section 6.3](https://proceedings.mlr.press/v89/cheung19b.html) introduced BOB for window selection. [Our implementation](src/bob.py) uses [EXP3](https://doi.org/10.1137/S0097539701398375) to choose both the window and exploration weight for [SW-UCB](src/agents.py). The conclusions here are empirical and specific to the tested settings.
