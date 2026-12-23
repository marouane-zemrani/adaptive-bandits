# Adaptive Bandits

Can an agent choose both the memory window and exploration weight of Sliding Window UCB (SW-UCB) online when reward probabilities change?

## Results over 10,000 rounds

[Read the four-page report](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Results and 95% intervals](results/summary.csv)

When probabilities changed every 10 rounds, Bandit-over-Bandit (BOB) incurred **68.46 less regret** than the best fixed setting tested. Uniformly sampling a pair at each restart achieved similar results. The paired 95% interval for BOB minus uniform included zero at all three change rates. We cannot attribute the improvement over fixed settings to EXP3 alone.

| Policy | Every 10 rounds | Every 30 rounds | Every 250 rounds |
| --- | ---: | ---: | ---: |
| A · SW-UCB (20, 0.2) | 1,803.96 | 1,188.08 | **780.03** |
| B · SW-UCB (30, 0.5) | 1,692.15 | **1,175.69** | 997.23 |
| C · SW-UCB (100, 1.0) | 1,702.78 | 1,332.32 | 1,070.08 |
| BOB | 1,623.69 | 1,193.06 | 964.21 |
| Uniform blocks | **1,621.21** | 1,196.32 | 967.11 |

Each entry is the mean cumulative dynamic pseudo-regret over 30 runs (seeds 200–229). Lower is better. All five policies face the same random environment within each seed and change interval. The three fixed policies retain their windows across blocks. BOB and the uniform control restart SW-UCB every 100 rounds.

![Cumulative regret with pointwise 95% confidence intervals](results/figures/regret.png)

![Paired differences at round 10,000 with 95% confidence intervals](results/figures/paired.png)

## Initial pilot

In a 1,000-round experiment, Bandit-over-Bandit (BOB) averaged **121.08** cumulative regret. The best fixed setting tested averaged **116.63**. Lower is better.

| Policy | Mean regret | BOB minus fixed | Paired standard error |
| --- | ---: | ---: | ---: |
| Fixed SW-UCB (w = 20, alpha = 0.2) | 119.00 | 2.07 | 2.14 |
| Fixed SW-UCB (w = 30, alpha = 0.5) | 116.63 | 4.45 | 2.44 |
| Fixed SW-UCB (w = 100, alpha = 1) | 128.90 | -7.83 | 2.80 |
| BOB | 121.08 | — | — |

The [BOB notebook](notebooks/bob.ipynb) compares policies on the same 30 environment seeds (100–129). Differences use unrounded values. The experiment provides no clear evidence that BOB improves on the best fixed setting.

## How the experiment works

Three Bernoulli arms receive independent uniform success probabilities at the start of each phase. The pilot uses 30-round phases. An agent observes only its chosen arm's reward. The evaluator sums the gap between the best current success probability and that of the chosen arm, also called dynamic pseudo-regret.

1. Every 100 rounds, EXP3 samples one of the three parameter pairs in the table.
2. A fresh SW-UCB agent uses that pair for the block. It remembers up to `w` recent rounds across all arms. The parameter `alpha` scales the exploration bonus.
3. EXP3 updates the selected pair's weight using the fraction of successful pulls in the block, corrected for the probability of selecting the pair.

BOB makes ten configuration choices per pilot run and 100 in the longer experiment. The uniform control uses the same restart rule with the EXP3 mixing coefficient set to 1.

## Reproduce the results

From the repository root, activate a Python virtual environment and run `python -m pip install -r requirements.txt`. The experiments used Python 3.12.6.

```powershell
python -m unittest discover -s tests -v
python -m src.benchmark
python -m src.analysis
```

The benchmark writes one CSV per phase length, with one record per 100-round block. To regenerate just the figures and summary from the supplied CSVs, run only `python -m src.analysis`. The analysis computes Student intervals across seeds and uses within-seed differences for comparisons. To rebuild the report, run `pdflatex main.tex` twice from `paper/` with the figure PDFs available.

For the earlier experiments, select the environment as the notebook kernel and run the cells in order.

- [BOB comparison](notebooks/bob.ipynb) runs independently and prints the first run's block choices.
- [Exploratory experiments](notebooks/experiments.ipynb) compare change patterns and plot regret by window size and exploration weight using seeds 0–29.

## Method

[Cheung, Simchi-Levi and Zhu (2019), Learning to Optimize under Non-Stationarity, section 6.3](https://proceedings.mlr.press/v89/cheung19b.html) describes BOB for window selection. [Our implementation](src/bob.py) extends the choices to window and exploration-weight pairs and uses bounded Bernoulli rewards. The original theoretical guarantee does not automatically extend to this variant.
