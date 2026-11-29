# Task order in category learning: analysis code

Analysis code and data for

> Fleming, V., Curtis, S., & Crossley, M. J. The effects of task
> order in declarative and procedural category learning.
> *Memory & Cognition* (under review).

Each of 187 participants learned three category structures in one of six
orders: a single-feature rule-based structure (1RB), a two-feature
rule-based structure (2RB) and an information-integration structure (II).
The outcome is the number of trials to a criterion of 12 consecutive
correct responses (at most 160 trials per task).

## Data

The de-identified data are included in `data/raw/`: one CSV file per
participant (`P001.csv` to `P187.csv`), with one row per trial. Columns:
participant code, task (`experiment.condition`), trial number within the
task (`trialscondition.thisN`), stimulus image (`image`, see
`figures/stimuli/README.md`), response key, whether the response was
correct, and the task's position in the participant's order.

## Setup and running

The environment is pinned with [uv](https://docs.astral.sh/uv/)
(Python 3.13):

```
uv sync
./run_all.sh
```

`run_all.sh` runs the six scripts in `code/` in order. The whole run takes
about 2 minutes on a recent laptop (10 cores). Tables and model fits go to `results/`
(fits in `results/fits/`, reused if present), figures to `figures/`, and
the Supplementary tables (LaTeX) to `results/supplement_tables/`.

## Scripts

| Script | Produces |
|---|---|
| `01_data.py` | Analysis dataset; Table 1 counts, Table 2, and the descriptive statistics at the start of the Results |
| `02_strategies.py` | Change-point strategy model and each participant's final strategy (Strategy Analysis, Strategies section, Figure 5); recovery of simulated strategies (Supplementary Table S8); learning-criterion simulation (Method, Supplementary Table S1); strategy proportions compared between orders (Strategies section, Supplementary Tables S9 and S10) |
| `03_survival.py` | Joint Bayesian Weibull survival model and its refits: comparisons between orders (1RB, 2RB and II Task sections, Figures 2 to 4); wider prior, model without the participant random effect and the LOO comparison (Method, Supplementary Tables S2 and S3); refit without single-feature records (Strategies section, Supplementary Table S11); key agreement and number of prior trials (Carryover Between Tasks and Number of Prior Trials sections, Supplementary Tables S4 to S7); prior-trial counts and the comparison of the two orders that begin with each task (Discussion) |
| `04_further.py` | Errors near the category boundary, with simulated learners (Generalisation Within a Task); carryover of responses in the first 16 trials (Carryover Between Tasks); 2RB vs II difficulty (Results) |
| `05_figures.py` | Figures 1 to 5 |
| `06_supplement.py` | Supplementary Tables S1 to S11 |

`common.py` holds the shared settings (seeds, sampler settings, priors),
data loading, the survival model and the grouping of task orders used in
every comparison.

## Licence

MIT. See `LICENSE`.
