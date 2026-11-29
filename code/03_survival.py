"""Joint Bayesian Weibull survival model and its refits.

Model: log h_ij(t) = log h_0j(t) + gamma[j, order(i)] + u_i, with a Weibull
baseline for each task, one effect per task and non-reference order, and a
participant random effect u_i ~ N(0, sigma^2). Fits (results/fits/):
  main          the model reported in the Results
  wide_prior    gamma ~ N(0, 2.5) instead of N(0, 1)
  no_frailty    without the participant random effect (LOO comparison)
  no_single     without 2RB and II records whose final strategy was a
                single-feature rule (needs 02_strategies.py)
  agree         + key agreement with the preceding task (per .25 increase)
  expo_total    + log2 trials on all earlier tasks
  expo_prev     + log2 trials on the preceding task
Added terms are 0 for a participant's first task and centred over their second
and third tasks. Fits are reused if present; delete results/fits/ to refit.

Outputs (results/):
  contrasts.csv     the ten comparisons per task for every fit (Figures 2-4,
                    Results, Supplementary Tables S3, S5-S7, S11)
  diagnostics.csv   convergence of every fit (Supplementary Tables S2, S4)
  loo.csv           ELPD_LOO of the main and no-random-effect models and their
                    difference (Method; Supplementary Table S2)
  added_terms.csv   HR of each added term and its change in ELPD_LOO (Results;
                    Supplementary Table S4)
  first_orders.csv  comparison of the two orders that begin with each task (Discussion)
  prior_trials.csv  mean number of trials before each task, by order and position (Results, Discussion)
"""

import logging

import common as c  # first: sets the PyTensor flags before PyMC is imported  # noqa: I001

import arviz as az
import numpy as np
import pandas as pd

FITS = c.RESULTS / "fits"
FITS.mkdir(exist_ok=True)


def fit(name, d, seed, frailty=True, beta_sd=c.PRIOR_BETA_SD, loo=True):
    path = FITS / f"{name}.nc"
    if path.exists():
        return az.from_netcdf(path)
    print(f"Fitting {name}", flush=True)
    idata = c.sample(c.build_model(d, frailty, beta_sd), seed)
    if loo:
        c.add_loglik(idata, d, frailty)
    idata.to_netcdf(path)
    return idata


def covariates(data, long, recs):
    """Centred key agreement (per .25) and log2 prior-trial terms for the survival records."""
    late = data.position.to_numpy() >= 2
    keys = {(r["participant"], r["task"]): c.PRED[c.IDX[r["rule"]]] for r in recs}
    n_obs = {(r.participant, r.task): r.n_trials_observed for r in long.itertuples()}
    agree, total, prev = [], [], []
    for r in data.itertuples():
        earlier = c.seq(r.order)[:r.position - 1]
        agree.append(np.mean(keys[(r.participant, r.task)] == keys[(r.participant, earlier[-1])])
                     if earlier else np.nan)
        total.append(sum(n_obs[(r.participant, t)] for t in earlier))
        prev.append(n_obs[(r.participant, earlier[-1])] if earlier else 0)
    a = np.array(agree)
    lt, lp = np.log2(np.maximum(total, 1)), np.log2(np.maximum(prev, 1))
    print(f"Centring over {late.sum()} records: agreement {a[late].mean():.3f}, "
          f"log2 prior trials {lt[late].mean():.3f}, log2 preceding-task trials {lp[late].mean():.3f}")
    prior = data.assign(prior_total=total, prior_prev=prev)
    return {"agree": {"agree_per_0.25": np.where(late, (a - a[late].mean()) / 0.25, 0.0)},
            "expo_total": {"log2_prior_trials": np.where(late, lt - lt[late].mean(), 0.0)},
            "expo_prev": {"log2_preceding_trials": np.where(late, lp - lp[late].mean(), 0.0)}}, prior


def main():
    logging.getLogger("pymc").setLevel(logging.ERROR)
    long = c.load_long()
    data = c.load_survival()
    d = c.prepare(data)
    recs = c.trial_records(long)
    cov, prior = covariates(data, long, recs)

    late = prior[prior.position >= 2]
    tab = pd.concat([
        late.groupby(["order", "position", "task"]).agg(n=("prior_total", "size"),
                                                        mean_prior_trials=("prior_total", "mean"),
                                                        mean_preceding_task_trials=("prior_prev", "mean")).reset_index(),
        late.assign(order="first task " + late.order.str.split("-").str[0])
        .groupby(["order", "position"]).agg(n=("prior_total", "size"), mean_prior_trials=("prior_total", "mean"),
                                            mean_preceding_task_trials=("prior_prev", "mean")).reset_index()])
    tab.to_csv(c.RESULTS / "prior_trials.csv", index=False)
    print(tab.round(1).to_string(index=False))

    fits = {"main": fit("main", d, c.SEED_MAIN),
            "wide_prior": fit("wide_prior", d, c.SEED_MAIN, beta_sd=c.PRIOR_BETA_SD_WIDE, loo=False),
            "no_frailty": fit("no_frailty", d, c.SEED_NOFRAILTY, frailty=False)}
    seeds = {"agree": c.SEED_AGREE, "expo_total": c.SEED_EXPO_TOTAL, "expo_prev": c.SEED_EXPO_PREV}
    for name, extra in cov.items():
        fits[name] = fit(name, c.add_columns(d, extra), seeds[name])

    strat = pd.read_csv(c.RESULTS / "strategies.csv")
    single = set(strat.loc[(strat.final_kind == "1D") & strat.task.isin(["2RB", "II"]),
                           ["participant", "task"]].itertuples(index=False, name=None))
    keep = [(p, t) not in single for p, t in zip(long.participant, long.task)]
    print(f"Excluding {len(single)} 2RB/II records whose final strategy was a single-feature rule")
    fits["no_single"] = fit("no_single", c.prepare(c.to_model_time(long[keep])), c.SEED_NO1D, loo=False)

    # comparisons, diagnostics
    pd.concat([c.all_group_contrasts(idata).assign(model=m) for m, idata in fits.items()]).to_csv(
        c.RESULTS / "contrasts.csv", index=False)
    diag = pd.DataFrame([{"model": m, **c.diagnostics(idata, frailty=(m != "no_frailty"))}
                         for m, idata in fits.items()])
    diag.to_csv(c.RESULTS / "diagnostics.csv", index=False)
    print(diag.to_string(index=False))

    # LOO: participant random effect
    cmp = az.compare({"main": fits["main"], "no_frailty": fits["no_frailty"]}, ic="loo")
    cmp.reset_index(names="model")[["model", "elpd_loo", "se", "p_loo", "elpd_diff", "dse"]].to_csv(
        c.RESULTS / "loo.csv", index=False)
    print(cmp[["elpd_loo", "se", "elpd_diff", "dse"]].round(2).to_string())

    # added terms
    base = np.asarray(az.loo(fits["main"], pointwise=True).loo_i)
    rows = []
    for name, extra in cov.items():
        x = fits[name].posterior["beta"].sel(coef=list(extra)[0]).values.ravel()
        diff = np.asarray(az.loo(fits[name], pointwise=True).loo_i) - base
        lo, med, hi = np.exp(np.quantile(x, (0.025, 0.5, 0.975)))
        rows.append({"model": name, "term": list(extra)[0], "hr": med, "lo": lo, "hi": hi,
                     "p": float((x > 0).mean()), "elpd_diff": diff.sum(),
                     "elpd_diff_se": np.sqrt(len(diff) * np.var(diff, ddof=1))})
    terms = pd.DataFrame(rows)
    terms.to_csv(c.RESULTS / "added_terms.csv", index=False)
    print(terms.round(3).to_string(index=False))

    # the two orders that begin with each task differ only in later tasks
    rows = []
    for task in c.TASKS:
        a, b = [o for o in c.ORDERS if c.seq(o)[0] == task]
        g = c.order_effects(fits["main"], task)
        x = g[b] - g[a]
        lo, med, hi = np.exp(np.quantile(x, (0.025, 0.5, 0.975)))
        rows.append({"task": task, "first": c.label(b), "second": c.label(a), "hr": med, "lo": lo, "hi": hi,
                     "p": float((x > 0).mean())})
    pd.DataFrame(rows).to_csv(c.RESULTS / "first_orders.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
